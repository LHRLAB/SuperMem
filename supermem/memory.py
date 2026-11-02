"""
SuperMem: an omni-native super-hypergraph memory.

Structure
  * a unit edge (first-level hyperedge) per written unit: one text node plus one native
    node per medium, all embedded in one space (Gemini Embedding 2); nodes are keyed by
    content hash (media: sha256 of the file, text: sha1 of the passage), so a file that
    appears in two units is one node and the two edges are adjacent;
  * a super-edge per stream (a conversation, a document, a video): the set of its unit
    edges, with the unit mean of their vectors as its vector.
Recall
  * joint scoring of each edge (text, lexical, and a per-modality media bonus), recency
    and clip-time weighting, then coarse-to-fine: the top-k2 super-edges, then the top-k1
    unit edges inside them, with a one-hop bonus for edges adjacent to a kept edge;
  * a sufficiency gate (nothing is delivered below theta_deliver) and a budgeted
    delivery: each kept edge is handed back whole (note + its media files) under note,
    file-count and byte budgets, adapted to what the backbone reads natively.
Lifecycle
  * a write-time rule per stream: merge (same unit), supersede (a slot changes value),
    or insert; importance decay and archival at freeze time.

Knobs are dataclass fields; their defaults are the default configuration
(configs/supermem.json). A JSON file (`cfg_path` or SUPERMEM_CFG) is applied on top; its optional
"per_dataset" block ({dataset: {knob: value}}) is applied on top of that for `dataset`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from supermem import config as cfg
from supermem import data
from supermem.data import MODALITY_OF, backbone_accepts
from supermem.llm_client import EmbedClient, sha_file

# The generation backbone of the current run, set by the runner before any store is built;
# delivery adapts to what that backbone reads natively.
RUN_MODEL: dict = {"model": ""}
_ALL_MODALITIES = {"text", "image", "video", "audio"}


def _accepts() -> set:
    model = RUN_MODEL.get("model", "")
    return backbone_accepts(model) if model else set(_ALL_MODALITIES)


def _cos_many(q, mat, norms) -> np.ndarray:
    qv = np.asarray(q, dtype=np.float32)
    qn = float(np.linalg.norm(qv)) or 1.0
    return (mat @ qv) / (norms * qn)


def _stack(vecs: list) -> tuple:
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    return mat, norms


# ── time parsing ──────────────────────────────────────────────────────────────
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
# LoCoMo: "1:10 pm on 27 March, 2023"
_RE_LOCOMO = re.compile(r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", re.I)
# LongMemEval "2023/05/20 (Sat) 05:13", MemAB "Chat Time: 2021/08/20 (Fri) 00:45",
# Mem-Gallery/MemEye "2024-05-15"
_RE_ISO = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s*\([A-Za-z]{3}\))?(?:[ T](\d{1,2}):(\d{2}))?")
_RE_PAGE = re.compile(r"\bpage\s+(\d+)\b")
_RE_MMSS = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,3}):(\d{2})\s*$")


def parse_clip_time(v) -> float | None:
    """A question's own position in its video, 'mm:ss' or 'h:mm:ss', as seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    if not isinstance(v, str):
        return None
    m = _RE_MMSS.match(v)
    if not m:
        return None
    h, mm, ss = m.groups()
    return (int(h or 0) * 3600) + int(mm) * 60 + int(ss)
_RE_CLIP = re.compile(r"\bclip\s+\d+\s+\((\d+):(\d+)-(\d+):(\d+)\)")
_RE_TEMPORAL = re.compile(r"\b(before|after|earlier|previous(ly)?|used to|originally|first|"
                          r"initially|changed?|update[ds]?|no longer|back then|at the time|"
                          r"last (year|month|week|time)|ago|history|formerly|old(er)?)\b", re.I)


def _epoch(y: int, mo: int, d: int, hh: int = 0, mm: int = 0) -> float | None:
    try:
        return datetime(y, mo, d, hh, mm).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def parse_wall_time(text: str) -> float | None:
    """First wall-clock timestamp in `text`, as epoch seconds, or None."""
    m = _RE_LOCOMO.search(text)
    if m:
        hh, mm, ap, d, mon, y = m.groups()
        mo = _MONTHS.get(mon.lower())
        if mo:
            hh = int(hh) % 12 + (12 if ap.lower() == "pm" else 0)
            return _epoch(int(y), mo, int(d), hh, int(mm))
    m = _RE_ISO.search(text)
    if m:
        y, mo, d, hh, mm = m.groups()
        return _epoch(int(y), int(mo), int(d), int(hh or 0), int(mm or 0))
    return None


def parse_tau(text: str) -> tuple[str, float] | None:
    """(kind, value): wall = epoch seconds; page = ordinal; clip = start seconds."""
    head = text[:400]
    t = parse_wall_time(head)
    if t is not None:
        return ("wall", t)
    m = _RE_CLIP.search(head)
    if m:
        return ("clip", int(m.group(1)) * 60 + int(m.group(2)))
    m = _RE_PAGE.search(head)
    if m:
        return ("page", float(m.group(1)))
    return None


# ── slots for the rule-based conflict test ─────────────────────────────────────
_RE_NUM_UNIT = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(%|dollars?|usd|\$|kg|km|miles?|"
                          r"years?|months?|weeks?|days?|hours?|minutes?|people|kids?|"
                          r"children|cats?|dogs?|pounds?|lbs|cm|inches|ft|feet)\b", re.I)
_RE_DATE_ANY = re.compile(r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|\b\d{1,2}\s+[A-Z][a-z]+,?\s+\d{4}\b")


def slots(text: str) -> dict:
    """Coarse (slot -> value) pairs a rule can compare: number+unit, dated mentions."""
    out: dict = {}
    for num, unit in _RE_NUM_UNIT.findall(text):
        out.setdefault("unit:" + unit.lower().rstrip("s"), set()).add(num.replace(",", ""))
    for d in _RE_DATE_ANY.findall(text):
        out.setdefault("date", set()).add(d)
    return out


def rule_relation(a: str, b: str) -> str:
    """'conflict' if the two texts expose the same slot with disjoint values, 'same' if
    every shared slot agrees, 'undecided' if they share no slot at all."""
    sa, sb = slots(a), slots(b)
    shared = [k for k in sa if k in sb and k != "date"]
    if not shared:
        return "undecided"
    for k in shared:
        if not (sa[k] & sb[k]):
            return "conflict"
    return "same"


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[一-鿿]", (s or "").lower())


def split_config(raw: dict, dataset: str = "") -> tuple[dict, dict]:
    """(base keys, per_dataset overrides for `dataset`) of a config file; unknown override keys raise."""
    base = {k: v for k, v in raw.items() if k != "per_dataset"}
    over = dict((raw.get("per_dataset") or {}).get(dataset) or {})
    bad = [k for k in over if k not in SuperMemMemory.KNOBS]
    if bad:
        raise ValueError(f"per_dataset[{dataset!r}] has unknown knob(s) {bad}")
    return base, over


# ── the memory ────────────────────────────────────────────────────────────────
@dataclass
class SuperMemMemory:
    name: str = ""
    # nodes
    max_media: int = 8            # media nodes per modality per edge
    key_chars: int = 6000         # characters of a unit's text that are embedded
    w_media: float = 1.0          # media bonus: w_media*max(0, s_mu - median_mu)
    sim_floor: float = 0.35       # an edge scoring below this is never recalled
    max_recall_media: int = 12    # files handed back per query
    max_recall_bytes: int = 12 * 2 ** 20
    # structure
    passage_chars: int = 1500     # extra text nodes per edge; 0 = single text node
    # recall
    k1: int = 8                   # unit edges returned
    k2: int = 8                   # super-edges kept before member scoring; 0 = flat
    super_mix: float = 0.5        # s(E) = mix*cos(q, phi(E)) + (1-mix)*max member score
    delta_hop: float = 0.05       # bonus for an edge adjacent to a kept edge; 0 = off
    w_lex: float = 0.2            # text score = (1-w_lex)*dense + w_lex*BM25/max(BM25max, lex_floor)
    lex_floor: float = 5.0
    lex_min_chars: int = 200      # a unit shorter than this (a page or clip label) carries no lexical evidence
    temporal_supersede_weight: float = 0.9
    future_clip_weight: float = 0.5   # clips that start after the question's own video time
    # delivery
    theta_deliver: float = 0.45   # nothing is delivered when the best score is below this
    theta2: float = 0.45          # files only from edges scoring at least this ...
    margin2: float = 0.25         # ... and within this margin of the best edge
    note_chars: int = 1200
    ctx_chars: int = 70000        # note budget B (characters)
    full_top: int = 5             # the top-N notes carry the whole unit text, the rest a window
    payload_cap_bytes: int = int(21.9 * 2**20)
    text_only_files: int = 3      # on a text-only backbone, files from the top-N edges only
    text_only_k1: int = 5         # on a text-only backbone, deliver only this many edges (0 = k1)
    text_only_unit_rank: bool = True  # on a text-only backbone, rank units by the whole-unit vector
    bridge_k1: int = 1            # edges delivered to a backbone that reads part of the store as text (0 = k1)
    render_text: bool = True      # the shared rendering of each medium is appended to the unit's text at write time
    bridge: str = "missing"       # an edge holding a medium the backbone cannot read goes out as that
                                  # rendering inline in its note ("missing") or never ("off")
    files_from_top: int = 3       # 0 = every edge above the file threshold; N = the top-N kept edges only
    # lifecycle
    consolidate: bool = True
    theta_dup: float = 0.97
    decay: bool = True
    half_life: float = 8.0        # T1/2 in units of the stream's wall-clock span
    lam: float = math.log(2.0)    # importance decay per span
    gamma_superseded: float = 0.5
    theta_archive: float = 0.05
    # config plumbing
    cfg_path: str = ""
    cfg_sha: str = ""
    dataset: str = ""             # selects the file's per_dataset overrides
    overrides: dict = field(default_factory=dict, repr=False, compare=False)
    # runtime state (not knobs)
    succ_k: int = field(default=8, repr=False, compare=False)
    _store: list = field(default_factory=list, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    _embed: Any = field(default=None, repr=False, compare=False)
    _vmat: Any = field(default=None, repr=False, compare=False)
    _vnrm: Any = field(default=None, repr=False, compare=False)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    _cache_err: dict = field(default_factory=dict, repr=False, compare=False)
    _nodes: dict = field(default_factory=dict, repr=False, compare=False)
    _node_owners: dict = field(default_factory=dict, repr=False, compare=False)
    _stream_state: dict = field(default_factory=dict, repr=False, compare=False)
    _frozen: Any = field(default=None, repr=False, compare=False)
    _tl: Any = field(default=None, repr=False, compare=False)
    _recall_meta: dict = field(default_factory=dict, repr=False, compare=False)
    _n_merges: int = field(default=0, repr=False, compare=False)
    _n_supersedes: int = field(default=0, repr=False, compare=False)

    KNOBS = ("passage_chars", "k1", "k2", "super_mix", "delta_hop",
             "w_lex", "lex_floor", "lex_min_chars", "temporal_supersede_weight",
             "future_clip_weight",
             "theta_deliver", "theta2", "margin2", "note_chars", "ctx_chars", "full_top",
             "payload_cap_bytes", "text_only_files", "text_only_k1", "text_only_unit_rank",
             "bridge_k1", "bridge", "render_text", "files_from_top", "consolidate", "theta_dup",
             "decay", "half_life", "lam", "gamma_superseded",
             "theta_archive", "sim_floor", "max_media", "w_media",
             "max_recall_media", "max_recall_bytes", "key_chars")

    def __post_init__(self):
        # 1. file config, 2. derived values
        path = self.cfg_path or os.getenv("SUPERMEM_CFG", "")
        if path:
            raw = Path(path).read_bytes()
            self.cfg_sha = hashlib.sha256(raw).hexdigest()
            self.cfg_path = str(path)
            base, self.overrides = split_config(json.loads(raw), self.dataset)
            for k, v in {**base, **self.overrides}.items():
                if k in self.KNOBS:
                    setattr(self, k, v)
        self.succ_k = int(self.k1)
        self._tl = threading.local()
        if not self.name:
            self.name = "supermem"

    # ── clients ───────────────────────────────────────────────────────────────
    @property
    def embed(self):
        if self._embed is None:
            self._embed = EmbedClient()
        return self._embed

    @property
    def spend(self) -> float:
        """USD spent by the memory's own embedding calls."""
        return self._embed.cost if self._embed is not None else 0.0

    # ── incremental vector index over unit vectors ────────────────────────────
    def _vindex_add(self, i: int, vec: list) -> None:
        v = np.asarray(vec, dtype=np.float32)
        if self._vmat is None:
            self._vmat = np.zeros((max(256, i + 1), v.shape[0]), dtype=np.float32)
            self._vnrm = np.zeros(self._vmat.shape[0], dtype=np.float32)
        while i >= self._vmat.shape[0]:
            self._vmat = np.vstack([self._vmat, np.zeros_like(self._vmat)])
            self._vnrm = np.concatenate([self._vnrm, np.zeros_like(self._vnrm)])
        self._vmat[i] = v
        self._vnrm[i] = np.linalg.norm(v) or 1.0

    def _vsims(self, vec: list, n: int):
        if n == 0 or self._vmat is None:
            return np.zeros(0, dtype=np.float32)
        q = np.asarray(vec, dtype=np.float32)
        return (self._vmat[:n] @ q) / (self._vnrm[:n] * (float(np.linalg.norm(q)) or 1.0))

    def _matrix(self, entries: list) -> tuple:
        cached = getattr(self, "_mat_cache", None)
        if cached is not None and cached[0] == len(entries):
            return cached[1], cached[2]
        mat, norms = _stack([e["vec"] for e in entries])
        self._mat_cache = (len(entries), mat, norms)
        return mat, norms

    # ── unit text ─────────────────────────────────────────────────────────────
    def _key_text(self, item: dict) -> str:
        """What the unit's text node embeds."""
        return (item.get("question") or "").strip()

    def _mods_present(self, item: dict) -> list[str]:
        mods = ["text"]
        for pth in item.get("_media") or []:
            m = MODALITY_OF.get(Path(pth).suffix.lower())
            if m and m not in mods:
                mods.append(m)
        return mods

    def _stored_text(self, item: dict) -> str:
        mods = self._mods_present(item)
        tag = f"[hyperedge over {'+'.join(mods)}]" if len(mods) > 1 else "[text edge]"
        return f"{tag} " + (item.get("question") or "")     # an observation is stored whole

    # ── thread-local hand-back (same attribute name the harness reads) ────────
    @property
    def _last_recall_media(self) -> list:
        return list(getattr(self._tl, "media", []) or [])

    @_last_recall_media.setter
    def _last_recall_media(self, v) -> None:
        if self._tl is None:
            self._tl = threading.local()
        self._tl.media = list(v or [])

    def recall_meta_for(self, item_id: str):
        with self._lock:
            return self._recall_meta.pop(item_id, None)

    def knobs(self) -> dict:
        return {k: getattr(self, k) for k in self.KNOBS}

    # ── write path ────────────────────────────────────────────────────────────
    def _media_nodes_with_paths(self, item: dict) -> dict:
        """{modality: [(path, vec), ...]} for the unit's media, each file embedded once."""
        by_mod: dict = {}
        for pth in item.get("_media") or []:
            m = MODALITY_OF.get(Path(pth).suffix.lower())
            if m and len(by_mod.setdefault(m, [])) < self.max_media:
                by_mod[m].append(pth)
        out: dict = {}
        for m, paths in by_mod.items():
            pairs = []
            for pth in paths:
                with self._lock:
                    v = self._cache.get(pth)
                if v is None:
                    try:
                        v = self.embed.embed_media(pth)
                    except Exception as e:                       # noqa: BLE001
                        with self._lock:
                            self._cache_err[pth] = f"{type(e).__name__}: {e}"[:200]
                        continue
                    with self._lock:
                        self._cache[pth] = v
                pairs.append((pth, np.asarray(v, dtype=np.float32)))
            if pairs:
                out[m] = pairs
        return out

    def _passages(self, q: str) -> list[str]:
        n = int(self.passage_chars)
        if n <= 0 or len(q) <= n:
            return []
        return [q[i:i + n] for i in range(0, len(q), n)][:12]

    def write(self, item: dict, traj: dict) -> None:
        q = (item.get("question") or "").strip()
        if not q:
            return
        if self.render_text and item.get("_media"):
            rendered = []
            for pth in (item.get("_media") or [])[: int(self.max_media)]:
                try:
                    cap = data.caption_file(pth)
                except Exception:                                    # noqa: BLE001
                    cap = ""
                if cap:
                    rendered.append(cap.strip())
            if rendered:
                q = q + "\n" + "\n".join(rendered)
                item = dict(item, question=q)
        try:
            text = self._stored_text(item)
            tvec = np.asarray(self.embed.embed_one(self._key_text(item)[: self.key_chars]),
                              dtype=np.float32)
            passages = self._passages(q)
            pvecs = ([np.asarray(v, dtype=np.float32) for v in self.embed.embed(passages)]
                     if passages else [])
            nodes = self._media_nodes_with_paths(item)
        except Exception:                                            # noqa: BLE001
            return                       # a memory write must never fail an item
        stream = item.get("_stream") or ""
        tau = parse_tau(q)
        if tau is None and stream:
            with self._lock:
                tau = (self._stream_state.get(stream) or {}).get("last_tau")   # carry the stream's last timestamp
        text_key = "t|" + hashlib.sha1(q.encode("utf-8", "ignore")).hexdigest()
        e = {"text": text, "vec": tvec, "q": q, "label": bool(traj.get("correct")),
                "ingest": bool(item.get("_ingest")), "stream": stream,
                "passages": passages, "pvecs": pvecs, "tau": tau,
                "valid_until": None, "superseded": False, "supersedes": None,
                "a": 1, "gamma": 1.0, "archived": False}
        e["nodes"] = {m: [v for _p, v in pairs] for m, pairs in nodes.items()}
        e["media"] = [p for pairs in nodes.values() for p, _v in pairs]
        e["node_keys"] = {m: [self._file_key(p) for p, _v in pairs] for m, pairs in nodes.items()}
        e["node_keys"]["text"] = [text_key]
        self._consolidate_and_insert(e, tau)

    @staticmethod
    def _file_key(path: str) -> str:
        try:
            return "f|" + sha_file(path)
        except Exception:                                            # noqa: BLE001
            return "p|" + hashlib.sha1(path.encode()).hexdigest()

    def _consolidate_and_insert(self, e: dict, tau=None) -> int:
        """Merge / supersede / insert, scoped to the entry's stream.

        Streams are written by one thread each and in order, so the decision is
        deterministic; the lock only guards the shared store."""
        stream = e["stream"]
        rel, target = "insert", None
        with self._lock:
            st = self._stream_state.setdefault(stream, {"idx": [], "last_tau": None})
            if stream and tau is not None and tau[0] == "wall":
                st["last_tau"] = tau
            sidx = list(st["idx"])
            if self.consolidate and sidx:
                mine = {k for m, ks in e["node_keys"].items() if m != "text" for k in ks}
                for j in sidx:                       # (a) exact duplicate unit -> merge
                    sj = self._store[j]
                    theirs = {k for m, ks in sj["node_keys"].items() if m != "text" for k in ks}
                    if not sj["superseded"] and \
                            sj["node_keys"]["text"][0] == e["node_keys"]["text"][0] and theirs == mine:
                        rel, target = "same", j
                        break
                if target is None:                   # (b) near-duplicates by cosine
                    sims = self._vsims(e["vec"], len(self._store))
                    cands = [j for j in sidx if not self._store[j]["superseded"]
                             and float(sims[j]) >= self.theta_dup]
                    cands.sort(key=lambda j: -float(sims[j]))
                    for j in cands[:3]:
                        r = rule_relation(self._store[j]["q"], e["q"])
                        theirs = {k for m, ks in self._store[j]["node_keys"].items() if m != "text" for k in ks}
                        if r == "same" and theirs != mine:
                            continue                 # same words, different evidence: two units
                        if r in ("same", "conflict"):
                            rel, target = r, j
                            break
            return self._apply_insert(e, rel, target)

    def _apply_insert(self, e: dict, rel: str, target) -> int:
        stream = e["stream"]
        st = self._stream_state.setdefault(stream, {"idx": [], "last_tau": None})
        sidx = st["idx"]
        for m, ks in e["node_keys"].items():
            for k, p in zip(ks, [p for p in e["media"]
                                 if MODALITY_OF.get(Path(p).suffix.lower()) == m] if m != "text" else [None]):
                if k not in self._nodes:
                    self._nodes[k] = {"m": m, "ptr": p, "tau": e.get("tau")}
        if target is not None and self._store[target]["superseded"]:
            rel, target = "insert", None           # decided outside the lock; state moved on
        idx = len(self._store)
        if rel == "same" and target is not None:
            t = self._store[target]
            t["a"] = int(t.get("a", 1)) + 1
            for m, vecs in e["nodes"].items():
                have = set(t["node_keys"].get(m, []))
                for k, v, p in zip(e["node_keys"][m], vecs, [p for p in e["media"]
                                                              if MODALITY_OF.get(Path(p).suffix.lower()) == m]):
                    if k not in have:
                        t["nodes"].setdefault(m, []).append(v)
                        t["node_keys"].setdefault(m, []).append(k)
                        t["media"].append(p)
                        self._node_owners.setdefault(k, []).append(target)
            self._n_merges += 1
            return target
        if rel == "conflict" and target is not None:
            old = self._store[target]
            old["superseded"] = True
            old["gamma"] = float(self.gamma_superseded)
            old["valid_until"] = e["tau"]
            if not old["text"].startswith("[superseded] "):
                old["text"] = "[superseded] " + old["text"]
            e["supersedes"] = target
            self._n_supersedes += 1
        e["age"] = idx
        self._store.append(e)
        self._vindex_add(idx, e["vec"])
        sidx.append(idx)
        for ks in e["node_keys"].values():
            for k in ks:
                self._node_owners.setdefault(k, []).append(idx)
        self._frozen = None
        return idx

    # ── freeze-time index ─────────────────────────────────────────────────────
    def _build(self) -> dict:
        with self._lock:
            F = self._frozen
            if F is not None and F["n"] == len(self._store):
                return F
            entries = list(self._store)
        n = len(entries)
        F: dict = {"n": n, "entries": entries}
        if n == 0:
            self._frozen = F
            return F
        F["T"], F["Tn"] = self._matrix(entries)
        # passages
        pv, po = [], []
        for i, e in enumerate(entries):
            for v in e.get("pvecs") or []:
                pv.append(v); po.append(i)
        F["P"] = (_stack(pv) if pv else None, np.asarray(po, dtype=np.int64))
        # media nodes per modality
        packed: dict = {}
        for i, e in enumerate(entries):
            for m, vecs in (e.get("nodes") or {}).items():
                if vecs:
                    packed.setdefault(m, [[], []])
                    packed[m][0].extend(vecs); packed[m][1].extend([i] * len(vecs))
        F["M"] = {m: (_stack(v[0]), np.asarray(v[1], dtype=np.int64)) for m, v in packed.items()}
        # lifecycle masks
        streams: dict = {}
        for i, e in enumerate(entries):
            streams.setdefault(e.get("stream") or "", []).append(i)
        F["stream_of"] = np.array([e.get("stream") or "" for e in entries])
        F["superseded"] = np.array([bool(e.get("superseded")) for e in entries])
        label = np.array([bool(e.get("label")) for e in entries])
        # per-stream time span
        span: dict = {}
        cspan: dict = {}
        for s, idx in streams.items():
            ts = [e["tau"][1] for e in (entries[i] for i in idx)
                  if e.get("tau") and e["tau"][0] == "wall"]
            span[s] = (min(ts), max(ts), max(max(ts) - min(ts), 86400.0)) if ts else None
            cs = [e["tau"][1] for e in (entries[i] for i in idx)
                  if e.get("tau") and e["tau"][0] == "clip"]
            cspan[s] = (min(cs), max(cs), max(max(cs) - min(cs), 120.0)) if cs else None
        F["span"] = span
        F["cspan"] = cspan
        omega = np.ones(n, dtype=np.float32)
        archived = np.zeros(n, dtype=bool)
        if self.decay:
            for i, e in enumerate(entries):
                sp = span.get(e.get("stream") or "")
                dt = 0.0
                if sp and e.get("tau") and e["tau"][0] == "wall":
                    dt = max(0.0, (sp[1] - e["tau"][1]) / sp[2])
                omega[i] = math.log1p(int(e.get("a", 1))) * math.exp(-self.lam * dt) * float(e.get("gamma", 1.0))
                archived[i] = omega[i] < self.theta_archive
        F["omega"], F["archived"] = omega, archived
        F["live"] = label & ~F["superseded"] & ~archived
        F["temporal_only"] = label & F["superseded"] & ~archived
        # super-edges: unit mean of member edge vectors phi(e) = unit(text + mean(media))
        s_names, s_vecs, s_idx = [], [], []
        for s, idx in streams.items():
            evs = []
            for i in idx:
                e = entries[i]
                v = np.array(e["vec"], dtype=np.float32)
                med = [x for vs in (e.get("nodes") or {}).values() for x in vs]
                if med:
                    mm = np.mean(np.asarray(med, dtype=np.float32), axis=0)
                    v = v / (np.linalg.norm(v) or 1.0) + mm / (np.linalg.norm(mm) or 1.0)
                evs.append(v / (np.linalg.norm(v) or 1.0))
            sv = np.mean(np.asarray(evs, dtype=np.float32), axis=0)
            s_names.append(s); s_vecs.append(sv / (np.linalg.norm(sv) or 1.0))
            s_idx.append(np.asarray(idx, dtype=np.int64))
        F["S_names"], F["S_idx"] = s_names, s_idx
        F["S"] = _stack(s_vecs)
        # adjacency from shared node keys (cap fan-out so a stock photo cannot go quadratic)
        adj: dict = {}
        for k, owners in self._node_owners.items():
            if len(owners) < 2:
                continue
            own = sorted(set(o for o in owners if o < n))[:64]
            for a in own:
                adj.setdefault(a, set()).update(o for o in own if o != a)
        F["adj"] = {a: np.asarray(sorted(b), dtype=np.int64) for a, b in adj.items()}
        # BM25 over the unit text (with its rendering)
        if self.w_lex > 0:
            F["bm25"] = self._bm25_index(entries)
            F["bm25"]["short"] = np.array([len(e.get("q") or "") < int(self.lex_min_chars) for e in entries])
        with self._lock:
            self._frozen = F
        return F

    @staticmethod
    def _bm25_index(entries: list) -> dict:
        docs = [Counter(_tokens(e.get("q") or "")) for e in entries]
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        lens = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        return {"docs": docs, "df": df, "len": lens, "avg": float(lens.mean() or 1.0), "N": len(docs)}

    @staticmethod
    def _bm25_scores(ix: dict, q: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        out = np.zeros(ix["N"], dtype=np.float32)
        qt = set(_tokens(q))
        for t in qt:
            n_t = ix["df"].get(t, 0)
            if not n_t:
                continue
            idf = math.log((ix["N"] - n_t + 0.5) / (n_t + 0.5) + 1.0)
            for i, d in enumerate(ix["docs"]):
                tf = d.get(t, 0)
                if tf:
                    out[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * ix["len"][i] / ix["avg"]))
        return out

    # ── query time ────────────────────────────────────────────────────────────
    @staticmethod
    def _query_time(item: dict, F: dict, stream: str) -> float | None:
        md = item.get("metadata") or {}
        for key in ("question_date", "timestamp", "date"):
            v = md.get(key)
            if isinstance(v, str):
                t = parse_wall_time(v)
                if t is not None:
                    return t
        t = parse_wall_time((item.get("question") or "")[:120])
        if t is not None:
            return t
        sp = F["span"].get(stream) if stream else None
        return sp[1] if sp else None

    # ── retrieval ─────────────────────────────────────────────────────────────
    def retrieve(self, item: dict, k: int = 5) -> list[str]:
        self._last_recall_media = []
        try:
            return self._retrieve(item)
        except Exception as e:                                       # noqa: BLE001
            if os.getenv("SUPERMEM_DEBUG"):
                raise
            self._last_recall_media = []
            with self._lock:
                self._recall_meta[item.get("id", "")] = {"error": f"{type(e).__name__}: {e}"[:200]}
            return []

    def _retrieve(self, item: dict) -> list[str]:
        q = (item.get("question") or "").strip()
        if not q:
            return []
        F = self._build()
        n = F["n"]
        if n == 0:
            return []
        entries = F["entries"]
        qv = np.asarray(self.embed.embed_one(self._key_text(item)[: self.key_chars]), dtype=np.float32)
        qnodes = self._media_nodes_with_paths(item)
        own_stream = (item.get("metadata") or {}).get("stream") or ""
        # ── stage 1: joint scoring ────────────────────────────────────────────
        s_txt = _cos_many(qv, F["T"], F["Tn"]).astype(np.float32)
        P, po = F["P"]
        unit_rank = bool(self.text_only_unit_rank) and _accepts() == {"text"}
        if P is not None and not unit_rank:
            ps = _cos_many(qv, P[0], P[1])
            np.maximum.at(s_txt, po, ps.astype(np.float32))
        bs = None
        if F.get("bm25") is not None:
            bs = self._bm25_scores(F["bm25"], q)
            bs[F["bm25"]["short"]] = 0.0          # a label is not text: no lexical evidence
        if self.w_lex > 0 and bs is not None and bs.max() > 0:
            denom = max(float(bs.max()), float(self.lex_floor))
            s_txt = ((1.0 - self.w_lex) * s_txt + self.w_lex * (bs / denom)).astype(np.float32)
        if F["M"]:
            cnt = np.zeros(n, dtype=np.float32)
            mods: dict = {}
            for m, ((mat, norms), owner) in F["M"].items():
                probes = [v for _p, v in qnodes.get(m, [])] + [qv]
                sims = np.max(np.stack([_cos_many(p, mat, norms) for p in probes]), axis=0)
                best = np.full(n, -2.0, dtype=np.float32)
                np.maximum.at(best, owner, sims.astype(np.float32))
                hasm = best > -1.0
                cnt[hasm] += 1.0
                mods[m] = best
            has = cnt > 0
            # a modality can only add evidence: its similarity counts by how far it
            # rises above the median similarity of that modality for this query, so the
            # lower scale of cross-modal cosines never drags a media edge below a text one
            bonus = np.zeros(n, dtype=np.float32)
            for m, best in mods.items():
                hasm = best > -1.0
                if hasm.sum() >= 2:
                    med = float(np.median(best[hasm]))
                    bonus[hasm] += np.maximum(0.0, best[hasm] - med)
            score = (s_txt + self.w_media * np.where(has, bonus / np.maximum(cnt, 1.0), 0.0)).astype(np.float32)
        else:
            mods = {}
            score = s_txt.copy()
        # recency
        t_ref = self._query_time(item, F, own_stream) if self.decay else None
        if t_ref is not None:
            for i, e in enumerate(entries):
                sp = F["span"].get(e.get("stream") or "")
                if sp and e.get("tau") and e["tau"][0] == "wall":
                    dt = max(0.0, (t_ref - e["tau"][1]) / sp[2])
                    score[i] *= 2.0 ** (-dt / max(self.half_life, 1e-6))
        # clip-time reference: a question asked at minute 27 of a video must not be
        # answered from clips that start later; earlier clips decay mildly with distance
        t_clip = parse_clip_time((item.get("metadata") or {}).get("timestamp"))
        if t_clip is not None and self.decay:
            for i, e in enumerate(entries):
                if e.get("tau") and e["tau"][0] == "clip" and (e.get("stream") or "") in F["cspan"]:
                    cs = F["cspan"].get(e.get("stream") or "")
                    if not cs:
                        continue
                    if e["tau"][1] > t_clip:
                        score[i] *= float(self.future_clip_weight)
                    else:
                        dt = (t_clip - e["tau"][1]) / cs[2]
                        score[i] *= 2.0 ** (-dt / max(self.half_life, 1e-6))
        # candidate mask
        mask = F["live"].copy()
        if _RE_TEMPORAL.search(q):
            tmp = F["temporal_only"]
            score = np.where(tmp, score * self.temporal_supersede_weight, score)
            mask |= tmp
        score = np.where(mask, score, -2.0).astype(np.float32)
        # ── stage 2: coarse to fine ───────────────────────────────────────────
        cand_mask = mask.copy()
        n_streams = len(F["S_names"])
        if self.k2 and n_streams > 1:
            s_cos = _cos_many(qv, F["S"][0], F["S"][1])
            s_score = np.zeros(n_streams, dtype=np.float32)
            for j, idx in enumerate(F["S_idx"]):
                mem = score[idx]
                s_score[j] = self.super_mix * float(s_cos[j]) + (1 - self.super_mix) * float(mem.max())
            if n_streams > self.k2:
                keep = np.argsort(-s_score)[: self.k2]
                cand_mask = np.zeros(n, dtype=bool)
                for j in keep:
                    cand_mask[F["S_idx"][j]] = True
                cand_mask &= mask
        cscore = np.where(cand_mask, score, -2.0)
        order = np.argsort(-cscore)
        seeds = [int(i) for i in order[: self.k1] if cscore[i] > -1.0]
        if self.delta_hop and F["adj"]:
            bonus = np.zeros(n, dtype=np.float32)
            for s in seeds:
                nb = F["adj"].get(s)
                if nb is not None:
                    bonus[nb] = self.delta_hop
            cscore = np.where(cand_mask, cscore + bonus, cscore)
        order = np.argsort(-cscore)
        kept = [int(i) for i in order if cscore[i] >= self.sim_floor][: self.k1]
        if self.text_only_k1 and _accepts() == {"text"}:
            kept = kept[: int(self.text_only_k1)]
        if self.bridge_k1 and self.bridge != "off" and kept:
            # a backbone that reads part of the recalled media as text receives fewer edges
            accepts = _accepts()
            if accepts != {"text"} and any(m not in accepts for m in mods):
                kept = kept[: int(self.bridge_k1)]
        # ── stage 3: gate and budgeted delivery ───────────────────────────────
        best = float(cscore[kept[0]]) if kept else -2.0
        meta = {"best": round(best, 4), "gate_closed": (not kept) or best < self.theta_deliver,
                "kept": [], "n_cand_streams": int(min(self.k2, len(F["S_names"])) if self.k2 else len(F["S_names"]))}
        if not kept or best < self.theta_deliver:
            self._last_recall_media = []
            with self._lock:
                self._recall_meta[item.get("id", "")] = meta
            return []
        notes, used = [], 0
        budget = int(self.ctx_chars)
        bridged = self._bridge_set(kept, cscore, best, entries)
        for r, i in enumerate(kept):
            e = entries[i]
            how_i = f"text {float(s_txt[i]):.2f}" + "".join(
                f", {m} {float(mods[m][i]):.2f}" for m in mods if mods[m][i] > -1.0)
            note = self._note(e, q, qv, how_i, full=(r < int(self.full_top)))
            if i in bridged and not self.render_text:
                note += self._bridge_text(e)      # otherwise the note already carries the rendering
            if notes and used + len(note) > budget:
                break
            notes.append(note); used += len(note)
            meta["kept"].append({"rank": r, "idx": i, "stream": e.get("stream"),
                                 "score": round(float(cscore[i]), 4), "how": how_i,
                                 "n_files": len(e.get("media") or []),
                                 "superseded": bool(e.get("superseded")),
                                 "own_stream": (e.get("stream") or "") == own_stream})
        files = self._files(kept[: len(notes)], cscore, best, entries, item, skip=bridged)
        meta["n_files_delivered"] = len(files)
        self._last_recall_media = files
        with self._lock:
            self._recall_meta[item.get("id", "")] = meta
        return notes

    def _note(self, e: dict, q: str, qv, how: str, full: bool = False) -> str:
        text = e["text"]
        head, _, body = text.partition("\n")
        passages = e.get("passages") or []
        if full:
            body = body[: max(int(self.ctx_chars), int(self.note_chars))]
        elif passages and e.get("pvecs"):
            mat, norms = _stack(e["pvecs"])
            j = int(np.argmax(_cos_many(qv, mat, norms)))
            body = passages[j]
        raw_head = head.split("] ", 1)[-1] if head.startswith("[") else head
        if raw_head and body.startswith(raw_head):
            body = body[len(raw_head):].lstrip("\n")
        if not full:
            body = self._window(body, q)
        # media are named by their stem: that is the identifier the stream itself uses
        # (Mem-Gallery's D4_IMG_001 is the conversation's D4:IMG_001), and an extension
        # only adds a token the scorer cannot match
        names = ", ".join(Path(p).stem for p in (e.get("media") or [])[:8])
        stream = Path(e.get("stream") or "").stem
        tag = "[recalled from stream " + stream + "; matched by " + how + \
              (f"; files: {names}" if names else "") + "]"
        if e.get("superseded"):
            tag = "[superseded] " + tag
        return f"{tag} {head}\n{body}" if body else f"{tag} {head}"

    def _window(self, body: str, q: str) -> str:
        """The `note_chars` window of the unit densest in query terms."""
        w = int(self.note_chars)
        if len(body) <= w:
            return body
        terms = [t for t in set(_tokens(q)) if len(t) > 2]
        low = body.lower()
        best, best_n = 0, -1
        for st in range(0, len(body) - w + 1, max(1, w // 4)):
            seg = low[st:st + w]
            n = sum(1 for t in terms if t in seg)
            if n > best_n:
                best, best_n = st, n
        return body[best:best + w]

    def _bridge_set(self, kept: list, cscore, best: float, entries: list) -> set:
        """Edges whose media go out as the shared text rendering inside their own note
        instead of as files: every edge holding a medium the backbone cannot read natively."""
        if self.bridge == "off" or not kept:
            return set()
        accepts = _accepts()
        if accepts >= {"text", "image", "video", "audio"}:
            return set()
        # rendered text is not subject to the file-payload margin
        edges = kept[: int(self.files_from_top)] if self.files_from_top else list(kept)
        if accepts == {"text"}:
            edges = edges[: int(self.text_only_files)]
        want = {"text", "image", "video", "audio"} - set(accepts)
        return {i for i in edges if any(MODALITY_OF.get(Path(p).suffix.lower()) in want
                                        for p in (entries[i].get("media") or []))}

    def _bridge_text(self, e: dict) -> str:
        caps = []
        for p in (e.get("media") or [])[: int(self.max_media)]:
            try:
                c = data.caption_file(p)
            except Exception:                                    # noqa: BLE001
                c = ""
            if c:
                caps.append(c.strip())
        return ("\n  rendered: " + "\n  rendered: ".join(caps)) if caps else ""

    def _files(self, kept: list, cscore, best: float, entries: list, item: dict,
               skip: set | None = None) -> list:
        if not kept:
            return []
        thr = max(float(self.theta2), best - float(self.margin2))
        accepts = _accepts()
        edges = [i for i in kept if cscore[i] >= thr]
        if self.files_from_top:
            edges = edges[: int(self.files_from_top)]
        if accepts == {"text"}:
            edges = edges[: int(self.text_only_files)]
        if skip:
            edges = [i for i in edges if i not in skip]     # rendered inline instead
        q_bytes = 0
        for p in item.get("_media") or []:
            try:
                q_bytes += os.path.getsize(p)
            except OSError:
                pass
        budget = min(int(self.max_recall_bytes), max(0, int(self.payload_cap_bytes) - q_bytes))
        cands = []
        for r, i in enumerate(edges):
            for p in entries[i].get("media") or []:
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                cands.append((r, float(cscore[i]), sz, p))
        cands.sort(key=lambda x: (x[0], x[2]))
        out, used, seen = [], 0, set()
        for _r, _s, sz, p in cands:
            if p in seen or len(out) >= self.max_recall_media:
                continue
            if out and used + sz > budget:
                continue
            seen.add(p); out.append(p); used += sz
        return out

    # ── stats for the run summary ─────────────────────────────────────────────
    def store_stats(self) -> dict:
        F = self._build() if self._store else {"n": 0}
        return {"entries": F.get("n", 0), "nodes": len(self._nodes),
                "streams": len(self._stream_state), "merges": self._n_merges,
                "supersedes": self._n_supersedes,
                "archived": int(F["archived"].sum()) if F.get("n") else 0,
                "adjacent_edges": len(F.get("adj", {})) if F.get("n") else 0}
