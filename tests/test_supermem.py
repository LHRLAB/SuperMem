"""Unit tests for SuperMemMemory: no API calls, fake embeddings."""
import hashlib
import json
import os
import threading

import numpy as np
import pytest

from pathlib import Path

from supermem import memory as M
from supermem.agents import Frozen
from supermem.memory import SuperMemMemory, parse_clip_time, parse_tau, parse_wall_time, rule_relation

ROOT = Path(__file__).resolve().parents[1]

D = 8


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) or 1.0)


def hvec(s: str):
    rng = np.random.default_rng(int(hashlib.sha1(s.encode()).hexdigest()[:8], 16))
    return unit(rng.normal(size=D))


class FakeEmbed:
    def __init__(self):
        self.vec = {}
        self.cost = 0.0
        self.n_calls = 0

    def _get(self, key):
        self.n_calls += 1
        return list(self.vec.get(key, hvec(key)))

    def embed_one(self, text):
        return self._get(text)

    def embed(self, texts):
        return [self._get(t) for t in texts]

    def embed_media(self, path):
        return self._get(path)


# Each test isolates one mechanism under these knobs; the default configuration (the class
# defaults) is checked in test_defaults_are_frozen.
_TEST_KNOBS = dict(k1=5, ctx_chars=2000, note_chars=400, full_top=0,
                   files_from_top=0, margin2=0.08, theta_dup=0.93, w_lex=0.0, text_only_files=2, text_only_k1=0,
                   text_only_unit_rank=False, bridge="off", bridge_k1=0, render_text=False)


def mk(tmp_path, **kw):
    m = SuperMemMemory(**{**_TEST_KNOBS, **kw})
    m._embed = FakeEmbed()
    return m


def media(tmp_path, name, content=b"x"):
    p = tmp_path / name
    p.write_bytes(content)
    return str(p)


def ingest(m, text, stream="streams/s1.json", paths=()):
    m.write({"question": text, "_media": list(paths), "_stream": stream, "_ingest": True},
            {"trace": text, "pred": "", "correct": True})


def q(m, text, item_id="q1", paths=(), stream="streams/s1.json", **meta):
    item = {"id": item_id, "question": text, "_media": list(paths),
            "metadata": {"stream": stream, **meta}}
    notes = m.retrieve(item)
    return notes, m._last_recall_media, m.recall_meta_for(item_id)


# ── scoring ───────────────────────────────────────────────────────────────────
def test_media_bonus_above_the_modality_median(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False)
    E = m._embed
    E.vec["query"] = unit([1, 0, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D1 (2024-05-01) ---\nA"] = unit([0.9, 0.436, 0, 0, 0, 0, 0, 0])   # cos .9
    E.vec["--- Session D2 (2024-05-02) ---\nB"] = unit([0.5, 0.866, 0, 0, 0, 0, 0, 0])   # cos .5
    E.vec["--- Session D3 (2024-05-03) ---\nC"] = unit([0.5, 0, 0, 0, 0.866, 0, 0, 0])   # cos .5
    b, c = media(tmp_path, "b.png", b"b"), media(tmp_path, "c.png", b"c")
    E.vec[b] = unit([0.95, 0, 0.312, 0, 0, 0, 0, 0])                                     # cos .95
    E.vec[c] = unit([0.55, 0, 0, 0.835, 0, 0, 0, 0])                                     # cos .55
    ingest(m, "--- Session D1 (2024-05-01) ---\nA")
    ingest(m, "--- Session D2 (2024-05-02) ---\nB", paths=[b])
    ingest(m, "--- Session D3 (2024-05-03) ---\nC", paths=[c])
    _, _, meta = q(m, "query")
    assert meta["kept"][0]["how"].startswith("text 0.90")            # A: .9, no media
    assert abs(meta["kept"][1]["score"] - 0.7) < 1e-3                 # B: .5 + (.95 - median .75)
    assert abs(meta["kept"][2]["score"] - 0.5) < 1e-3                 # C: below the median, no bonus


def test_gate_closes_below_theta_deliver(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.95, decay=False)
    E = m._embed
    E.vec["query"] = unit([1, 0, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D1 (2024-05-01) ---\nA"] = unit([0.9, 0.436, 0, 0, 0, 0, 0, 0])
    img = media(tmp_path, "a.png")
    ingest(m, "--- Session D1 (2024-05-01) ---\nA", paths=[img])
    notes, files, meta = q(m, "query")
    assert notes == [] and files == [] and meta["gate_closed"]


def test_similarity_floor(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False)
    assert m.sim_floor == 0.35
    E = m._embed
    E.vec["query"] = unit([1, 0, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D1 (2024-05-01) ---\nA"] = unit([0.2, 0.98, 0, 0, 0, 0, 0, 0])
    ingest(m, "--- Session D1 (2024-05-01) ---\nA")
    notes, _, _ = q(m, "query")
    assert notes == []


# ── super level and one hop ──────────────────────────────────────────────────
def test_super_level_keeps_top_k2_streams(tmp_path):
    m = mk(tmp_path, k2=1, theta_deliver=0.0, decay=False, super_mix=1.0, k1=3)
    E = m._embed
    qv = unit([1, 0, 0, 0, 0, 0, 0, 0]); E.vec["query"] = qv
    # stream A: two edges near q on average; stream B: one edge very near q, one far
    E.vec["--- Session D1 (2024-05-01) ---\nA1"] = unit([0.8, 0.6, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D2 (2024-05-02) ---\nA2"] = unit([0.8, 0, 0.6, 0, 0, 0, 0, 0])
    E.vec["--- Session D1 (2024-05-01) ---\nB1"] = unit([0.95, 0.31, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D2 (2024-05-02) ---\nB2"] = unit([0.0, 1, 0, 0, 0, 0, 0, 0])
    ingest(m, "--- Session D1 (2024-05-01) ---\nA1", stream="streams/A.json")
    ingest(m, "--- Session D2 (2024-05-02) ---\nA2", stream="streams/A.json")
    ingest(m, "--- Session D1 (2024-05-01) ---\nB1", stream="streams/B.json")
    ingest(m, "--- Session D2 (2024-05-02) ---\nB2", stream="streams/B.json")
    _, _, meta = q(m, "query", stream="streams/A.json")
    assert {k["stream"] for k in meta["kept"]} == {"streams/A.json"}   # super_mix=1: mean wins
    m.k2 = 0
    _, _, meta = q(m, "query", stream="streams/A.json")
    assert meta["kept"][0]["stream"] == "streams/B.json"                # flat: B1 is the best edge


def test_one_hop_bonus_via_shared_file(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, delta_hop=0.15, k1=2)
    E = m._embed
    E.vec["query"] = unit([1, 0, 0, 0, 0, 0, 0, 0])
    shared = media(tmp_path, "shared.png", b"same bytes")
    E.vec[shared] = unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])                     # cos .6 with q
    # A = .9, B = .5, C = .6 (the shared image sits at its own median: no bonus) -> without
    # the hop C outranks B; B shares the image node with the seed A, so +.15 lifts it to .65 > .6
    E.vec["--- Session D1 (2024-05-01) ---\nA"] = unit([0.9, 0.436, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D2 (2024-05-02) ---\nB"] = unit([0.5, 0.866, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D3 (2024-05-03) ---\nC"] = unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    ingest(m, "--- Session D1 (2024-05-01) ---\nA", paths=[shared])
    ingest(m, "--- Session D2 (2024-05-02) ---\nB", paths=[shared])   # shares the node with A
    ingest(m, "--- Session D3 (2024-05-03) ---\nC")
    _, _, meta = q(m, "query")
    ranks = [k["stream"] for k in meta["kept"]]
    heads = [m._store[k["idx"]]["q"].split("\n")[0] for k in meta["kept"]]
    assert heads[0].endswith("D1 (2024-05-01) ---") and heads[1].endswith("D2 (2024-05-02) ---")
    m.delta_hop = 0.0
    _, _, meta = q(m, "query")
    heads = [m._store[k["idx"]]["q"].split("\n")[0] for k in meta["kept"]]
    assert heads[1].endswith("D3 (2024-05-03) ---")


# ── structure ────────────────────────────────────────────────────────────────
def test_unit_edge_keeps_every_media_node(tmp_path):
    m = mk(tmp_path, decay=False)
    imgs = [media(tmp_path, f"i{i}.png", bytes([i])) for i in range(3)]
    ingest(m, "--- Session D1 (2024-05-01) ---\nA", paths=imgs)
    assert len(m._store) == 1 and len(m._store[0]["media"]) == 3


def test_merge_on_exact_duplicate(tmp_path):
    m = mk(tmp_path, decay=False)
    ingest(m, "--- Session D1 (2024-05-01) ---\nsame text")
    ingest(m, "--- Session D1 (2024-05-01) ---\nsame text")
    assert len(m._store) == 1 and m._store[0]["a"] == 2 and m._n_merges == 1


def test_rule_based_supersede_and_temporal_recall(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, theta_dup=0.9)
    E = m._embed
    v = unit([1, 0, 0, 0, 0, 0, 0, 0])
    old = "--- Session D1 (2024-05-01) ---\nUser: I have 2 cats now."
    new = "--- Session D2 (2024-06-01) ---\nUser: I have 3 cats now."
    E.vec[old] = v; E.vec[new] = v; E.vec["how many cats?"] = v
    E.vec["how many cats did I have before?"] = v
    ingest(m, old); ingest(m, new)
    assert m._store[0]["superseded"] and m._store[0]["text"].startswith("[superseded] ")
    assert m._store[1]["supersedes"] == 0 and m._n_supersedes == 1
    notes, _, meta = q(m, "how many cats?")
    assert len(notes) == 1 and "3 cats" in notes[0]
    notes, _, meta = q(m, "how many cats did I have before?")
    assert len(notes) == 2 and any(n.startswith("[superseded]") for n in notes)


def test_undecided_near_duplicates_are_kept_apart(tmp_path):
    m = mk(tmp_path, decay=False, theta_dup=0.9)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0])
    a = "--- Session D1 (2024-05-01) ---\nUser: my favourite colour is blue."
    b = "--- Session D2 (2024-06-01) ---\nUser: my favourite colour is green."
    c = "--- Session D3 (2024-07-01) ---\nUser: my favourite colour is red."
    for t in (a, b, c):
        m._embed.vec[t] = v
    ingest(m, a); ingest(m, b); ingest(m, c)
    assert len(m._store) == 3 and not any(e["superseded"] for e in m._store)
    m2 = mk(tmp_path, decay=False, theta_dup=0.9, consolidate=False)
    old = "--- Session D1 (2024-05-01) ---\nUser: I have 2 cats now."
    new = "--- Session D2 (2024-06-01) ---\nUser: I have 3 cats now."
    m2._embed.vec[old] = v; m2._embed.vec[new] = v
    ingest(m2, old); ingest(m2, new)
    assert not m2._store[0]["superseded"]


def test_distinct_units_are_inserted(tmp_path):
    m = mk(tmp_path, decay=False)
    for i in range(5):
        ingest(m, f"--- Session D{i} (2024-05-0{i+1}) ---\ntext {i} {'x'*i}")
    assert len(m._store) == 5


# ── decay, archival, recency ─────────────────────────────────────────────────
def test_archival_and_decay_switch(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, theta_archive=0.4, theta_dup=0.9)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0])
    old = "--- Session D1 (2024-05-01) ---\nUser: I have 2 cats now."
    new = "--- Session D2 (2024-06-01) ---\nUser: I have 3 cats now."
    m._embed.vec[old] = v; m._embed.vec[new] = v; m._embed.vec["before, how many cats?"] = v
    ingest(m, old); ingest(m, new)
    F = m._build()
    assert bool(F["archived"][0]) and not bool(F["archived"][1])       # omega(old)=ln2*0.5 < .4
    notes, _, _ = q(m, "before, how many cats?")
    assert len(notes) == 1                                             # archived: not even on a temporal cue
    m.decay = False; m._frozen = None
    F = m._build()
    assert not F["archived"].any()


def test_recency_prefers_newer_on_equal_similarity(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, half_life=2.0, consolidate=False)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0])
    old = "--- Session D1 (2023-01-01) ---\nA"
    new = "--- Session D2 (2024-01-01) ---\nB"
    m._embed.vec[old] = v; m._embed.vec[new] = v; m._embed.vec["q"] = v
    ingest(m, old); ingest(m, new)
    _, _, meta = q(m, "q")
    assert m._store[meta["kept"][0]["idx"]]["q"] == new
    assert meta["kept"][1]["score"] < meta["kept"][0]["score"]


# ── delivery ─────────────────────────────────────────────────────────────────
def test_file_budgets_and_text_only_backbone(tmp_path, monkeypatch):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, max_recall_media=3,
           margin2=1.0, theta2=0.0, text_only_files=1)
    E = m._embed
    E.vec["query"] = unit([1, 0, 0, 0, 0, 0, 0, 0])
    a = [media(tmp_path, f"a{i}.png", bytes([1, i] * 5)) for i in range(2)]
    b = [media(tmp_path, f"b{i}.png", bytes([2, i] * 5)) for i in range(2)]
    for p in a + b:
        E.vec[p] = unit([0.8, 0.6, 0, 0, 0, 0, 0, 0])                    # cos .8 with the query
    E.vec["--- Session D1 (2024-05-01) ---\nA"] = unit([0.9, 0.436, 0, 0, 0, 0, 0, 0])
    E.vec["--- Session D2 (2024-05-02) ---\nB"] = unit([0.8, 0.6, 0, 0, 0, 0, 0, 0])
    ingest(m, "--- Session D1 (2024-05-01) ---\nA", paths=a)
    ingest(m, "--- Session D2 (2024-05-02) ---\nB", paths=b)
    monkeypatch.setitem(M.RUN_MODEL, "model", "google/gemini-2.5-flash-lite")
    _, files, _ = q(m, "query")
    assert files == a + b[:1]                                          # whole edge first, then count cap
    monkeypatch.setitem(M.RUN_MODEL, "model", "openai/gpt-oss-20b")
    _, files, _ = q(m, "query")
    assert files == a                                                  # text-only: top edge only
    m.max_recall_bytes = 15
    monkeypatch.setitem(M.RUN_MODEL, "model", "google/gemini-2.5-flash-lite")
    _, files, _ = q(m, "query")
    assert files == a[:1]                                              # byte budget


def test_note_keeps_unit_header_and_ctx_budget(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, note_chars=30, ctx_chars=120,
           consolidate=False)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0]); m._embed.vec["q"] = v
    for i in range(4):
        t = f"--- Session D{i} (2024-05-0{i+1}) ---\n" + ("word " * 40).strip()
        m._embed.vec[t] = v
        ingest(m, t)
    notes, _, _ = q(m, "q")
    assert notes and "--- Session D" in notes[0] and " (" in notes[0]
    assert sum(len(n) for n in notes) <= 120 + len(notes[0])           # first always admitted


# ── concurrency and wrappers ─────────────────────────────────────────────────
def test_thread_local_media_handback(tmp_path):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, consolidate=False, k1=1,
           margin2=1.0, theta2=0.0)
    E = m._embed
    paths = []
    for i in range(32):
        v = np.zeros(D, dtype=np.float32); v[i % D] = 1.0
        v[(i // D) % D] += 0.5
        v = unit(v)
        t = f"--- Session D{i} (2024-05-01) ---\nT{i}"
        p = media(tmp_path, f"m{i}.png", bytes([i]))
        E.vec[t] = v; E.vec[p] = v; E.vec[f"Q{i}"] = v
        ingest(m, t, paths=[p]); paths.append(p)
    frozen = Frozen(m)
    got = {}
    barrier = threading.Barrier(32)

    def worker(i):
        barrier.wait()
        for _ in range(20):
            frozen.retrieve({"id": f"q{i}", "question": f"Q{i}", "_media": [], "metadata": {}})
            got.setdefault(i, set()).add(tuple(frozen._last_recall_media))
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(32)]
    [t.start() for t in ths]; [t.join() for t in ths]
    assert all(got[i] == {(paths[i],)} for i in range(32))


def test_frozen_passthrough(tmp_path):
    m = mk(tmp_path)
    f = Frozen(m)
    f._last_recall_media == []
    assert callable(getattr(f, "recall_meta_for", None)) and f.recall_meta_for("nope") is None
    f.write({"question": "x"}, {})
    assert len(m._store) == 0


# ── parsing and config ───────────────────────────────────────────────────────
def test_parse_tau_formats():
    assert parse_tau("--- Session D1 (1:10 pm on 27 March, 2023) ---\nA")[0] == "wall"
    assert parse_tau("--- Session ultrachat_322698 (2023/05/20 (Sat) 05:13) ---")[0] == "wall"
    assert parse_tau("--- Session D1 (2024-05-15) ---")[0] == "wall"
    assert parse_tau("[chunk 0] ['Chat Time: 2021/08/20 (Fri) 00:45', ...")[0] == "wall"
    assert parse_tau("--- 4066338 page 7 ---") == ("page", 7.0)
    assert parse_tau("Recorded stream v clip 07 (14:00-16:00)") == ("clip", 840)
    assert parse_tau("no time here") is None
    assert parse_wall_time("Current Date: 2023/05/30 (Tue) 20:10, Now Answer") is not None
    t1 = parse_wall_time("1:10 pm on 27 March, 2023"); t2 = parse_wall_time("2023/03/27 13:10")
    assert abs(t1 - t2) < 1


def test_rule_relation():
    assert rule_relation("I have 2 cats", "I have 3 cats") == "conflict"
    assert rule_relation("I have 2 cats", "I have 2 cats and a dog") == "same"
    assert rule_relation("blue", "green") == "undecided"


def test_config_file(tmp_path, monkeypatch):
    cfgp = tmp_path / "c.json"
    cfgp.write_text(json.dumps({"k1": 3, "theta_deliver": 0.6, "not_a_knob": 1}))
    monkeypatch.setenv("SUPERMEM_CFG", str(cfgp))
    m = SuperMemMemory()
    assert m.k1 == 3 and m.succ_k == 3 and m.theta_deliver == 0.6 and len(m.cfg_sha) == 64
    monkeypatch.delenv("SUPERMEM_CFG")
    assert SuperMemMemory().k1 == 8


def test_defaults_are_frozen(monkeypatch):
    """The class defaults are the default configuration (configs/supermem.json)."""
    monkeypatch.delenv("SUPERMEM_CFG", raising=False)
    frozen = M.split_config(json.loads((ROOT / "configs" / "supermem.json").read_text()))[0]
    m = SuperMemMemory()
    assert set(frozen) == set(SuperMemMemory.KNOBS)
    assert {k: getattr(m, k) for k in frozen} == frozen


def test_clip_time_reference_penalises_future_clips(tmp_path):
    assert parse_clip_time("27:33") == 27 * 60 + 33 and parse_clip_time("1:02:03") == 3723
    assert parse_clip_time("2024-05-01") is None
    m = mk(tmp_path, k2=0, theta_deliver=0.0, consolidate=False, half_life=1e9)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0]); m._embed.vec["q"] = v
    early = "Recorded stream v clip 02 (04:00-06:00)\nSpoken: a"
    late = "Recorded stream v clip 20 (40:00-42:00)\nSpoken: b"
    m._embed.vec[early] = v; m._embed.vec[late] = v
    ingest(m, early, stream="streams/v.json"); ingest(m, late, stream="streams/v.json")
    _, _, meta = q(m, "q", stream="streams/v.json", timestamp="27:33")
    assert m._store[meta["kept"][0]["idx"]]["q"] == early and meta["kept"][1]["score"] < meta["kept"][0]["score"]
    _, _, meta = q(m, "q", stream="streams/v.json")
    assert abs(meta["kept"][0]["score"] - meta["kept"][1]["score"]) < 1e-6


def test_text_only_backbone_delivers_fewer_edges(tmp_path, monkeypatch):
    m = mk(tmp_path, k2=0, theta_deliver=0.0, decay=False, consolidate=False, k1=5, text_only_k1=2)
    v = unit([1, 0, 0, 0, 0, 0, 0, 0]); m._embed.vec["q"] = v
    for i in range(5):
        t = f"--- Session D{i} (2024-05-0{i+1}) ---\nbody {i}"
        m._embed.vec[t] = v; ingest(m, t)
    monkeypatch.setitem(M.RUN_MODEL, "model", "openai/gpt-oss-20b")
    notes, _, _ = q(m, "q"); assert len(notes) == 2
    monkeypatch.setitem(M.RUN_MODEL, "model", "google/gemini-2.5-flash-lite")
    notes, _, _ = q(m, "q"); assert len(notes) == 5
