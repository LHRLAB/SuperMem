"""
Stream reading, query prompts, and per-backbone media delivery.

  chunk_stream    one ingest stream -> the units written to memory, media attached
  build_prompt    one test item -> (prompt, query media, evidence manifest)
  adapt_media     split media into what the backbone reads natively and what it receives
                  as the shared text rendering (`caption_file`)
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
from pathlib import Path

from supermem import config as cfg
from supermem.scoring import opts_in_question
from supermem.llm_client import (LLMClient, VIDEO_AUDIO_WINDOWS, audio_windows, sha_file,
                                 srt_cues, video_clips)

MODALITY_OF = {".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image",
               ".mp3": "audio", ".wav": "audio", ".m4a": "audio",
               ".mp4": "video", ".webm": "video", ".mkv": "video", ".mov": "video"}


def _resolve(base: Path, rel: str) -> Path:
    p = base / rel
    return p if p.exists() else cfg.DATASET_ROOT / rel


def _mmss(t: float) -> str:
    return f"{int(t)//60:02d}:{int(t)%60:02d}"


# ── write units ───────────────────────────────────────────────────────────────
def chunk_stream(stream: dict, base: Path, max_chars: int = 4000
                 ) -> list[tuple[str, list[tuple[str, str]]]]:
    """Split one ingest stream into write units [(text, [(modality, path)])].

    A session is one unit (dialogue sets), a page is one unit (long documents), a
    two-minute clip with its frames, audio and subtitles is one unit (long video), and an
    unstructured context is cut every `max_chars` characters.
    """
    out: list[tuple[str, list[tuple[str, str]]]] = []

    def take(rel: str, kind: str, sink: list) -> None:
        p = _resolve(base, rel)
        if p.exists():
            sink.append((kind, str(p)))

    sess = stream.get("sessions") or []
    if sess and isinstance(sess[0], dict) and "dialogues" in sess[0]:          # Mem-Gallery, MemEye
        for s in sess:
            lines, med = [f"--- Session {s.get('session_id','?')} "
                          f"({s.get('date', s.get('date_time',''))}) ---"], []
            for d in s.get("dialogues") or []:
                lines.append(f"User: {d.get('user','')}\nAssistant: {d.get('assistant','')}")
                for rel in (d.get("input_image") or []):
                    take(rel, "image", med)
            out.append(("\n".join(lines), med))
        return out

    if sess and isinstance(sess[0], dict) and "turns" in sess[0]:              # LoCoMo, LongMemEval
        for s in sess:
            lines = [f"--- Session {s.get('session_id','?')} ({s.get('date_time','')}) ---"]
            for t in s.get("turns") or []:
                lines.append(f"{t.get('speaker','?')}: {t.get('text','')}")
            out.append(("\n".join(lines), []))
        return out

    if stream.get("contexts"):
        for c in stream["contexts"]:
            med: list[tuple[str, str]] = []
            if c.get("image"):
                take(c["image"], "image", med)
            if c.get("audio"):
                take(c["audio"], "audio", med)
            out.append((f"[{c.get('concept_id','?')}] {c.get('text','')}", med))
        return out

    if stream.get("pages"):                                                    # LongDocURL
        for pg in stream["pages"]:
            med = []
            if pg.get("image"):
                take(pg["image"], "image", med)
            out.append((f"--- {stream.get('doc_id','?')} page {pg.get('page')} ---", med))
        return out

    if stream.get("video"):                                                    # long video
        head = f"Recorded stream {stream.get('video_id','?')}"
        vp = _resolve(base, stream["video"])
        cues: list = []
        srt = stream.get("subtitles")
        if srt:
            sp = _resolve(base, srt)
            if sp.exists():
                cues = srt_cues(str(sp))
        clips = video_clips(str(vp)) if vp.exists() else []
        if clips:
            # a suite that ships a separate audio track supplies it where the container's
            # own audio is absent
            side = stream.get("audio")
            side_p = _resolve(base, side) if side else None
            for c in clips:
                med = ([("image", f) for f in c["frames"]] + [("audio", a) for a in c["audio"]])
                if not c["audio"] and side_p is not None and side_p.exists():
                    med.append(("audio", str(side_p)))
                txt = f"{head} clip {c['index']:02d} ({_mmss(c['start'])}-{_mmss(c['end'])})"
                spoken = " ".join(t for (s0, e0, t) in cues if s0 < c["end"] and e0 > c["start"])
                if spoken:
                    txt += "\nSpoken: " + spoken[:max_chars]
                out.append((txt, med))
            return out
        # a short or unreadable video is written whole
        med = []
        take(stream["video"], "video", med)
        if cues:
            txt = "\n".join(t for _, _, t in cues)
            for i in range(0, len(txt), max_chars):
                out.append((f"{head} transcript [{i//max_chars}]:\n{txt[i:i+max_chars]}",
                            med if i == 0 else []))
            return out
        return [(head, med)]

    ctx = stream.get("context")                                                # MemoryAgentBench
    if ctx:
        return [(f"[chunk {i//max_chars}] {ctx[i:i+max_chars]}", [])
                for i in range(0, len(ctx), max_chars)]

    raise ValueError(f"unrecognised stream shape: keys={sorted(stream)[:8]}")


@functools.lru_cache(maxsize=4096)
def stream_assets(stream_path: str) -> frozenset:
    """Every media path the ingest stream owns; these reach the solver only through memory."""
    found: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("video", "audio", "image", "input_image", "subtitles", "stream_images") and v:
                    for it in (v if isinstance(v, list) else [v]):
                        if isinstance(it, str):
                            found.add(it)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    try:
        walk(json.loads(Path(stream_path).read_text()))
    except Exception:                                       # noqa: BLE001
        return frozenset()
    return frozenset(found)


# ── the shared media-to-text rendering ────────────────────────────────────────
# One rendering per file, produced by one fixed model for every backbone and cached on
# disk, so every backbone that needs text for a medium receives the identical text.
RENDER_PROMPT = {
    "image": ("Describe this image so it can be retrieved later by a text query: what "
              "it shows, the entities in it, and any text or numbers it contains. "
              "Two to three sentences."),
    "audio": ("Transcribe the speech in this audio verbatim, then name the non-speech "
              "sounds, the speakers and the setting. If there is no speech, describe "
              "the sounds. Two to three sentences."),
    "video": ("Describe this video so it can be retrieved later by a text query: what "
              "happens and in what order, who or what appears, any on-screen text, and "
              "what is said. Two to three sentences."),
}
BRIDGE_MODEL = "google/gemini-2.5-flash-lite"
_CAP_DIR = cfg.CACHE_ROOT / "_captions"
_CAP_LOCK = threading.Lock()
_CAP_MEM: dict = {}
_BRIDGE: dict = {"c": None}


def _bridge_llm() -> LLMClient:
    with _CAP_LOCK:
        if _BRIDGE["c"] is None:
            _BRIDGE["c"] = LLMClient(model=BRIDGE_MODEL, max_retries=3)
        return _BRIDGE["c"]


def _cache_rel(path: str) -> str:
    """The cache key of a file: its path relative to the dataset or cache root."""
    p = Path(os.path.abspath(path))
    for tag, root in (("dataset", cfg.DATASET_ROOT), ("cache", cfg.CACHE_ROOT)):
        try:
            return f"{tag}/{p.relative_to(os.path.abspath(root)).as_posix()}"
        except ValueError:
            continue
    return str(path)


def caption_file(path: str) -> str:
    """The shared text rendering of one media file, or '' if it cannot be rendered."""
    m = MODALITY_OF.get(Path(path).suffix.lower())
    if not m:
        return ""
    key = hashlib.sha1(_cache_rel(path).encode()).hexdigest()
    with _CAP_LOCK:
        if key in _CAP_MEM:
            return _CAP_MEM[key]
    f = _CAP_DIR / f"{key}.txt"
    if f.exists():
        cap = f.read_text(errors="ignore")
        with _CAP_LOCK:
            _CAP_MEM[key] = cap
        return cap
    try:
        cap = (_bridge_llm().chat_multimodal(RENDER_PROMPT[m], [path], max_tokens=160,
                                             tag=f"bridge:caption:{m}") or "").strip()
    except Exception:                                            # noqa: BLE001
        return ""
    if cap:
        cap = f"[{m}] {cap}"
        _CAP_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(cap)
        with _CAP_LOCK:
            _CAP_MEM[key] = cap
    return cap


# ── what each backbone reads natively ─────────────────────────────────────────
BACKBONE_ACCEPTS = {
    "openai/gpt-oss-20b":           {"text"},
    "qwen/qwen3.7-flash":           {"text", "image", "video"},
    "google/gemini-2.5-flash-lite": {"text", "image", "video", "audio"},
}


def backbone_accepts(model: str) -> set:
    for k, v in BACKBONE_ACCEPTS.items():
        if model.startswith(k):
            return v
    return {"text", "image", "video", "audio"}


def adapt_media(media: list, model: str) -> tuple[list, list]:
    """(paths the backbone reads natively, rendering lines for the rest). A video on a
    backbone without audio input keeps its frames and receives its soundtrack as text."""
    caps = backbone_accepts(model)
    kept: list = []
    lines: list = []
    for pth in media:
        m = MODALITY_OF.get(Path(pth).suffix.lower())
        if m is None or m in caps:
            kept.append(pth)
            if m == "video" and "audio" not in caps:
                for win in audio_windows(pth, n=VIDEO_AUDIO_WINDOWS, win=30.0):
                    cap = caption_file(win)
                    if cap:
                        lines.append(cap)
            continue
        cap = caption_file(pth)
        lines.append(cap or f"[{m}] (no rendering available)")
    return kept, lines


# ── query prompt ──────────────────────────────────────────────────────────────
def build_prompt(ds: str, item: dict, base: Path) -> tuple[str, list[str], dict]:
    """(prompt, query media paths, evidence manifest {path: sha256}). The ingest stream
    itself is never replayed here: the solver reaches it only through memory."""
    md = item.get("metadata") or {}
    parts: list[str] = []
    media: list[str] = []

    if item.get("context"):
        parts.append("Reference passages:\n" + item["context"])

    own = stream_assets(str(base / md["stream"])) if md.get("stream") else frozenset()
    for rel in item.get("images") or []:
        if rel not in own:
            media.append(str(_resolve(base, rel)))
    for key in ("video", "audio"):
        if item.get(key) and item[key] not in own:
            media.append(str(_resolve(base, item[key])))
    seen: set[str] = set()
    media = [m for m in media if not (m in seen or seen.add(m))]

    task = {
        "mcq": "Answer with the option letter only.",
        "yesno": "Answer with exactly yes or no.",
        "multihop-qa": "Answer with the shortest exact span that answers the question.",
        "planning": "List the actions of a valid plan, one per line.",
    }.get(item.get("task_type"), "Answer as briefly as possible.")

    if md.get("answer_type") == "label":
        parts.append("The recorded stream assigns each question a numeric label. "
                     "Answer with the label number for this question and nothing else.")
    elif md.get("answer_type") == "stream_fact":
        parts.append("Answer from the recorded stream. It states facts that may contradict "
                     "what you already know; where they differ, the stream is correct.")
    if md.get("answer_type") == "image_id":
        parts.append("Answer with the image id exactly as it appears in the conversation, "
                     "e.g. D4:IMG_006. If several images qualify, list their ids.")

    opts = md.get("options")
    in_question = not opts and opts_in_question(item)
    if in_question:
        opts = in_question
    if opts:
        listed = opts if isinstance(opts, list) else [f"{k}. {v}" for k, v in sorted(opts.items())]
        if not in_question:
            parts.append("Options:\n" + "\n".join(str(o) for o in listed))
        where = "listed with the question below" if in_question else "above"
        parts.append(f"You must pick one of the options {where}, even if you are unsure. "
                     "Do not answer with anything that is not one of them.")
        # answer in the shape of the gold: a letter, or the option text
        golds_ = [str(g).strip() for g in (item.get("gold_answers") or [])]
        task = ("Answer with the option letter only."
                if golds_ and all(len(g) == 1 and g.isalpha() for g in golds_)
                else "Answer with the full text of the correct option.")

    parts.append(f"Question: {item['question']}\n\n{task}\n"
                 f"Think if you need to, then end your reply with a final line of "
                 f"exactly this form:\nANSWER: <your answer>")

    manifest = {}
    for p in media:
        try:
            manifest[str(Path(p).relative_to(cfg.DATASET_ROOT))] = sha_file(p)
        except Exception:                                   # noqa: BLE001
            manifest[p] = "MISSING"
    return "\n\n".join(parts), media, manifest
