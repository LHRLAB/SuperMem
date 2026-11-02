"""
OpenRouter clients (OpenAI-compatible) for generation and embedding, plus the media
helpers they share (clip cutting, frame sampling, audio windows).

  generation   text + image + audio + video, per backbone
  embedding    google/gemini-embedding-2: text, images and audio in one space

Every request is appended to a JSONL audit log (model, tokens, cost, latency, payload hash).
"""
from __future__ import annotations

import array
import base64
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from openai import OpenAI

from supermem import config as cfg

_KEY_FILE = cfg.PROJECT_ROOT / "api_key_openrouter.txt"

_MIME = {
    "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
    "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp",
    "mp4": "video/mp4", "mov": "video/quicktime", "webm": "video/webm",
    "mkv": "video/x-matroska", "avi": "video/x-msvideo", "m4v": "video/x-m4v",
    "wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
    "m4a": "audio/mp4", "ogg": "audio/ogg", "aac": "audio/aac", "opus": "audio/opus",
    "pdf": "application/pdf",
}
_IMG_EXT   = {"jpg", "jpeg", "png", "gif", "webp", "bmp"}
_VIDEO_EXT = {"mp4", "mov", "webm", "mkv", "avi", "m4v"}
_AUDIO_EXT = {"wav", "mp3", "flac", "m4a", "ogg", "aac", "opus"}
_DOC_EXT   = {"pdf"}


def openrouter_api_key() -> str:
    """OPENROUTER_API_KEY, else api_key_openrouter.txt at the repository root."""
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key and _KEY_FILE.exists():
        key = _KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError(f"No OpenRouter key: set OPENROUTER_API_KEY or write it to {_KEY_FILE}")
    return key


# ── audit log ─────────────────────────────────────────────────────────────────
class _AuditLog:
    """Append-only JSONL record of every API call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._path: Optional[Path] = None
        self.n_calls = 0
        self.cost = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.substitutions: Dict[str, int] = {}

    @property
    def path(self) -> Path:
        if self._path is None:
            p = os.getenv("SUPERMEM_AUDIT_LOG") or str(cfg.RESULTS_ROOT / "audit" / f"api_{os.getpid()}.jsonl")
            self._path = Path(p)
            self._path.parent.mkdir(parents=True, exist_ok=True)
        return self._path

    def record(self, **rec: Any) -> None:
        u = rec.get("usage") or {}
        with self._lock:
            self.n_calls += 1
            self.cost += float(u.get("cost") or 0.0)
            self.prompt_tokens += int(u.get("prompt_tokens") or 0)
            self.completion_tokens += int(u.get("completion_tokens") or 0)
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def note_subst(self, path: str, n_frames: int) -> None:
        with self._lock:
            self.substitutions[path] = n_frames

    def summary(self) -> Dict[str, Any]:
        return {"n_calls": self.n_calls, "cost_usd": round(self.cost, 6),
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "audit_log": str(self.path)}


AUDIT = _AuditLog()


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    return f"data:{_MIME.get(ext, 'application/octet-stream')};base64,{_b64(path)}"


# A video larger than this is sent as sampled frames (plus audio windows where the backbone
# takes audio) instead of being inlined whole.
MAX_INLINE_VIDEO_MB = 24.0
VIDEO_SAMPLE_FRAMES = 12
VIDEO_AUDIO_WINDOWS = 4
# Backbones whose completion budget is shared with a reasoning channel; they get a larger
# budget and low reasoning effort. SUPERMEM_REASONING_EXTRA adds a pattern for one run.
REASONING_BACKBONE = re.compile(r"gpt-oss|o[134]-|deepseek-r1|qwq"
                                + ("|" + os.environ["SUPERMEM_REASONING_EXTRA"]
                                   if os.environ.get("SUPERMEM_REASONING_EXTRA") else ""), re.I)
REASONING_MIN_TOKENS = 6000
# extra attempts granted to rate limits and transient provider errors
RATE_LIMIT_EXTRA_TRIES = 5


class TooLargeToInline(Exception):
    """Video past MAX_INLINE_VIDEO_MB; the caller substitutes sampled frames."""


def media_part(path: str) -> Dict[str, Any]:
    """The chat content part for this file's modality."""
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext in _VIDEO_EXT:
        try:
            if os.path.getsize(path) / 2**20 > MAX_INLINE_VIDEO_MB:
                raise TooLargeToInline(path)
        except OSError:
            pass
    url = _data_url(path)
    if ext in _IMG_EXT:
        return {"type": "image_url", "image_url": {"url": url}}
    if ext in _VIDEO_EXT:
        return {"type": "video_url", "video_url": {"url": url}}
    if ext in _AUDIO_EXT:
        fmt = "mp3" if ext == "mp3" else ("wav" if ext == "wav" else ext)
        return {"type": "input_audio", "input_audio": {"data": _b64(path), "format": fmt}}
    if ext in _DOC_EXT:
        return {"type": "file", "file": {"filename": os.path.basename(path), "file_data": url}}
    raise ValueError(f"Unsupported media type: {path}")


# ── media helpers (ffmpeg; outputs cached under CACHE_ROOT) ───────────────────
def media_duration(path: str) -> float:
    try:
        return float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path], capture_output=True, text=True,
            timeout=60).stdout.strip() or "0")
    except Exception:                                                # noqa: BLE001
        return 0.0


def video_frames(path: str, n: int = 4, width: int = 320) -> List[str]:
    """`n` frames spread over the video, as small JPEGs."""
    key = hashlib.sha1(f"{path}|{n}|{width}".encode()).hexdigest()[:16]
    root = cfg.CACHE_ROOT / "_frames" / key
    have = sorted(root.glob("f*.jpg"))
    if len(have) >= n:
        return [str(f) for f in have]
    root.mkdir(parents=True, exist_ok=True)
    dur = media_duration(path)
    step = max(1.0, dur / (n + 1)) if dur else 8.0
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path,
                    "-vf", f"fps=1/{step},scale={width}:-1", "-frames:v", str(n),
                    str(root / "f%d.jpg")], capture_output=True, timeout=180)
    return [str(f) for f in sorted(root.glob("f*.jpg"))]


# long audio is embedded as a few evenly spaced windows whose vectors are averaged
MAX_AUDIO_S = 120.0


def audio_windows(path: str, n: int = 3, win: float = 40.0) -> List[str]:
    """`n` mp3 windows of `win` seconds spread over a track."""
    root = cfg.CACHE_ROOT / "_frames" / hashlib.sha1(path.encode()).hexdigest()[:16]
    have = sorted(root.glob("a*.mp3"))
    if have:
        return [str(f) for f in have]
    root.mkdir(parents=True, exist_ok=True)
    dur = media_duration(path)
    if dur <= 0:
        return []
    starts = [max(0.0, (dur - win) * i / max(1, n - 1)) for i in range(n)] if dur > win else [0.0]
    for i, st in enumerate(starts):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{st:.2f}", "-t",
                        f"{win:.2f}", "-i", path, "-vn", "-ac", "1", "-b:a", "64k",
                        str(root / f"a{i}.mp3")], capture_output=True, timeout=180)
    return [str(f) for f in sorted(root.glob("a*.mp3"))]


def srt_cues(path: str) -> List[tuple]:
    """(start_s, end_s, text) cues of an .srt file."""
    def t(x):
        h, m, rest = x.split(":")
        sec, ms = rest.replace(",", ".").split(".")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000.0
    out = []
    try:
        blocks = re.split(r"\n\s*\n", open(path, errors="ignore").read().strip())
    except OSError:
        return out
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        m = re.search(r"([\d:,.]+)\s*-->\s*([\d:,.]+)", b)
        if not m:
            continue
        try:
            out.append((t(m.group(1)), t(m.group(2)), " ".join(lines[2:] or lines[1:])))
        except Exception:                                            # noqa: BLE001
            continue
    return out


def video_clips(path: str, clip_s: float = 120.0, per_clip: int = 3, width: int = 320) -> List[dict]:
    """Cut a long video into fixed clips, each carrying its own frames and audio segment."""
    dur = media_duration(path)
    if dur <= 0:
        return []
    key = hashlib.sha1(f"clips|{path}|{clip_s}|{per_clip}|{width}".encode()).hexdigest()[:16]
    root = cfg.CACHE_ROOT / "_clips" / key
    frames = sorted(root.glob("f*.jpg"))
    auds = sorted(root.glob("a*.mp3"))
    if not frames:
        # extract privately, publish with one rename, so concurrent workers never read a
        # half-written clip list
        tmp = root.parent / f".{key}.{os.getpid()}.{threading.get_ident()}"
        tmp.mkdir(parents=True, exist_ok=True)
        step = clip_s / per_clip
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path,
                        "-vf", f"fps=1/{step},scale={width}:-1", str(tmp / "f%05d.jpg")],
                       capture_output=True, timeout=1800)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-vn",
                        "-ac", "1", "-b:a", "32k", "-f", "segment",
                        "-segment_time", str(clip_s), str(tmp / "a%05d.mp3")],
                       capture_output=True, timeout=1800)
        try:
            os.replace(tmp, root)
        except OSError:                                          # another worker won
            shutil.rmtree(tmp, ignore_errors=True)
        frames = sorted(root.glob("f*.jpg"))
        auds = sorted(root.glob("a*.mp3"))
    n = max(len(auds), -(-len(frames) // per_clip)) or 1
    out = []
    for i in range(n):
        out.append({
            "index": i, "start": i * clip_s, "end": min(dur, (i + 1) * clip_s),
            "frames": [str(f) for f in frames[i * per_clip:(i + 1) * per_clip]],
            "audio": [str(auds[i])] if i < len(auds) else [],
        })
    return [c for c in out if c["frames"] or c["audio"]]


# ── generation ────────────────────────────────────────────────────────────────
class LLMClient:
    """Chat completions: text + image + audio + video + PDF."""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, max_retries: int = 5,
                 timeout: Optional[float] = None) -> None:
        self.model = model or cfg.LLM_MODEL
        self.max_retries = max_retries
        self.cost = 0.0          # USD spent by this client
        self.n_calls = 0
        self._client = OpenAI(
            api_key=api_key or openrouter_api_key(),
            base_url=base_url or cfg.OPENROUTER_BASE_URL,
            timeout=float(os.getenv("OPENROUTER_TIMEOUT", timeout or 180)),
            max_retries=0,                      # retries are handled below
        )

    def accepts_audio(self) -> bool:
        from supermem.data import backbone_accepts
        return "audio" in backbone_accepts(self.model)

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 2048,
             tag: str = "", plugins: Optional[list] = None) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        extra: Dict[str, Any] = {"usage": {"include": True}}
        if plugins:
            extra["plugins"] = plugins
        if REASONING_BACKBONE.search(self.model or ""):
            max_tokens = max(max_tokens, REASONING_MIN_TOKENS)
            extra = {**extra, "reasoning": {"effort": "low"}}
        body: Dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": temperature, "max_tokens": max_tokens,
                                "extra_body": extra}

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + RATE_LIMIT_EXTRA_TRIES):
            t0 = time.time()
            try:
                resp = self._client.chat.completions.create(**body)
                if not getattr(resp, "choices", None):
                    err = getattr(resp, "error", None) or getattr(resp, "model_extra", {}) or {}
                    raise RuntimeError(f"no choices in response: {json.dumps(err, default=str)[:300]}")
                usage = resp.usage.model_dump() if resp.usage else {}
                fr = resp.choices[0].finish_reason
                if (resp.choices[0].message.content or "").strip() and \
                        int(usage.get("prompt_tokens") or 0) == 0 and attempt < self.max_retries - 1:
                    raise RuntimeError("zero-usage response")
                if fr in ("error", "content_filter"):
                    raise RuntimeError(f"provider finish_reason={fr}: "
                                       f"{(resp.choices[0].message.content or '')[:120]!r}")
                # an empty (but billed) reply is retried; "" is returned only once the
                # retries are spent
                if not (resp.choices[0].message.content or "").strip() \
                        and attempt < self.max_retries - 1:
                    self.cost += float(usage.get("cost") or 0.0)
                    self.n_calls += 1
                    raise RuntimeError(f"empty reply (finish_reason={fr}, "
                                       f"completion_tokens={usage.get('completion_tokens')})")
                self.cost += float(usage.get("cost") or 0.0)
                self.n_calls += 1
                out = resp.choices[0].message.content or ""
                AUDIT.record(ts=time.time(), tag=tag, model=self.model, kind="chat",
                             latency_s=round(time.time() - t0, 3),
                             req_sha=_sha_messages(messages), usage=usage,
                             finish_reason=resp.choices[0].finish_reason,
                             out_chars=len(out), attempt=attempt)
                return out
            except Exception as e:                                  # noqa: BLE001
                last_err = e
                AUDIT.record(ts=time.time(), tag=tag, model=self.model, kind="chat",
                             latency_s=round(time.time() - t0, 3),
                             req_sha=_sha_messages(messages), error=repr(e)[:300],
                             attempt=attempt)
                # rate limits and transient provider errors get a longer back-off ladder
                r = repr(e); rl = r.lower()
                limited = ("429" in r or "rate-limit" in rl or "connection error" in rl
                           or "finish_reason=error" in rl or "timeout" in rl
                           or "502" in r or "503" in r or "504" in r)
                budget = (self.max_retries + RATE_LIMIT_EXTRA_TRIES if limited else self.max_retries)
                if attempt >= budget - 1:
                    break
                time.sleep(min(2 ** attempt * (8 if limited else 1), 120 if limited else 30))
        raise RuntimeError(f"chat failed after {self.max_retries} tries: {last_err}")

    def chat_multimodal(self, prompt: str, media: Sequence[str] = (), system: str = "",
                        temperature: float = 0.0, max_tokens: int = 1024, tag: str = "") -> str:
        """One user turn carrying any mix of image / audio / video / PDF files."""
        content: List[Dict[str, Any]] = []
        for p in media:
            if not p:
                continue
            try:
                content.append(media_part(p))
            except TooLargeToInline:
                subs = video_frames(p, n=VIDEO_SAMPLE_FRAMES)
                if self.accepts_audio():
                    subs += audio_windows(p, n=VIDEO_AUDIO_WINDOWS, win=30.0)
                for sp in subs:
                    content.append(media_part(sp))
                AUDIT.note_subst(p, len(subs))
        content.append({"type": "text", "text": prompt})
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        plugins = ([{"id": "file-parser", "pdf": {"engine": "native"}}]
                   if any(str(p).lower().endswith(".pdf") for p in media) else None)
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens,
                         tag=tag, plugins=plugins)


# ── embedding ─────────────────────────────────────────────────────────────────
class EmbedClient:
    """google/gemini-embedding-2; text and media vectors are cached on disk as float32."""

    BATCH = 64

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, dim: int = cfg.EMBED_DIM, max_retries: int = 5) -> None:
        self.model = model or cfg.EMBED_MODEL
        self.dim = int(dim)
        self.max_retries = max_retries
        self.cost = 0.0
        self.n_calls = 0
        self._client = OpenAI(api_key=api_key or openrouter_api_key(),
                              base_url=base_url or cfg.OPENROUTER_BASE_URL)

    _TEXT_CACHE = cfg.CACHE_ROOT / "_embcache" / "text"
    _MEDIA_CACHE = cfg.CACHE_ROOT / "_embcache"

    def _text_cache_path(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.model}|{self.dim}|{text}".encode()).hexdigest()
        return self._TEXT_CACHE / key[:2] / f"{key}.f32"

    def _cache_path(self, path: str) -> Path:
        key = hashlib.sha1(f"{self.model}|{self.dim}|{path}".encode()).hexdigest()
        return self._MEDIA_CACHE / f"{key}.f32"

    @staticmethod
    def _store(cp: Path, vec: List[float]) -> None:
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(array.array("f", vec).tobytes())
            os.replace(tmp, cp)
        except Exception:                                        # noqa: BLE001
            pass

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        texts = [t if (t and t.strip()) else " " for t in texts]
        cached: dict = {}
        todo: List[str] = []
        for t in texts:
            if t in cached:
                continue
            cp = self._text_cache_path(t)
            try:
                if cp.exists():
                    cached[t] = list(array.array("f", cp.read_bytes()))
                    continue
            except Exception:                                    # noqa: BLE001
                pass
            todo.append(t)
        if todo:
            fresh = self._embed_uncached(list(dict.fromkeys(todo)))
            for t, v in zip(dict.fromkeys(todo), fresh):
                # float32 on the first call too, so a cached re-run sees identical vectors
                v = list(array.array("f", v))
                cached[t] = v
                self._store(self._text_cache_path(t), v)
        return [cached[t] for t in texts]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]

    def _embed_uncached(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.BATCH):
            chunk = texts[i: i + self.BATCH]
            last_err: Optional[Exception] = None
            for attempt in range(self.max_retries):
                t0 = time.time()
                try:
                    resp = self._client.embeddings.create(
                        model=self.model, input=chunk, dimensions=self.dim, encoding_format="float")
                    usage = resp.usage.model_dump() if resp.usage else {}
                    AUDIT.record(ts=time.time(), tag="embed", model=self.model, kind="embedding",
                                 n_inputs=len(chunk), latency_s=round(time.time() - t0, 3),
                                 usage=usage, attempt=attempt)
                    out.extend(d.embedding for d in resp.data)
                    self.cost += float((usage or {}).get("cost") or 0.0)
                    self.n_calls += 1
                    last_err = None
                    break
                except Exception as e:                              # noqa: BLE001
                    last_err = e
                    time.sleep(min(2 ** attempt, 30))
            if last_err is not None:
                raise RuntimeError(f"embedding failed: {last_err}")
        return out

    # Media are embedded natively with the chat-message input shape
    # input=[{"role": "user", "content": [parts...]}]; a video is embedded as sampled frames
    # and audio windows whose vectors are averaged.
    def embed_parts(self, parts: list) -> List[float]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self._client.embeddings.create(
                    model=self.model, dimensions=self.dim, encoding_format="float",
                    input=[{"role": "user", "content": parts}])
                usage = resp.usage.model_dump() if resp.usage else {}
                AUDIT.record(ts=time.time(), tag="embed:mm", model=self.model, kind="embedding",
                             n_inputs=len(parts), latency_s=round(time.time() - t0, 3),
                             usage=usage, attempt=attempt)
                self.cost += float((usage or {}).get("cost") or 0.0)
                self.n_calls += 1
                return resp.data[0].embedding
            except Exception as e:                                  # noqa: BLE001
                last_err = e
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"multimodal embedding failed: {last_err}")

    @staticmethod
    def part_for(path: str) -> Optional[dict]:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext[1:]}"
            return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{_b64(path)}"}}
        if ext in (".mp3", ".wav", ".m4a"):
            fmt = ext[1:]
            mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4"}[fmt]
            return {"type": "input_audio",
                    "input_audio": {"data": f"data:{mime};base64,{_b64(path)}", "format": fmt}}
        return None

    @staticmethod
    def _mean_unit(vecs: List[List[float]]) -> List[float]:
        mean = [sum(v[i] for v in vecs) / len(vecs) for i in range(len(vecs[0]))]
        nrm = math.sqrt(sum(x * x for x in mean)) or 1.0
        return [x / nrm for x in mean]

    def embed_media(self, path: str) -> List[float]:
        cp = self._cache_path(path)
        try:
            if cp.exists():
                return list(array.array("f", cp.read_bytes()))
        except Exception:                                        # noqa: BLE001
            pass
        vec = list(array.array("f", self._embed_media_uncached(path)))
        self._store(cp, vec)
        return vec

    def _embed_media_uncached(self, path: str) -> List[float]:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".mp4", ".webm", ".mkv", ".mov"):
            vecs: List[List[float]] = []
            parts = [q for q in (self.part_for(f) for f in video_frames(path, n=VIDEO_SAMPLE_FRAMES)) if q]
            if parts:
                vecs.append(self.embed_parts(parts))
            if media_duration(path) > 0:
                for w in audio_windows(path, n=VIDEO_AUDIO_WINDOWS, win=30.0):
                    part = self.part_for(w)
                    if part:
                        vecs.append(self.embed_parts([part]))
            if not vecs:
                raise RuntimeError(f"no frames or audio extracted from {path}")
            return vecs[0] if len(vecs) == 1 else self._mean_unit(vecs)
        if ext in (".mp3", ".wav", ".m4a") and media_duration(path) > MAX_AUDIO_S:
            vecs = []
            for w in audio_windows(path):
                part = self.part_for(w)
                if part:
                    vecs.append(self.embed_parts([part]))
            if not vecs:
                raise RuntimeError(f"no audio windows extracted from {path}")
            return self._mean_unit(vecs)
        part = self.part_for(path)
        if part is None:
            raise RuntimeError(f"unsupported media type: {path}")
        return self.embed_parts([part])


# ── hashing ───────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=None)
def _sha_file_cached(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_file(path: str) -> str:
    """SHA256 of a file, memoised on (path, size, mtime)."""
    try:
        st = os.stat(path)
        return _sha_file_cached(path, st.st_size, st.st_mtime_ns)
    except OSError:
        return _sha_file_cached(path, -1, -1)


def _sha_messages(messages: Any) -> str:
    try:
        blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    except Exception:                                               # noqa: BLE001
        blob = repr(messages)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
