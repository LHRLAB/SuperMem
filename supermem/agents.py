"""
The multi-agent harness around the memory.

    Planner    sees the question and the recalled notes, writes a short plan
    Solver     sees the question, the query's own media, the recalled notes and files,
               and the plan; ends with "ANSWER: ..."
    Assistant  invoked only when the solver's reply is unusable (empty, a refusal, no
               answer line, an unparseable choice)

Every item yields one JSON record with the per-agent transcript, the recalled notes and
their metadata, the SHA256 of each query evidence file, the answer, score, cost and latency.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from supermem.data import adapt_media, build_prompt
from supermem.llm_client import LLMClient
from supermem.scoring import _choice_like, extract, needs_rescue, rescue_answer, score


class Frozen:
    """Read-only view of a memory, used for the query phase."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def retrieve(self, item: dict, k: int = 5) -> list[str]:
        return self.inner.retrieve(item, k)

    def write(self, item: dict, trajectory: dict) -> None:
        return None


def ingest_episode(memory, chunks: list, ds: str, stream_id: str = "") -> int:
    """Write one stream into the memory unit by unit, before any query."""
    n = 0
    for text, media in chunks:
        if not (text or "").strip():
            continue
        paths = [p for _k, p in media]
        memory.write({"question": text, "_media": paths, "_stream": stream_id,
                      "dataset": ds, "_ingest": True},
                     {"trace": text, "pred": "", "correct": True})
        n += 1
    return n


PLANNER = ("You coordinate a small team solving one question. Given the question and any "
           "recalled notes, write at most three short steps the solver should follow. "
           "No preamble.")
SOLVER = ("You answer the question using the attached evidence and the plan. Think if you "
          "need to, but keep the reasoning to about ten sentences at most, then end your "
          "reply with a final line of exactly this form:\nANSWER: <your answer>")
ASSISTANT = ("The solver failed to produce a usable answer. Using the attached evidence, "
             "give the answer yourself. Do not restate the question. End with a final "
             "line of exactly this form:\nANSWER: <your answer>")

STUCK = re.compile(r"please provide|i (?:can(?:no|')t|am unable to|am not able to) "
                   r"(?:see|view|access|open|hear|watch|process)|unable to (?:access|view|"
                   r"see|hear|open)|no (?:evidence|image|video|audio|file|attachment) "
                   r"(?:was |is |has been )?(?:provided|attached|available)|as an ai", re.I)

MAX_TOKENS = 1600          # completion budget of every answering agent


def _is_stuck(solved: str, item: dict) -> str:
    """A reason when the solver's reply is unusable, else ''."""
    if not (solved or "").strip():
        return "empty"
    if STUCK.search(solved):
        return "refusal"
    if needs_rescue(solved, item):
        return "no-answer-line"
    ans = extract(solved, item).strip().upper()
    if _choice_like(item) and not re.fullmatch(r"[A-J]", ans):
        return "unparseable-choice"
    if item.get("task_type") == "yesno" and ans not in ("YES", "NO"):
        return "unparseable-choice"
    return ""


def run_item(ds: str, base: Path, item: dict, memory, model: str,
             max_tokens: int = MAX_TOKENS) -> dict:
    t0 = time.time()
    c = None
    _md = item.get("metadata") or {}
    rec: dict = {"id": item["id"], "dataset": ds, "arm": memory.name, "topology": "autogen",
                 "task_type": item.get("task_type"), "gold": item["gold_answers"],
                 "metadata": {k: _md.get(k) for k in
                              ("answerable", "abstention", "answer_type", "support_mode") if k in _md},
                 "max_tokens": max_tokens, "agents": []}
    try:
        prompt, media, manifest = build_prompt(ds, item, base)
        rec["evidence_sha"] = manifest
        rec["n_media"] = len(media)
        missing = [k for k, v in manifest.items() if v == "MISSING"]
        if missing:
            rec.update(status="evidence_missing", missing=missing[:3], em=0.0, f1=0.0, acc=0.0)
            return rec

        # recall: notes for the prompt, and the recalled edges' files for the solver
        item_m = {**item, "_media": media}
        recalled = memory.retrieve(item_m)
        rec["retrieved"] = recalled
        meta_fn = getattr(memory, "recall_meta_for", None)
        if callable(meta_fn):
            try:
                rec["retrieved_meta"] = meta_fn(item.get("id"))
            except Exception:                                    # noqa: BLE001
                rec["retrieved_meta"] = None
        rec_media = [p for p in (getattr(memory, "_last_recall_media", None) or []) if p not in media]
        if rec_media:
            media = list(media) + rec_media
            rec["n_media"] = len(media)
            rec["n_recall_media"] = len(rec_media)
        rec["recall_chars"] = sum(len(str(x)) for x in recalled)
        notes = ("Recalled notes:\n" + "\n".join(f"- {r}" for r in recalled)
                 if recalled else "Recalled notes: (none)")

        # each modality the backbone reads natively goes in as is, the rest as the shared rendering
        media, adapted = adapt_media(media, model)
        rec["n_media"] = len(media)
        rec["n_adapted"] = len(adapted)
        rec["input_mode"] = "native" if not adapted else "adapted"
        if adapted:
            prompt = ("Rendered evidence (media this model cannot read, described once by "
                      "a shared pass):\n" + "\n".join(adapted) + "\n\n" + prompt)

        c = LLMClient(model=model, max_retries=4)
        plan = c.chat([{"role": "system", "content": PLANNER},
                       {"role": "user", "content": f"{notes}\n\nQuestion: {item['question']}"}],
                      max_tokens=200, tag=f"{memory.name}:{ds}:plan")
        rec["agents"].append({"role": "planner", "out": plan})
        final = c.chat_multimodal(f"{notes}\n\nPlan:\n{plan}\n\n{prompt}", media,
                                  max_tokens=max_tokens, system=SOLVER, tag=f"{memory.name}:{ds}:solve")
        rec["agents"].append({"role": "solver", "out": final})

        stuck = _is_stuck(final, item)
        rec["stuck_reason"] = stuck
        rec["escalated"] = bool(stuck)
        if stuck:
            rescued = c.chat_multimodal(
                f"{notes}\n\nQuestion: {item['question']}\n\nThe solver's unusable reply was:\n"
                f"{(final or '')[:400]}", media, max_tokens=max_tokens, system=ASSISTANT,
                tag=f"{memory.name}:{ds}:assist")
            rec["agents"].append({"role": "assistant", "out": rescued, "trigger": stuck})
            if re.search(r"ANSWER\s*:", rescued or "", re.I):
                final = rescued
        rec["rescued"] = False
        if needs_rescue(final, item):
            r2 = rescue_answer(c, final, item, f"{memory.name}:{ds}")
            if extract(r2, item).strip():
                rec["rescued"] = True
                final = final + "\n" + r2
        rec.update(score(final, item))
        rec["cost_usd"] = round(c.cost, 6)
        rec["n_calls"] = c.n_calls
        rec["status"] = "ok"
    except Exception as e:                                           # noqa: BLE001
        rec.update(status="error", error=f"{type(e).__name__}: {e}"[:300],
                   em=0.0, f1=0.0, acc=0.0,
                   cost_usd=round(c.cost, 6) if c is not None else 0.0,
                   n_calls=c.n_calls if c is not None else 0)
    rec["latency_s"] = round(time.time() - t0, 2)
    return rec
