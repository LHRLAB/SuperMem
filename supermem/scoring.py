"""Answer extraction and scoring (token F1 / exact match / accuracy)."""
from __future__ import annotations

import re
import string
from collections import Counter

from supermem import config as cfg

REFUSAL = re.compile(
    r"\b(please provide|i (?:can(?:no|')t|am unable|do not have)|cannot determine|"
    r"no (?:video|image|audio|information|context) (?:was |is )?(?:provided|available)|"
    r"unable to (?:access|view|see)|as an ai)\b", re.I)

ANSWER_LINE = re.compile(r"(?:^|\n)\s*(?:final\s+)?answer\s*[:\-]\s*(.+)", re.I)
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
FINAL_IS = re.compile(r"(?:final answer|the answer)\s+(?:is|=)\s*[:\-]?\s*\**\s*"
                      r"(.+?)\s*\**\s*(?:\.(?=\s|$)|\n|$)", re.I | re.M)
# abstention items: a gold that is itself an abstention is matched by any abstaining reply
REFUSAL_GOLD = re.compile(r"^(?:not mentioned|no information|unknown|not (?:specified|"
                          r"stated|provided)|cannot be determined)$|"
                          r"\b(?:cannot|can.?t|unable to) (?:determine|answer|tell|say)\b|"
                          r"\bno (?:relevant )?(?:information|evidence|context)\b", re.I)
REFUSAL_PRED = re.compile(
    r"not mentioned|never mention|(?:does|did|do)n.?t mention|does not mention|"
    r"did not mention|no (?:information|mention|record|evidence)|not (?:specified|"
    r"stated|provided|discussed|available|in the (?:conversation|history))|cannot be "
    r"determined|can.?t (?:be )?determine|unknown|nothing in the (?:conversation|"
    r"history)|(?:conversation|history) (?:does not|doesn.?t|never)", re.I)
# "A. x", "A) x", "(A) x" and "(A). x"
QOPT = re.compile(r"^\s*\(?([A-H])(?:\)|\.)\.?\s+(\S.*?)\s*$", re.M)


def primary_metric(ds: str) -> str:
    m = cfg.DATASETS.get(ds, {}).get("metric", "accuracy")
    return {"accuracy": "acc", "em": "em", "f1": "f1"}.get(m, "acc")


def norm(s: str) -> str:
    s = str(s).lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _choice_like(item: dict) -> bool:
    """Multiple choice by type, or by a single-letter gold."""
    if item.get("task_type") == "mcq":
        return True
    golds = item.get("gold_answers") or []
    return bool(golds) and all(len(str(g).strip()) == 1 and str(g).strip().isalpha() for g in golds)


def opts_in_question(item: dict) -> list:
    """Options written inside the question text, as a contiguous A, B, C ... block."""
    q = str(item.get("question") or "")
    found = QOPT.findall(q)
    if len(found) < 2:
        return []
    letters = [f for f, _ in found]
    if letters != [chr(ord("A") + i) for i in range(len(letters))]:
        return []
    return [f"{f}. {t}" for f, t in found]


def option_map(item: dict) -> dict:
    """letter -> option text, for a suite whose gold is the option text."""
    opts = (item.get("metadata") or {}).get("options")
    if not opts:
        return {}
    if isinstance(opts, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in opts.items() if v}
    out = {}
    for o in opts:
        m = re.match(r"^\s*[\(\[]?([A-J])[\)\].:]\s*(.+)$", str(o).strip(), re.S)
        if m:
            out[m.group(1).upper()] = m.group(2).strip()
    return out


def resolve_option(p: str, item: dict) -> str:
    """Map a letter or a letter-prefixed reply onto the option text it selects."""
    omap = option_map(item)
    if not omap:
        return p
    t = p.strip().strip("*` ")
    m = re.match(r"^[\(\[]?([A-J])[\)\].:]?\s*$", t, re.I)
    if m and m.group(1).upper() in omap:
        return omap[m.group(1).upper()]
    m = re.match(r"^[\(\[]?([A-J])[\)\].:]\s+(.+)$", t, re.I | re.S)
    if m and m.group(1).upper() in omap:
        return m.group(2).strip()
    return t


def extract(pred: str, item: dict) -> str:
    """The answer a reply commits to: the last ANSWER line, else a boxed / "the answer is"
    statement, then normalised for the item type."""
    p = (pred or "").strip()
    kind = "mcq" if _choice_like(item) else item.get("task_type")
    m_all = list(ANSWER_LINE.finditer(p))
    if m_all:
        p = m_all[-1].group(1).strip().strip("*` ")
    else:
        mb = list(BOXED.finditer(p))
        if mb:
            p = mb[-1].group(1).strip()
        else:
            mf = list(FINAL_IS.finditer(p))
            if mf:
                p = mf[-1].group(1).strip().strip("*` ")
    mb = list(BOXED.finditer(p))
    if mb:
        p = mb[-1].group(1).strip()

    if option_map(item):
        return resolve_option(p, item)

    if kind == "yesno":
        m = ANSWER_LINE.search(p)
        seg = m.group(1) if m else p
        if re.search(r"\byes\b", seg, re.I):
            return "yes"
        if re.search(r"\bno\b", seg, re.I):
            return "no"
        return seg.strip()[:20]

    if kind == "mcq":
        opts = [o.upper() for o in (item.get("metadata") or {}).get("valid_letters", [])] \
            or list(string.ascii_uppercase[:10])
        pat = "|".join(opts)
        m = re.match(rf"^\s*[\(\[]?({pat})\b[\)\].:]?\s*$", p.strip(), re.I)   # "D"
        if m:
            return m.group(1).upper()
        m = re.match(rf"^\s*[\(\[]?({pat})[\)\].:]\s", p.strip() + " ", re.I)  # "D. text"
        if m:
            return m.group(1).upper()
        # otherwise the last commitment in the text wins
        cands: list[tuple[int, str]] = []
        for rx, seg, off in (
                (rf"(?:answer|option|choice)\s*(?:is|:|=)?\s*[\(\[]?({pat})\b", p, 0),
                (rf"\*\*\s*[\(\[]?({pat})[\)\]]?\s*\*\*", p, 0),
                (rf"[\(\[]({pat})[\)\]]", p[-300:], max(0, len(p) - 300))):
            cands += [(off + m.start(), m.group(1).upper()) for m in re.finditer(rx, seg, re.I)]
        if m_all:
            m = re.search(rf"(?:^|\s)[\(\[]?({pat})[\)\].]?\s*$", p, re.I)
            if m:
                cands.append((len(p), m.group(1).upper()))
        if cands:
            return max(cands)[1]
        return p.strip()[:40]

    p = re.sub(r"^\[\d+\]\s*", "", p).strip().strip("*").strip()
    return p[:-1].strip() if p.endswith(".") and not re.search(r"\d\.$", p) else p


def mnorm(s: str) -> str:
    """LaTeX-tolerant normaliser: '$\\frac{3}{4}$' and '3/4' compare equal."""
    t = str(s).strip().lower()
    t = t.replace("$", "").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    t = re.sub(r"\\(?:text|mathrm|mbox|textbf)\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    t = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\times", "*").replace("\\cdot", "*")
    t = t.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "").replace("\\%", "").replace("%", "")
    t = re.sub(r"\^\{([^{}]*)\}", r"^\1", t)
    t = re.sub(r"^\s*[a-z]\s*=\s*", "", t)
    t = re.sub(r"\s+", "", t)
    return t.rstrip(".")


def _num(s: str):
    """A float when the answer is one number (optionally with a unit), else None."""
    t = mnorm(s)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    m = re.fullmatch(r"([-+]?)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", t)
    if m:
        try:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) == "-" else v
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)(?:[a-z]{1,6}(?:\^?[23])?){0,2}", t)
    return float(m.group(1)) if m else None


EXTRACT_SYS = ("Read the passage and output ONLY the final answer it arrives at -- a "
               "single option letter if it chose one, otherwise the shortest exact "
               "phrase or value. No explanation, no punctuation around it.")


def needs_rescue(raw: str, item: dict) -> bool:
    """True when the reply has no parseable answer."""
    if not (raw or "").strip():
        return True
    if ANSWER_LINE.search(raw):
        if not _choice_like(item):
            return False
        got = extract(raw, item).strip()
        if len(got) == 1 and got.isalpha():
            return False
        return not any(norm(got) == norm(o) for o in
                       (opts_in_question(item) or (item.get("metadata") or {}).get("options") or []))
    p = extract(raw, item)
    if _choice_like(item) or item.get("task_type") == "yesno":
        return len(p.strip()) > 6
    return len(p.strip()) > 60


def rescue_answer(client, raw: str, item: dict, tag: str) -> str:
    """One short text-only call that extracts the final answer from a reply."""
    out = client.chat([{"role": "system", "content": EXTRACT_SYS},
                       {"role": "user", "content": (raw or "")[-2500:]}],
                      max_tokens=48, tag=tag + ":rescue")
    return f"ANSWER: {(out or '').strip().splitlines()[0].strip() if (out or '').strip() else ''}"


def f1(pred: str, gold: str) -> float:
    pt, gt = norm(pred).split(), norm(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if not n:
        return 0.0
    pr, rc = n / len(pt), n / len(gt)
    return 2 * pr * rc / (pr + rc)


def score(pred: str, item: dict) -> dict:
    golds = [str(g) for g in item["gold_answers"]]
    p = extract(pred, item)
    choices = (item.get("metadata") or {}).get("choices")
    if (item.get("task_type") == "mcq" and choices and len(p) == 1 and p.isalpha()
            and not any(len(str(g).strip()) == 1 for g in golds)):
        idx = ord(p.upper()) - ord("A")
        if 0 <= idx < len(choices):
            p = str(choices[idx])
    choice = _choice_like(item) or item.get("task_type") == "yesno"
    if choice and any(len(g.strip()) == 1 for g in golds):
        golds = [g.strip() for g in golds if len(g.strip()) == 1]
    md_ = item.get("metadata") or {}
    is_abstention = (bool(md_.get("abstention")) or md_.get("answerable") is False
                     or md_.get("answer_type") == "refusal"
                     or any(REFUSAL_GOLD.search(norm(g)) for g in golds))
    if is_abstention and (REFUSAL_PRED.search(p) or REFUSAL_PRED.search(pred or "")
                          or REFUSAL.search(pred or "")):
        return {"pred_raw": pred, "pred": p, "em": 1.0, "f1": 1.0, "acc": 1.0, "refusal_match": True}
    em = float(any(norm(p) == norm(g) for g in golds))
    if not em and not choice:
        pn = _num(p)
        gns = [_num(g) for g in golds]
        if pn is not None and any(gn is not None and abs(pn - gn) <= 1e-6 * max(1.0, abs(gn)) for gn in gns):
            em = 1.0
        elif any(mnorm(p) and mnorm(p) == mnorm(g) for g in golds):
            em = 1.0
    best_f1 = max(em, max((f1(p, g) for g in golds), default=0.0))
    if choice:
        acc = em
    else:
        # alias credit requires at least four normalised characters
        acc = float(em or any(len(norm(g)) >= 4 and norm(g) in norm(p) for g in golds))
    return {"pred_raw": pred, "pred": p, "em": em, "f1": best_f1, "acc": acc}
