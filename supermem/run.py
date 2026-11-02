"""
Run SuperMem on one or more suites with one backbone.

    python -m supermem.run --model google/gemini-2.5-flash-lite --datasets LoCoMo,MemEye

Per suite: one store is built from every stream referenced by the suite's test.jsonl, frozen,
and then queried by every test item. Output: <out>/<Dataset>.jsonl (one record per item) and <out>/summary.json.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from supermem import config as cfg
from supermem import memory as M
from supermem.agents import Frozen, ingest_episode, run_item
from supermem.data import chunk_stream
from supermem.llm_client import AUDIT
from supermem.scoring import primary_metric


def run_dataset(ds: str, args) -> tuple:
    meta = cfg.DATASETS[ds]
    base = cfg.DATASET_ROOT / meta["dir"]
    items = [json.loads(l) for l in open(base / meta["test"])]
    by_ep: dict[str, list[dict]] = {}
    for it in items:
        by_ep.setdefault((it.get("metadata") or {}).get("stream") or "_", []).append(it)
    t0 = time.time()

    # write phase: one store over every stream of the suite, built before any query
    memory = M.SuperMemMemory(cfg_path=args.config, dataset=ds)
    streams = sorted(e for e in by_ep if e != "_")

    def write(ep: str) -> int:
        return ingest_episode(memory, chunk_stream(json.loads((base / ep).read_text()), base), ds, ep)

    with ThreadPoolExecutor(max_workers=max(1, args.ep_workers)) as wp:
        n_written = sum(wp.map(write, streams))
    mem_ingest = memory.spend
    print(f"  [store {ds}] {len(streams)} streams -> {n_written} units, ${mem_ingest:.3f}", flush=True)
    frozen = Frozen(memory)

    # query phase: the frozen store answers every item
    def run_episode(pair) -> list[dict]:
        _ep, ep_items = pair
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_item, ds, base, it, frozen, args.model) for it in ep_items]
            return [f.result() for f in as_completed(futs)]

    recs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.ep_workers)) as pool:
        for out in pool.map(run_episode, sorted(by_ep.items())):
            recs += out
    recs.sort(key=lambda r: r["id"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{ds}.jsonl", "w") as fh:
        for r in recs:
            r["split"] = "test"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    m = primary_metric(ds)
    st = Counter(r["status"] for r in recs)
    mem_test = max(0.0, memory.spend - mem_ingest)
    summ = {"metric": m, "score": round(100 * sum(r.get(m, 0.0) for r in recs) / max(1, len(recs)), 1),
            "n": len(recs), "status": dict(st),
            "error_pct": round(100 * st.get("error", 0) / max(1, len(recs)), 1),
            "memory_cost_usd": {"train": round(mem_ingest, 5), "test": round(mem_test, 5)},
            "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in recs) + mem_test, 5),
            "wall_s": round(time.time() - t0, 1),
            "config_overrides": memory.overrides,
            "media_embed_errors": len(memory._cache_err),
            "ctx_chars_median": (sorted(r.get("recall_chars", 0) for r in recs)[len(recs) // 2] if recs else 0),
            "ingest": {"units_written": n_written},
            "store": memory.store_stats()}
    if memory._cache_err:
        (out_dir / f"{ds}.embed_errors.json").write_text(json.dumps(memory._cache_err, indent=1))
    print(f"  [{ds}] {m}={summ['score']:.1f}  err={summ['error_pct']}%  {summ['wall_s']}s", flush=True)
    return summ, memory


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg.LLM_MODEL)
    ap.add_argument("--datasets", default=",".join(cfg.DATASETS))
    ap.add_argument("--config", default=str(cfg.PROJECT_ROOT / "configs" / "supermem.json"))
    ap.add_argument("--workers", type=int, default=32, help="concurrent items per stream")
    ap.add_argument("--ep-workers", type=int, default=32, help="concurrent streams")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.out = args.out or str(cfg.RESULTS_ROOT / args.model.split("/")[-1])
    wanted = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in wanted if d not in cfg.DATASETS]
    if unknown:
        print(f"unknown dataset(s) {unknown}; known: {list(cfg.DATASETS)}")
        return 1
    M.RUN_MODEL["model"] = args.model
    raw = json.loads(Path(args.config).read_text())

    summary, t_run, memory = {}, time.time(), None
    for ds in wanted:
        over = M.split_config(raw, ds)[1]
        print(f"=== SuperMem | {args.model} | config {args.config} | {ds} overrides "
              f"{json.dumps(over) if over else 'none'}", flush=True)
        summary[ds], memory = run_dataset(ds, args)

    out_dir = Path(args.out)
    prev = out_dir / "summary.json"
    if prev.exists():
        summary = {**json.loads(prev.read_text()).get("summary", {}), **summary}
    prev.write_text(json.dumps(
        {"method": "SuperMem", "model": args.model, "memory_name": memory.name,
         "config": {"path": memory.cfg_path, "sha256": memory.cfg_sha, "knobs": memory.knobs()},
         "summary": summary, "cost_usd": round(sum(v.get("cost_usd", 0.0) for v in summary.values()), 4),
         "wall_s": round(time.time() - t_run, 1), "audit": AUDIT.summary()},
        ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
