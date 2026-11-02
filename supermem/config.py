"""Paths, provider and the dataset registry."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = Path(os.getenv("SUPERMEM_DATA", PROJECT_ROOT / "dataset"))
RESULTS_ROOT = Path(os.getenv("SUPERMEM_RESULTS", PROJECT_ROOT / "results"))
# derived media (clips, frames, audio windows), shared captions and embedding caches
CACHE_ROOT = Path(os.getenv("SUPERMEM_CACHE", PROJECT_ROOT / "cache"))

# every generation and embedding call goes through OpenRouter's OpenAI-compatible endpoint
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemini-2.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "google/gemini-embedding-2")
EMBED_DIM = int(os.getenv("EMBED_DIM", "3072"))


def _suite(d: str, metric: str) -> dict:
    return {"dir": d, "test": "test.jsonl", "metric": metric}


# name -> directory under DATASET_ROOT and the metric it reports, in print order
DATASETS = {
    "LoCoMo":           _suite("B1_text/LoCoMo", "f1"),
    "LongMemEval":      _suite("B1_text/LongMemEval", "accuracy"),
    "MemoryAgentBench": _suite("B1_text/MemoryAgentBench", "accuracy"),
    "Mem-Gallery":      _suite("B2_memgallery/Mem-Gallery", "f1"),
    "MemEye":           _suite("B2_memgallery/MemEye", "accuracy"),
    "LongDocURL":       _suite("B3_longdoc/LongDocURL", "f1"),
    "M3-Bench-robot":   _suite("B4_omni/M3-Bench-robot", "accuracy"),
    "OmniVideoBench":   _suite("B4_omni/OmniVideoBench", "accuracy"),
    "LVOmniBench":      _suite("B4_omni/LVOmniBench", "accuracy"),
}
