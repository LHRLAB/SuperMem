#!/bin/bash
# Runs SuperMem on the nine benchmarks with the gemini-2.5-flash-lite backbone.
#   bash scripts/run_supermem.sh                       # google/gemini-2.5-flash-lite
#   bash scripts/run_supermem.sh <model>               # another backbone
# Results: results/<backbone>/<Dataset>/{<Dataset>.jsonl,summary.json}; a finished benchmark is
# skipped on re-launch.
cd "$(dirname "$0")/.."
set -u
DS=LoCoMo,LongMemEval,MemoryAgentBench,Mem-Gallery,MemEye,LongDocURL,M3-Bench-robot,OmniVideoBench,LVOmniBench
MODELS=${1:-google/gemini-2.5-flash-lite}
[ -s api_key_openrouter.txt ] || [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "put your OpenRouter key in api_key_openrouter.txt"; exit 2; }
RES=${SUPERMEM_RESULTS:-results}

run_row() {
  local MODEL=$1 W=32 R=$RES/${1#*/}
  [[ "$MODEL" == qwen/* ]] && W=8          # OpenRouter rate limit
  mkdir -p "$R"
  for ds in ${DS//,/ }; do
    OUT=$R/$ds
    if [ -s "$OUT/summary.json" ]; then echo "  $ds: done"; continue; fi
    CFG=configs/supermem.json; unset SUPERMEM_REASONING_EXTRA
    # Qwen3.7-Flash on LVOmniBench runs as a reasoning backbone, with its own config
    if [[ "$MODEL" == qwen/* && "$ds" == LVOmniBench ]]; then
      CFG=configs/supermem_qwen_lvomnibench.json; export SUPERMEM_REASONING_EXTRA='qwen3\.7'
    fi
    python3 -m supermem.run --model "$MODEL" --datasets "$ds" --config "$CFG" --workers "$W" --out "$OUT" \
        2>&1 | tee -a "$R/run.log"
  done
}

for m in ${MODELS//,/ }; do run_row "$m"; done
