# SuperMem

Official resources of **"SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents"**. Haoran Luo, Yifan Zhu, Mohan Zhu, Kaiwen Xue, Fangyu Hao, Yu Feng, Luu Anh Tuan. **ICLR 2027** \[[paper](https://arxiv.org/abs/2612.51000)\].

## Overview

![](./assets/overview.png)

## Quick Start

### 1. Environment Setup

```bash
conda create -n supermem python=3.12 -y
conda activate supermem

pip install -r requirements.txt
conda install -c conda-forge ffmpeg -y   # video clips, frames and audio windows
```

All model calls go through [OpenRouter](https://openrouter.ai/): the backbone `google/gemini-2.5-flash-lite` (also used for the shared media rendering) and the encoder (`google/gemini-embedding-2`). Create an OpenRouter API key, then either export it or write it to the repository root:

```bash
export OPENROUTER_API_KEY="your_openrouter_key_here"
# or
echo "your_openrouter_key_here" > api_key_openrouter.txt   # git-ignored
```

### 2. Data Preparation

We use nine benchmarks, 128 test questions each:

| Block | Datasets |
|:---|:---|
| Text | LoCoMo, LongMemEval, MemoryAgentBench |
| MM | Mem-Gallery, MemEye, LongDocURL |
| Omni | M3-Bench-robot, OmniVideoBench, LVOmniBench |

Download the data from [Hugging Face](https://huggingface.co/datasets/LHRLAB/SuperMem) into `dataset/` (or point `SUPERMEM_DATA` to another root):

```bash
hf download LHRLAB/SuperMem --repo-type dataset --local-dir dataset
```

```text
dataset/
├── B1_text/{LoCoMo,LongMemEval,MemoryAgentBench}/
├── B2_memgallery/{Mem-Gallery,MemEye}/
├── B3_longdoc/LongDocURL/
└── B4_omni/{M3-Bench-robot,OmniVideoBench,LVOmniBench}/
```

Each benchmark directory holds `test.jsonl` (one question per line: `id`, `question`, `gold_answers`, `metadata.stream`), `streams/<episode>.json` (the stream written to memory before any question; only streams referenced by `test.jsonl` are written) and, for the six multimodal benchmarks, `resources/` (the media they reference by relative path; the text benchmarks have none).

### 3. Implementation

```bash
bash scripts/run_supermem.sh
```

This runs SuperMem with the configuration in [`configs/supermem.json`](configs/supermem.json) on the nine benchmarks with the `google/gemini-2.5-flash-lite` backbone, writes the per-question records to `results/gemini-2.5-flash-lite/<Dataset>/`, and prints its scores. To run another backbone from the paper, pass it as the first argument, e.g. `bash scripts/run_supermem.sh openai/gpt-oss-20b` or `bash scripts/run_supermem.sh qwen/qwen3.7-flash`; for Qwen3.7-Flash on LVOmniBench the script switches to [`configs/supermem_qwen_lvomnibench.json`](configs/supermem_qwen_lvomnibench.json) automatically.

## BibTeX

If you find this work is helpful for your research, please cite:

```bibtex
@misc{luo2026supermem,
      title={SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents}, 
      author={Haoran Luo and Yifan Zhu and Mohan Zhu and Kaiwen Xue and Fangyu Hao and Yu Feng and Luu Anh Tuan},
      year={2026},
      eprint={2612.51000},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.51000}, 
}
```

For further questions, please contact: haoran.luo@ntu.edu.sg.

## Acknowledgment

This repo benefits from [HyperGraphRAG](https://github.com/LHRLAB/HyperGraphRAG), [M3-Agent](https://github.com/ByteDance-Seed/m3-agent), [Mem0](https://github.com/mem0ai/mem0), and [A-Mem](https://github.com/agiresearch/A-mem). Thanks for their wonderful works.
