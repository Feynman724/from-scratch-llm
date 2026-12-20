# From-Scratch Modern LLM Lab (`from-scratch-llm`)

Complete training code, data-preparation pipeline, surgical ablation suite, per-step training logs (`26` pre-training runs, ~9.8B total tokens processed), full evaluation results, generalization-lab trajectories, and publication figures accompanying the blog post:

> **Illustrated Research Report (Bilingual ZH/EN):**  
> https://blog.oppenheimer123.xyz/blog/from-scratch-llm/

All experiments were run from scratch on **4× RTX 4090 (48 GB)** with PyTorch 2.7 + CUDA 12.8. Everything needed to **analyze the logged curves immediately in another session** (no GPU required) OR **reproduce the full pipeline from public HuggingFace datasets** is included here.

---

## Repository Layout

```text
.
├── src/
│   ├── prepare_data.py          # FineWeb-Edu download, MD5 cross-split dedup (0 leakage), parallel tiktoken, benchmarks
│   ├── prepare_mix_corpora.py   # CodeParrot-Clean Python, TinyStories, and FineWeb-Edu Score>=4 corpora
│   ├── model.py                 # Modern Llama/nanochat + 2019 GPT-2 + 10 surgical flags + Llama-3 doc-mask
│   ├── optimizers.py            # BF16 5-step Newton-Schulz Muon (Moonlight scaling) + Fused AdamW hybrid
│   ├── train.py                 # Single-GPU & 2-GPU DDP trainer, torch.compile, memmap streams, mixing & epoch caps
│   ├── eval_suite.py            # 1M-tok val BPB, HellaSwag, ARC-Easy, cross-domain, SVD, attention & peeking probes
│   ├── fixup_eval.py            # Full 10,042 HellaSwag reconciliation, 4x Length-OOD NTK scaling, Attention Sink probe
│   ├── generalization_lab.py    # Grokking (a+b) mod 97 (WD=1.0 vs 0.0) & 1–4d -> 5–6d multi-digit addition OOD
│   ├── plot_style.py            # Editorial matplotlib theme matched to blog.oppenheimer123.xyz
│   ├── make_figures.py          # Regenerates all 12 figures directly from runs/, reports/, and data/
│   └── bench_gpu.py             # Single-GPU throughput / MFU / VRAM micro-benchmark across presets
├── scripts/
│   ├── launch_4gpu.sh           # Wave 1: 4-rung Scaling Ladder, IsoFLOP, 2019–2026 Era Showdown, QK-Norm Break-It
│   ├── launch_wave2_dissect_mix.sh  # Wave 2: 10-way Transformer Dissection + 5-way Data Mixture + Generalization Lab
│   └── watch_progress.sh        # Live GPU and completed-run summary monitor
├── runs/<run_name>/             # All 26 pre-training runs: config.json, per-step metrics.jsonl, summary.json
├── reports/
│   ├── eval_results.json        # Full evaluation dump (benchmarks, SVD spectra, attention maps, length-OOD, generations)
│   ├── generalization_lab.json  # Grokking trajectories + multi-digit addition ID vs OOD accuracies
│   └── from_scratch_llm_blog_report.md  # Full Chinese Markdown report with relative figure links
├── data/
│   ├── data_audit.json          # Exact FineWeb-Edu doc/token counts, MD5 dedup stats (325 overlaps removed), bytes/tok
│   └── mix_corpora_audit.json   # CodeParrot-Clean, TinyStories, and Score>=4 token/doc audits
└── figures/
    ├── fig1_corpus_and_hardware.png ... fig12_length_ood_extrapolation.png
    └── figures_summary.json
```

> **Note on excluded large files:** Raw tokenized `.bin` files (~7.2 GB) and `.pt` checkpoints are excluded from Git. The exact datasets (`HuggingFaceFW/fineweb-edu`, `codeparrot/codeparrot-clean`, `roneneldan/TinyStories`, `Rowan/hellaswag`, `allenai/ai2_arc`) are 100% public and deterministically rebuilt by `src/prepare_data.py` and `src/prepare_mix_corpora.py`.

---

## Quick Analysis (No GPU Needed)

Every run's step-by-step trajectory and every downstream/mechanistic probe is already committed as clean JSON / JSONL so you can inspect or remix analyses in seconds:

```python
import json
from pathlib import Path

# 1. Inspect all 26 pre-training run summaries
for p in sorted(Path("runs").glob("*/summary.json")):
    s = json.loads(p.read_text())
    print(f"{s['run_name']:30s} | N={s['param_counts']['total']/1e6:5.1f}M | "
          f"tok={s['actual_total_tokens']/1e6:6.1f}M | val={s['best_val_loss']} | bpb={s['best_val_bpb']}")

# 2. Load per-step training trajectory (train_loss, val_loss, grad_norm, MFU, FLOPs, VRAM)
steps = [json.loads(line) for line in Path("runs/scale_127m_flagship/metrics.jsonl").read_text().splitlines()]

# 3. Load full evaluations (10k HellaSwag, ARC-Easy, Muon SVD, attention heatmaps, 4x Length-OOD, peeking probe)
ev = json.loads(Path("reports/eval_results.json").read_text())
gen = json.loads(Path("reports/generalization_lab.json").read_text())
```

To regenerate all 12 figures from the committed logs and JSONs:

```bash
pip install -r requirements.txt
python3 src/make_figures.py --root . --out-dir figures
```

---

## Reproducing Data Preparation & Training End-to-End

### 1. Environment
```bash
pip install -r requirements.txt
```

### 2. Download, Deduplicate, and Tokenize Datasets
```bash
# Primary zero-leakage FineWeb-Edu corpus (2.24B train / 16.0M val tokens) + HellaSwag & ARC-Easy
python3 src/prepare_data.py --data-dir ./data --num-shards 3 --workers 32

# Multi-domain mixture corpora (CodeParrot-Clean Python, TinyStories, FineWeb-Edu Score >= 4)
python3 src/prepare_mix_corpora.py \
  --raw-fineweb-dir ./data/raw_parquet \
  --out-dir ./data/mix_corpora \
  --workers 32
```

### 3. Train Individual Runs or Full Waves
```bash
# Example: 127M Flagship on 2x RTX 4090 DDP (1.50B tokens, ~140 min)
NCCL_CUMEM_ENABLE=0 NCCL_RAS_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 \
torchrun --standalone --nproc_per_node=2 src/train.py \
  --run-name scale_127m_flagship --out-dir ./runs --data-dir ./data/fineweb_edu_gpt2 \
  --preset small --optimizer muon --lr 1.2e-3 --muon-lr 0.02 \
  --total-tokens 1500000000 --micro-batch-size 8 --grad-accum-steps 8 \
  --save-milestones "0.10,0.25,0.50,0.75" --seed 42

# Or run full 4-GPU orchestration waves:
bash scripts/launch_4gpu.sh
bash scripts/launch_wave2_dissect_mix.sh

# Generalization Lab (Grokking mod-97 + 1–4d -> 5–6d multi-digit addition OOD)
python3 src/generalization_lab.py --out-json reports/generalization_lab.json --device cuda:0
```

---

## Summary Ledger of All 26 Pre-Training Runs

| Group | Run Name | Params | Tokens | Val Loss (1M) | Val BPB | HellaSwag | ARC-Easy | Time (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scaling** | `scale_18m_nano` | 17.7M | 354M | 3.8639 | 1.2070 | 25.07% *(10k)* | 36.62% | 20.3 |
| **Scaling** | `scale_35m_micro` | 35.3M | 705M | 3.5494 | 1.1087 | 26.55% *(10k)* | 40.11% | 54.6 |
| **Scaling** | `scale_61m_mini` | 61.2M | 1,224M | 3.3283 | 1.0397 | 27.18% *(10k)* | 43.35% | 132.3 |
| **Flagship** | `scale_127m_flagship` | 126.7M | 1,500M | **3.1348** | **0.9792** | **29.27%** *(10k)* | **44.70%** | 140.0 |
| **IsoFLOP** | `iso_18m_overtrain` | 17.7M | 1,403M | 3.7504 | 1.1715 | 26.08% *(10k)* | 37.04% | 71.0 |
| **IsoFLOP / Era** | `iso_61m_undertrain` *(2026 Frontier)* | 61.2M | 406M | 3.4951 | 1.0918 | 26.70% *(10k)* | 40.03% | 60.0 |
| **IsoFLOP** | `iso_127m_undertrain` | 126.7M | 196M | 3.5604* | 1.1122* | — | — | 35.1 |
| **Era Showdown** | `ablate_61m_gpt2_2019` | 61.0M | 406M | 3.6784 | 1.1490 | 25.93% *(10k)* | 38.72% | 35.3 |
| **Era Showdown** | `ablate_61m_modern_adamw` | 61.2M | 406M | 3.5645 | 1.1134 | 26.02% *(10k)* | 39.10% | 37.5 |
| **Break-It** | `break_61m_highlr_no_qknorm` | 61.2M | 120M | 5.5985 | 1.7488 | 25.20% *(2.5k)* | 27.31% | 11.3 |
| **Break-It** | `break_61m_highlr_with_qknorm` | 61.2M | 120M | 4.1695 | 1.3024 | 27.84% *(2.5k)* | 32.41% | 10.9 |
| **Dissect** | `dissect_09_doc_mask` | 35.3M | 200M | **3.7283** | **1.1646** | 25.60% *(10k)* | **37.29%** | 14.3 |
| **Dissect** | `dissect_00_baseline` | 35.3M | 200M | 3.7472 | 1.1705 | 25.41% *(10k)* | 36.49% | 15.8 |
| **Dissect** | `dissect_08_relu_mlp` | 35.3M | 200M | 3.7689 | 1.1773 | 30.96% *(2.5k)* | 35.40% | 12.1 |
| **Dissect** | `dissect_07_single_head` | 35.3M | 200M | 3.7823 | 1.1815 | 30.84% *(2.5k)* | 35.82% | 14.3 |
| **Dissect** | `dissect_04_no_rope` | 35.3M | 200M | 3.8485 | 1.2021 | 30.16% *(2.5k)* | 34.93% | 13.0 |
| **Dissect** | `dissect_03_post_norm` | 35.3M | 200M | 3.8876 | 1.2144 | 30.44% *(2.5k)* | 34.26% | 14.5 |
| **Dissect** | `dissect_05_no_mlp` | 24.6M | 200M | 3.9634 | 1.2381 | 30.40% *(2.5k)* | 33.71% | 9.4 |
| **Dissect** | `dissect_06_no_attn` | 29.9M | 200M | 5.7235 | 1.7878 | 25.92% *(2.5k)* | 28.58% | 8.9 |
| **Dissect** | `dissect_01_no_residual` | 35.3M | 200M | 7.6957 | 2.4039 | 24.72% *(2.5k)* | 27.19% | 14.5 |
| **Dissect** | `dissect_02_no_norm` | 35.2M | 200M | NaN Crash | — | — | — | 2.7 |
| **Data Mix** | `mix_04_edu_hq4_only` | 35.3M | 200M | 3.7869 | 1.1829 | 25.78% *(10k)* | **37.84%** | 12.8 |
| **Data Mix** | `mix_01_edu70_code30` | 35.3M | 200M | 3.8459 | 1.2013 | 25.48% *(10k)* | 35.02% | 12.5 |
| **Data Mix** | `mix_03_edu50_stories50` | 35.3M | 200M | 3.9933 | 1.2474 | 25.79% *(10k)* | 34.34% | 12.6 |
| **Data Mix** | `mix_02_code100` | 35.3M | 200M | 6.2899 | 1.9648 | 28.64% *(2.5k)* | 25.72% | 12.6 |
| **Data Mix** | `mix_05_repeat_10epoch` | 35.3M | 200M | 4.5056 | 1.4074 | 25.29% *(10k)* | 31.57% | 12.8 |

*(Note: `(10k)` is the full 10,042-item HellaSwag validation set; `(2.5k)` is the unshuffled first 2,500 ActivityNet-skewed rows and should not be compared directly across splits.)*

---

## Citation

```bibtex
@misc{sun2026fromscratchllm,
  title        = {Training Modern LLMs from Scratch: Scaling Laws, Surgical Ablations, Data Mixtures, and Generalization Boundaries on 4x RTX 4090},
  author       = {Sun, Feynman},
  year         = {2026},
  howpublished = {Blog post and open-source lab},
  url          = {https://blog.oppenheimer123.xyz/blog/from-scratch-llm/}
}
```
