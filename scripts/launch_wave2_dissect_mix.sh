#!/usr/bin/env bash
set -euo pipefail

# Wave 2: 14 Controlled Experiments across ALL 4 RTX 4090 GPUs simultaneously!
#   - Part A: Surgical Transformer Dissection Lab (9 runs @ 35M, 200M tok each)
#   - Part B: Data Mixture, Quality & Repetition Lab (5 runs @ 35M, 200M tok each)
# All ~13 min per run -> 14 runs / 4 GPUs ≈ 48 minutes wall-clock!

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
HDD_ROOT="$REPO_ROOT"
SHM_ROOT="${SHM_ROOT:-/dev/shm/from_scratch_llm_ram}"
PY="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-$SHM_ROOT/fineweb_edu_gpt2}"
MIX_DIR="${MIX_DIR:-$SHM_ROOT/mix_corpora}"
RUNS_DIR="${RUNS_DIR:-$HDD_ROOT/runs}"
SRC_DIR="$HDD_ROOT/src"
LOG_DIR="${LOG_DIR:-$HDD_ROOT/logs}"
mkdir -p "$RUNS_DIR" "$LOG_DIR" "$SHM_ROOT/inductor_cache" "$SHM_ROOT/triton_cache"

export TORCHINDUCTOR_CACHE_DIR="$SHM_ROOT/inductor_cache"
export TRITON_CACHE_DIR="$SHM_ROOT/triton_cache"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

COMMON="--out-dir $RUNS_DIR --data-dir $DATA_DIR --preset micro --optimizer muon --lr 2.0e-3 --muon-lr 0.022 --total-tokens 200000000 --micro-batch-size 4 --grad-accum-steps 16 --eval-interval 250 --log-interval 50 --seed 42"

echo "=== Launching Wave 2 (14 Surgical Dissection + Data Mixture runs across 4 GPUs) ==="

# GPU 0: Baseline + Residual/Norm/PostNorm dissections (4 runs, ~52 min)
(
  export CUDA_VISIBLE_DEVICES=0
  $PY -u "$SRC_DIR/train.py" --run-name dissect_00_baseline $COMMON
  $PY -u "$SRC_DIR/train.py" --run-name dissect_01_no_residual $COMMON --no-residual
  $PY -u "$SRC_DIR/train.py" --run-name dissect_02_no_norm $COMMON --no-norm
  $PY -u "$SRC_DIR/train.py" --run-name dissect_03_post_norm $COMMON --norm-placement post
) > "$LOG_DIR/wave2_gpu0.log" 2>&1 &
P0=$!

# GPU 1: RoPE(NoPE) + No-MLP + No-Attn + Single-Head (4 runs, ~48 min)
(
  export CUDA_VISIBLE_DEVICES=1
  $PY -u "$SRC_DIR/train.py" --run-name dissect_04_no_rope $COMMON --no-rope
  $PY -u "$SRC_DIR/train.py" --run-name dissect_05_no_mlp $COMMON --no-mlp
  $PY -u "$SRC_DIR/train.py" --run-name dissect_06_no_attn $COMMON --no-attn
  $PY -u "$SRC_DIR/train.py" --run-name dissect_07_single_head $COMMON --single-head
) > "$LOG_DIR/wave2_gpu1.log" 2>&1 &
P1=$!

# GPU 2: ReLU-MLP + Llama-3 Doc-Mask + Data Mixture (70/30 Code, 100% Code) (4 runs, ~52 min)
(
  export CUDA_VISIBLE_DEVICES=2
  $PY -u "$SRC_DIR/train.py" --run-name dissect_08_relu_mlp $COMMON --mlp-act relu
  $PY -u "$SRC_DIR/train.py" --run-name dissect_09_doc_mask $COMMON --doc-mask
  $PY -u "$SRC_DIR/train.py" --run-name mix_01_edu70_code30 $COMMON --mix-train-bin "$MIX_DIR/train_code.bin" --mix-ratio 0.30
  $PY -u "$SRC_DIR/train.py" --run-name mix_02_code100 $COMMON --train-bin "$MIX_DIR/train_code.bin"
) > "$LOG_DIR/wave2_gpu2.log" 2>&1 &
P2=$!

# GPU 3: Data Mixture (50/50 Stories, HQ Score>=4, 10-Epoch Repetition) (3 runs, ~40 min)
(
  export CUDA_VISIBLE_DEVICES=3
  $PY -u "$SRC_DIR/train.py" --run-name mix_03_edu50_stories50 $COMMON --mix-train-bin "$MIX_DIR/train_stories.bin" --mix-ratio 0.50
  $PY -u "$SRC_DIR/train.py" --run-name mix_04_edu_hq4_only $COMMON --train-bin "$MIX_DIR/train_hq4.bin"
  $PY -u "$SRC_DIR/train.py" --run-name mix_05_repeat_10epoch $COMMON --max-unique-tokens 20000000
  $PY -u "$SRC_DIR/generalization_lab.py" --out-json "$HDD_ROOT/reports/generalization_lab.json" --device cuda:0
) > "$LOG_DIR/wave2_gpu3.log" 2>&1 &
P3=$!

echo "Wave 2 PIDs: GPU0=$P0 GPU1=$P1 GPU2=$P2 GPU3=$P3"
wait $P0 $P1 $P2 $P3
echo "=== WAVE 2 ALL 14 RUNS COMPLETE! ==="
