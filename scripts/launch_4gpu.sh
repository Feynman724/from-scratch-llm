#!/usr/bin/env bash
set -euo pipefail

# Stage hot data & run directory onto fast local NVMe/RAMdisk (${WORK_ROOT})
# to eliminate spinning-disk RAID I/O stalls during training.
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
HDD_ROOT="$REPO_ROOT"
NVME_ROOT="${WORK_ROOT:-/tmp/from_scratch_llm_work}"
PY="${PYTHON_BIN:-python3}"

mkdir -p "$NVME_ROOT"/{data/fineweb_edu_gpt2,data/benchmarks,runs,logs,inductor_cache,triton_cache}

echo "=== Ensuring tokenized FineWeb-Edu & benchmarks are staged on NVMe SSD ($NVME_ROOT) ==="
if [ ! -f "$NVME_ROOT/data/fineweb_edu_gpt2/train.bin" ]; then
  cp -u "$HDD_ROOT/data/fineweb_edu_gpt2/train.bin" "$NVME_ROOT/data/fineweb_edu_gpt2/"
  cp -u "$HDD_ROOT/data/fineweb_edu_gpt2/val.bin" "$NVME_ROOT/data/fineweb_edu_gpt2/"
  cp -u "$HDD_ROOT/data/fineweb_edu_gpt2/data_audit.json" "$NVME_ROOT/data/fineweb_edu_gpt2/"
fi
cp -ru "$HDD_ROOT/data/benchmarks/." "$NVME_ROOT/data/benchmarks/"
cp -ru "$HDD_ROOT/src" "$NVME_ROOT/"
cp -u "$NVME_ROOT/data/fineweb_edu_gpt2/data_audit.json" "$HDD_ROOT/data/" 2>/dev/null || true

export TORCHINDUCTOR_CACHE_DIR="$NVME_ROOT/inductor_cache"
export TRITON_CACHE_DIR="$NVME_ROOT/triton_cache"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

DATA_DIR="$NVME_ROOT/data/fineweb_edu_gpt2"
RUNS_DIR="$NVME_ROOT/runs"
SRC_DIR="$NVME_ROOT/src"
LOG_DIR="$NVME_ROOT/logs"

# Warm torch import into OS RAM page cache once before spawning 3 parallel GPU workers
echo "=== Warming PyTorch shared libraries into RAM page cache ==="
$PY -c "import torch; print('PyTorch ready:', torch.__version__, 'GPUs:', torch.cuda.device_count())"

echo "=== Launching ALL 4 RTX 4090 GPUs simultaneously ==="
echo "  - GPU 2 + GPU 3 (DDP): Flagship 127M Modern-Muon (1.50B tokens, 1.14 EFLOPs)"
echo "  - GPU 0: Scaling Ladder 18M/35M + IsoFLOP 18M(79N) / 61M(6.6N) / 127M(1.55N)"
echo "  - GPU 1: Scaling Ladder 61M(20N) + 2019 GPT-2 vs 2023 Modern + QK-Norm Break-It"

# --- WORKER 1: GPU 2 + GPU 3 (2-GPU DDP Flagship 127M @ 1.50B tokens) ---
(
  export CUDA_VISIBLE_DEVICES=2,3
  export NCCL_CUMEM_ENABLE=0
  export NCCL_RAS_ENABLE=0
  export NCCL_IB_DISABLE=1
  export NCCL_P2P_DISABLE=1
  $PY -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29517 \
    "$SRC_DIR/train.py" \
    --run-name scale_127m_flagship \
    --out-dir "$RUNS_DIR" \
    --data-dir "$DATA_DIR" \
    --preset small \
    --optimizer muon \
    --lr 1.2e-3 \
    --muon-lr 0.02 \
    --total-tokens 1500000000 \
    --micro-batch-size 8 \
    --grad-accum-steps 8 \
    --eval-interval 400 \
    --log-interval 50 \
    --save-milestones "0.10,0.25,0.50,0.75" \
    --seed 42
) > "$LOG_DIR/worker_gpu23_flagship.log" 2>&1 &
PID_G23=$!

# --- WORKER 2: GPU 0 (Scaling Ladder 18M & 35M + IsoFLOP C=1.49e17 suite) ---
(
  export CUDA_VISIBLE_DEVICES=0

  echo ">>> [GPU 0] 1/5 scale_18m_nano (354M tok = 20N)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name scale_18m_nano --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset nano --optimizer muon --lr 2.5e-3 --muon-lr 0.025 \
    --total-tokens 354000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 250 --log-interval 50 --seed 42

  echo ">>> [GPU 0] 2/5 scale_35m_micro (705M tok = 20N, also IsoFLOP center)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name scale_35m_micro --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset micro --optimizer muon --lr 2.0e-3 --muon-lr 0.022 \
    --total-tokens 705000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 300 --log-interval 50 --seed 42

  echo ">>> [GPU 0] 3/5 iso_18m_overtrain (1403M tok = 79N, C=1.49e17)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name iso_18m_overtrain --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset nano --optimizer muon --lr 2.5e-3 --muon-lr 0.025 \
    --total-tokens 1403000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 500 --log-interval 100 --seed 42

  echo ">>> [GPU 0] 4/5 iso_61m_undertrain (406M tok = 6.6N, C=1.49e17, also 2026 Frontier ablation)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name iso_61m_undertrain --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini --optimizer muon --lr 1.5e-3 --muon-lr 0.02 \
    --total-tokens 406000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 250 --log-interval 50 --seed 42

  echo ">>> [GPU 0] 5/5 iso_127m_undertrain (196M tok = 1.55N, C=1.49e17)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name iso_127m_undertrain --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset small --optimizer muon --lr 1.2e-3 --muon-lr 0.02 \
    --total-tokens 196000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 200 --log-interval 50 --seed 42

  echo ">>> [GPU 0] ALL 5 RUNS COMPLETE!"
) > "$LOG_DIR/worker_gpu0_ladder_iso.log" 2>&1 &
PID_G0=$!

# --- WORKER 3: GPU 1 (Scaling Ladder 61M + Era Showdown + QK-Norm Break-It; low VRAM <=4.5G) ---
(
  export CUDA_VISIBLE_DEVICES=1

  echo ">>> [GPU 1] 1/5 scale_61m_mini (1224M tok = 20N)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name scale_61m_mini --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini --optimizer muon --lr 1.5e-3 --muon-lr 0.02 \
    --total-tokens 1224000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 400 --log-interval 50 --seed 42

  echo ">>> [GPU 1] 2/5 ablate_61m_gpt2_2019 (406M tok, Classic 2019 GPT-2 + AdamW)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name ablate_61m_gpt2_2019 --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini_gpt2 --optimizer adamw --lr 1.2e-3 \
    --total-tokens 406000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 250 --log-interval 50 --seed 42

  echo ">>> [GPU 1] 3/5 ablate_61m_modern_adamw (406M tok, 2023 Modern Llama + AdamW)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name ablate_61m_modern_adamw --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini --optimizer adamw --lr 1.2e-3 \
    --total-tokens 406000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 250 --log-interval 50 --seed 42

  echo ">>> [GPU 1] 4/5 break_61m_highlr_no_qknorm (120M tok, High-LR 6e-3 WITHOUT QK-Norm)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name break_61m_highlr_no_qknorm --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini --no-qk-norm --optimizer adamw --lr 6.0e-3 --warmup-ratio 0.02 \
    --total-tokens 120000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 100 --log-interval 20 --log-attn-diag --seed 42

  echo ">>> [GPU 1] 5/5 break_61m_highlr_with_qknorm (120M tok, High-LR 6e-3 WITH QK-Norm)"
  $PY -u "$SRC_DIR/train.py" \
    --run-name break_61m_highlr_with_qknorm --out-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
    --preset mini --optimizer adamw --lr 6.0e-3 --warmup-ratio 0.02 \
    --total-tokens 120000000 --micro-batch-size 4 --grad-accum-steps 16 \
    --eval-interval 100 --log-interval 20 --log-attn-diag --seed 42

  echo ">>> [GPU 1] ALL 5 RUNS COMPLETE!"
) > "$LOG_DIR/worker_gpu1_ablate_break.log" 2>&1 &
PID_G1=$!

echo "Spawned workers: GPU2+3=$PID_G23 | GPU0=$PID_G0 | GPU1=$PID_G1"
echo "Waiting for all 4 GPUs to finish..."

FAIL=0
wait $PID_G23 || FAIL=1
echo "Worker GPU2+3 finished (status=$FAIL)"
wait $PID_G0 || FAIL=1
echo "Worker GPU0 finished (status=$FAIL)"
wait $PID_G1 || FAIL=1
echo "Worker GPU1 finished (status=$FAIL)"

echo "=== Syncing logs, configs, summaries back to HDD ($HDD_ROOT/runs) ==="
mkdir -p "$HDD_ROOT/runs"
rsync -a --exclude="ckpt_step*.pt" "$RUNS_DIR/" "$HDD_ROOT/runs/"

exit $FAIL
