#!/usr/bin/env bash
WORK_ROOT="${WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON_BIN:-python3}"

echo "=== GPU STATUS ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free,power.draw --format=csv
echo ""
echo "=== WORKER LOG TAILS ==="
for f in "$WORK_ROOT"/logs/worker_*.log "$WORK_ROOT"/logs/wave2_*.log; do
  [ -f "$f" ] || continue
  echo "--- $(basename "$f") ---"
  tail -n 6 "$f"
done
echo ""
echo "=== COMPLETED SUMMARIES ==="
for f in "$WORK_ROOT"/runs/*/summary.json; do
  [ -f "$f" ] || continue
  "$PY" -c "
import json
d = json.load(open('$f'))
print(f\"{d['run_name']:30s} | N={d['param_counts']['total']/1e6:5.1f}M | tok={d['actual_total_tokens']/1e6:6.1f}M | val={d['best_val_loss']} (bpb={d['best_val_bpb']}) | {d['total_elapsed_s']/60:.1f}m | vram={d['peak_vram_gb']}G\")
"
done
