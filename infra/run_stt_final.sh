#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

python_bin=.venv/bin/python
training=downloads/quest-collao-preparado
checkpoint=downloads/quest-mms-corrected-10ep
output=${1:-downloads/stt-collao-final}
archive="${output%/}.tar.gz"

if [[ ! -x "$python_bin" ]]; then
  echo "Missing the workstation Python environment: $python_bin" >&2
  exit 1
fi
if [[ -e "$output" || -e "$archive" ]]; then
  echo "Choose a new results directory: bash infra/run_stt_final.sh downloads/stt-collao-final-run2" >&2
  exit 1
fi

"$python_bin" - "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path

import torch

checkpoint = Path(sys.argv[1])
report = json.loads((checkpoint / "metrics.json").read_text(encoding="utf-8"))
if report.get("best_trained_epoch") != 7 or report.get("label_policy") != "quest":
    raise SystemExit("Expected the selected epoch-7 adapter from the corrected QuEsT run.")
if not (checkpoint / "adapter.quz.safetensors").is_file():
    raise SystemExit("Missing adapter.quz.safetensors in the selected checkpoint directory.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the workstation environment.")
print(f"Selected QuEsT epoch {report['best_trained_epoch']} on {torch.cuda.get_device_name(0)}", flush=True)
PY

"$python_bin" -u evaluation/eval_mms_transfer.py \
  --adapter "$checkpoint/adapter.quz.safetensors" \
  --training-dataset "$training" \
  --split test \
  --noise-snr-db 15 5 \
  --noise-seed 42 \
  --output-dir "$output"

tar -czf "$archive" -C "$output" -- metrics.json comparison.csv baseline.csv adapted.csv noise-15db noise-5db
echo "Transfer this results archive: $archive"
