#!/bin/bash
# exp286 — 3変種を逐次学習(並列にするとRAM 17GBで落ちる)。各 ~25分。
set -u
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
LOG=EXP/exp286/logs
mkdir -p "$LOG"
for V in rebuilt strict naive; do
  echo "=== $V start $(date +%H:%M:%S) ==="
  $VENV EXP/exp286/train_nosdf.py --variant "$V" --n-jobs 6 > "$LOG/$V.log" 2>&1
  echo "=== $V rc=$? $(date +%H:%M:%S) ==="
  tail -3 "$LOG/$V.log"
done
