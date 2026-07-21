#!/bin/bash
# exp262 Phase2: warp anchor sg pass, 773 wells. Serialized behind other build_sidecars runs.
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262
SC=artifacts/sidecars
LOCK=$SC/.sidecar.lock
LOG=$SC/warp_full773.log

# 1) atomic lock (mkdir is atomic on APFS)
while ! mkdir "$LOCK" 2>/dev/null; do
  echo "$(date +%H:%M:%S) waiting for lock..." >> "$LOG"
  sleep 30
done
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# 2) even with the lock, defer to any legacy run that predates the lock
while pgrep -f "build_sidecars.py --anchor" | grep -qv "^$$\$"; do
  if pgrep -fl "build_sidecars.py --anchor" | grep -v " --anchor warp " | grep -q build_sidecars; then
    echo "$(date +%H:%M:%S) another anchor still running, waiting..." >> "$LOG"
    sleep 30
  else
    break
  fi
done

echo "=== $(date +%H:%M:%S) starting warp sg 773 ===" >> "$LOG"
/usr/bin/time -l /Users/aokitenju/.pyenv/versions/3.13.0/bin/python3 build_sidecars.py \
  --anchor warp --mode sg --wells 0 --workers 4 >> "$LOG" 2>&1
echo "=== $(date +%H:%M:%S) exit=$? ===" >> "$LOG"
