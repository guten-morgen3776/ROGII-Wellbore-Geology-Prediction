#!/bin/bash
# exp288 — 4変種を逐次学習(並列にすると RAM 17GB で落ちる)。各 ~30分。
# ★none を先頭に置く: 基準 geo_v5na(6.7735)を bit 一致で再現できることを先に確認する。
set -u
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
LOG=EXP/exp288/logs
mkdir -p "$LOG"
for V in none msign msr full; do
  echo "=== $V start $(date +%H:%M:%S) ==="
  $VENV EXP/exp288/train_cons.py --variant "$V" --n-jobs 6 > "$LOG/$V.log" 2>&1
  RC=$?
  echo "=== $V rc=$RC $(date +%H:%M:%S) ==="
  grep -E "pooled|gate1" "$LOG/$V.log" | tail -3
  if [ "$V" = "none" ] && [ "$RC" != "0" ]; then
    echo "!!! 再現ゲート失敗 — 以降の比較は無意味なので中止"; exit 1
  fi
done
