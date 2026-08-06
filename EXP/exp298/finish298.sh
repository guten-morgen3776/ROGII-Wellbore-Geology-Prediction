#!/bin/zsh
# exp298 STEP3/4 — seed43 の完了を待って seed平均を作り、ブレンド・作図まで通す
set -e
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
while [ ! -f EXP/exp298/artifacts/oof_u2net421_s43.npy ]; do sleep 60; done
sleep 10
$VENV EXP/exp298/mean_seeds.py 2>&1 | tee EXP/exp298/logs/mean_seeds.log
$VENV EXP/exp298/blend298.py   2>&1 | tee EXP/exp298/logs/blend298.log
$VENV EXP/exp298/plot298.py    2>&1 | tee EXP/exp298/logs/plot298.log
echo "=== exp298 DONE ==="
