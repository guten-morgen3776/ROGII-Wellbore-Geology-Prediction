#!/bin/zsh
# exp298 STEP2 — U2Net421 本番(固定 epochs=20 / 5fold / seed 42・43)
# ★epochs=20 は STEP1 の fold0 診断(logs/diag_f0.log)で平坦域を確認して凍結した固定値。
#   best-over-epochs は採らない([[best-over-epochs-is-selection-bias-on-noisy-curves]])。
set -e
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
for S in 42 43; do
  $VENV EXP/exp298/train_u2net.py --seed $S --epochs 20 2>&1 | tee EXP/exp298/logs/train_s$S.log
done
