#!/bin/zsh
# exp285 — STEP1 完了を待って STEP2(Core) → STEP3(EXT-A) を通しで回す。
set -e
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp285
while pgrep -f build_sidecars.py > /dev/null; do sleep 20; done
echo "STEP1 完了を確認。STEP2 を開始する。"
./run_step2_train.sh 2>&1 | tee logs_step2.log
./run_step3_exta.sh  2>&1 | tee logs_step3.log
echo "ALL DONE $(date)"
