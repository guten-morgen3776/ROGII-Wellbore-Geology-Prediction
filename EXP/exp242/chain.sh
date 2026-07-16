#!/bin/bash
# ビルド完了(full.log に [saved])を待って CV → correlate を連鎖実行
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
VENV=EXP/exp008/.venv/bin/python
LOG=EXP/exp242/logs/full.log
# 1) build 完了待ち(最大 ~60分)
for _ in $(seq 1 1800); do
  if grep -qE "\[saved\]" "$LOG" 2>/dev/null; then break; fi
  if grep -qE "Traceback|Error:" "$LOG" 2>/dev/null; then echo "BUILD FAILED"; exit 1; fi
  sleep 2
done
echo "=== build done, running CV ===" 
$VENV -u EXP/exp242/run_cv.py > EXP/exp242/logs/cv.log 2>&1
echo "=== CV done, running correlate ==="
$VENV -u EXP/exp242/correlate.py > EXP/exp242/logs/correlate.log 2>&1
echo "=== ALL DONE ==="
