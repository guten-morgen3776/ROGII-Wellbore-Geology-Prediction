#!/bin/bash
# exp292 STEP1(Ridge 421/397)→ STEP2(TabM 421 x seed42/43/44) 直列実行
# RAM 17GB では並列不可(2026-08-01 に空き 2.4GB まで低下した実績)
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
V=EXP/exp008/.venv/bin/python
L=EXP/exp292/logs
echo "[chain] START $(date +%H:%M:%S)"
$V EXP/exp292/train_arms421.py --model ridge --cols 421 > $L/step1_ridge421.log 2>&1
echo "[chain] ridge421 done $(date +%H:%M:%S)"
$V EXP/exp292/train_arms421.py --model ridge --cols 397 > $L/step1_ridge397.log 2>&1
echo "[chain] ridge397 done $(date +%H:%M:%S)"
for s in 42 43 44; do
  $V EXP/exp292/train_arms421.py --model tabm --seed $s > $L/step2_tabm421_s$s.log 2>&1
  echo "[chain] tabm s$s done $(date +%H:%M:%S)"
done
echo "[chain] ALL DONE $(date +%H:%M:%S)"
