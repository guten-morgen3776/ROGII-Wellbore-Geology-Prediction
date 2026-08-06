#!/bin/bash
# exp292 STEP0c — Ridge 完了を待って TabM probe を直列に流す(RAM 17GB では並列不可)
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
V=EXP/exp008/.venv/bin/python
while pgrep -f "sweep_ncols.py --model ridge" > /dev/null; do sleep 30; done
echo "[chain] Ridge 完了 -> TabM probe 開始 $(date +%H:%M:%S)"
ONLY="A_411,A_397,A_375,A_272,B_100_d0,B_100_d1,B_200_d0,B_200_d1,B_300_d0,B_300_d1,B_411_d0,B_411_d1"
$V EXP/exp292/tabm_probe.py --epochs 10 --batch 2048 --only "$ONLY" \
  >> EXP/exp292/logs/step0c_tabm_probe.log 2>&1
echo "[chain] TabM 完了 -> 集計 $(date +%H:%M:%S)"
$V EXP/exp292/sweep_report.py > EXP/exp292/logs/step0c_report.log 2>&1
echo "[chain] ALL DONE $(date +%H:%M:%S)"
