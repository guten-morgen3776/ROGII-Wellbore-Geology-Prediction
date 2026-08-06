#!/bin/bash
# exp293 — 再現ゲート: v5na(411)+UPF10 = 421 が exp289 upf10_s42 と一致するか
# ★v6ctl は 414列(exp283 の死列修理3本を含む)なのでゲートには使えない
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
V=EXP/exp008/.venv/bin/python
while pgrep -f "train_modelb_m2upf" > /dev/null; do sleep 60; done
echo "[gate] 本チェーン完了 -> v5na+UPF 再現ゲート開始 $(date +%H:%M:%S)"
$V EXP/exp293/train_modelb_m2upf.py --variant v5na --seed 42 --tag v5naupf_s42 \
   > EXP/exp293/logs/modelb_v5naupf_s42.log 2>&1
echo "[gate] done $(date +%H:%M:%S)"
