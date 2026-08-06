#!/bin/bash
# exp293 STEP2 — ModelB を UPF10 + M2 で再学習(直列。RAM 17GB では並列不可)
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
V=EXP/exp008/.venv/bin/python
L=EXP/exp293/logs
echo "[chain] START $(date +%H:%M:%S)"
# ① 再現ゲート: M2 無し(v6ctl の 411土台)+ UPF10 = 421 → exp289 upf10_s42 と一致すべき
$V EXP/exp293/train_modelb_m2upf.py --variant v6ctl --seed 42 --tag ctl_upf_s42 \
   > $L/modelb_ctl_upf_s42.log 2>&1
echo "[chain] ① v6ctl+UPF done $(date +%H:%M:%S)"
# ② ★本命: M2 予測値 + cross19 + UPF10 = 441
$V EXP/exp293/train_modelb_m2upf.py --variant v6arm --seed 42 --tag arm_upf_s42 \
   > $L/modelb_arm_upf_s42.log 2>&1
echo "[chain] ② v6arm+UPF done $(date +%H:%M:%S)"
# ③ 参考: B層材料15列版
$V EXP/exp293/train_modelb_m2upf.py --variant v6mat --seed 42 --tag mat_upf_s42 \
   > $L/modelb_mat_upf_s42.log 2>&1
echo "[chain] ③ v6mat+UPF done $(date +%H:%M:%S)"
echo "[chain] ALL DONE $(date +%H:%M:%S)"
