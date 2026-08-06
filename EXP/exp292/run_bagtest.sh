#!/bin/bash
# exp292 — バギング A/B(ユーザ指摘を受けた再検証)
#  ① 高速設定・bagging 無し  … 高速化が CV を壊していないかの対照
#  ② 同設定 + k=4 井グループ bagging … 本命
# 差は bagging だけ(QT は両方 outer fold ごとに1回 fit)
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
V=EXP/exp008/.venv/bin/python
L=EXP/exp292/logs
FAST="--batch 8192 --width 256 --epochs 5"
echo "[chain] START $(date +%H:%M:%S)"
$V EXP/exp292/train_arms421.py --model tabm --seed 42 $FAST --bag 0 --tag tabm421_fast_s42 \
   > $L/bag1_fast_nobag.log 2>&1
echo "[chain] ① fast/bag0 done $(date +%H:%M:%S)"
$V EXP/exp292/train_arms421.py --model tabm --seed 42 $FAST --bag 4 --tag tabm421_fast_bag4_s42 \
   > $L/bag2_fast_bag4.log 2>&1
echo "[chain] ② fast/bag4 done $(date +%H:%M:%S)"
