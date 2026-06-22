#!/usr/bin/env bash
# exp111 実験マトリクス（全 full-773 honest CV, flat=15.9099 検算）。
# interpreter = exp008 venv（arm64 torch+MPS）。1 run ≈ 12分（700s）。総 ~10run ≈ 2h（E4 除く）。
# 使い方: cd EXP/exp111 && bash run_matrix.sh 2>&1 | tee matrix.log
set -u
PY=../exp008/.venv/bin/python
DEV=mps
BASE="--mode cv --trend local --net shared --lam 0.3 --k_feat 8 --epochs 12 --device $DEV"

echo "########## E0: baseline (FF off, expect ~13.64) ##########"
$PY nk_train.py $BASE --ff_scope raw

echo "########## E1: σ-sweep (coords, n_freq=8) ##########"
for S in 0.5 1 2 4 8; do
  echo "----- E1 sigma=$S -----"
  $PY nk_train.py $BASE --ff_scope coords --n_freq 8 --sigma $S
done

# ↓ σ* は E1 の最良を見てから手で入れる（既定 2.0 を仮置き）
SBEST=2.0
echo "########## E2: n_freq-sweep (coords, σ=$SBEST) ##########"
for NF in 4 16; do   # 8 は E1 と共有
  echo "----- E2 n_freq=$NF -----"
  $PY nk_train.py $BASE --ff_scope coords --n_freq $NF --sigma $SBEST
done

echo "########## E3: scope ablation (all = wrong 対照) ##########"
$PY nk_train.py $BASE --ff_scope all --n_freq 8 --sigma $SBEST

echo "########## E5: learnable-B ##########"
$PY nk_train.py $BASE --ff_scope coords --n_freq 8 --sigma $SBEST --learnable

# E4（capacity 併用）は E1 が signal を出した時のみ手動で:
#   $PY nk_train.py --mode cv --trend local --net per_form --lam 0.3 --k_feat 16 --epochs 25 \
#       --device $DEV --ff_scope coords --n_freq 8 --sigma $SBEST
echo "########## DONE ##########"
