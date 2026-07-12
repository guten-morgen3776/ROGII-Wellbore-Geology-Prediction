#!/bin/zsh
# exp214 追加: full WARP(全15ch + typewell ruler)で cumsum の有無を clean A/B(同一 train_ablation harness)。
#   all_cumsum = 標準WARP(cumsum有, typewell ON) → exp207 の 11.31 を再現する検証も兼ねる
#   all_direct = cumsum無(delta直接回帰, typewell ON)
# 差 = full 特徴での cumsum 積分の寄与(geom_direct は幾何のみだったので、GR併用時を測る)。
# 両方 5-fold 100ep, patience=100(早期終了無効), 他ハイパラ既定=exp207 と一致(typewell/epochs/batch/lmax/decay)。
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
echo "[cumsum_ab] start $(date)"

$PY train_ablation.py --channels all --tag all_cumsum          --all-folds --epochs 100 > log_all_cumsum.log 2>&1
echo "[cumsum_ab] all_cumsum done $(date)"

$PY train_ablation.py --channels all --tag all_direct --direct  --all-folds --epochs 100 > log_all_direct.log 2>&1
echo "[cumsum_ab] ALL DONE $(date)"
