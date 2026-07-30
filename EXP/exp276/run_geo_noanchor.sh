#!/bin/zsh
# exp276 追試 — 「アンカーを特徴として使わない」2変種。
#  A(noanchor-full) : アンカー由来を全除去(sg17+memb29+アンカー参照cross) = base249+生アーム系のみ 290列
#  B(noanchor-value): アンカー実値(sg_base_d/memb_base_d)+アンカー差分crossのみ除去、path提案は残す 397列
# 比較対象 = geo_v5na(411列, 6.7735)。fold/レシピ/アーム源は全て同一の clean A/B。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp276
export ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1
stamp() { echo "\n########## $(date '+%H:%M:%S')  $1 ##########"; }

stamp "A  geo_v5na_noanchorA (290列, アンカー由来を全除去)"
$PY train_modelb.py --features v5na --drop-cols @drop_noanchor_full.txt \
    --expect-cols 290 --n-jobs 6 --tag geo_v5na_noanchorA

stamp "B  geo_v5na_noanchorB (397列, アンカー実値+差分のみ除去)"
$PY train_modelb.py --features v5na --drop-cols @drop_noanchor_value.txt \
    --expect-cols 397 --n-jobs 6 --tag geo_v5na_noanchorB

stamp "DONE"
