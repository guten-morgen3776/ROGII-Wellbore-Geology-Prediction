#!/bin/zsh
# exp276 STEP2 — geo-fold 揃え ModelB を 2×2(anchor exp249/exp265 × ⑦d SDF なし/あり)で学習。
# fold は --foldmap-geo(既定 exp276/foldmap_geo.json)= 全アームと同一 geo_kmeans fold。
# 逐次実行(RAM ~6GB, 411列 memmap 6.2GB)。各 fold の整合ゲート max|Δ|==0 / OOF NaN ゲートを通す。
# ★comparable なのは geo 空間内(geo_v5−geo_v5base 等)。exp269 の 6.79/6.60 とは並べない(fold違い)。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp276
export ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1

stamp() { echo "\n########## $(date '+%H:%M:%S')  $1 ##########"; }

stamp "STEP2a  geo_v5base (368, anchor=exp265, no sdf)"
$PY train_modelb.py --features v5base --expect-cols 368 --n-jobs 6 --tag geo_v5base

stamp "STEP2b  geo_v5 (411, anchor=exp265, +sdf ⑦d)"
$PY train_modelb.py --features v5 --expect-cols 411 --n-jobs 6 --tag geo_v5

stamp "STEP2c  geo_v5na (411, anchor=exp249, +sdf ⑦d)"
$PY train_modelb.py --features v5na --expect-cols 411 --n-jobs 6 --tag geo_v5na

stamp "STEP2d  geo_v4 (368, anchor=exp249, no sdf)"
$PY train_modelb.py --features v4 --expect-cols 368 --n-jobs 6 --tag geo_v4

stamp "STEP2 DONE  — OOF 一覧"
ls -la artifacts/modelb/
