#!/bin/zsh
# exp269 v5 full 773-well pipeline: sidecars (exp265 sgmember + sdf sg) → ModelB v5base/v5/v5na.
# 逐次実行(RAM 17GB・並列は swapout の前科あり)。各ステージの anchor RMSE ゲートを print。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp269
export ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1   # ★honest 固定(setdefault に負けないよう明示 export)

stamp() { echo "\n########## $(date '+%H:%M:%S')  $1 ##########"; }

stamp "STAGE 1a  exp265 sidecar (sgmember, 773)"
$PY build_sidecars.py --anchor exp265 --mode sgmember --workers 4

stamp "STAGE 1b  sdf sidecar (sg, 773)"
$PY build_sidecars.py --anchor sdf --mode sg --workers 4

stamp "STAGE 2a  train v5base (368, anchor=exp265)"
$PY train_modelb.py --features v5base --expect-cols 368 --n-jobs 6 --tag v5base_full773

stamp "STAGE 2b  train v5 (411, anchor=exp265, +sdf)"
$PY train_modelb.py --features v5 --expect-cols 411 --n-jobs 6 --tag v5_full773

stamp "STAGE 2c  train v5na (411, anchor=exp249, +sdf)"
$PY train_modelb.py --features v5na --expect-cols 411 --n-jobs 6 --tag v5na_full773

stamp "ALL DONE"
