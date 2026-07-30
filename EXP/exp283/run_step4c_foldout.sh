#!/bin/zsh
# exp283 STEP4c — ★看板 variant(v6arm)の leak-free 検算。
#   これまで fold-out A/B は v6mat(材料露出・利得 −0.069)でしか取っていなかった。
#   M2 を予測値として使う v6arm こそ LOO 依存が効くはずなので、A層の m2_base_d を
#   fold-out 版(fold f の井をドナー場/ANCC面/κ の全部から除外、M2 単体 9.3354→9.8692)に
#   差し替えて 3 seed 回す。線形ルートでは +0.0382(利得の27%)が消えていた。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp283
stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }
for SEED in 42 43 44; do
  stamp "v6arm FOLD-OUT seed=$SEED (431)"
  $PY train_modelb.py --features v6arm --expect-cols 431 --n-jobs 6 --seed $SEED \
      --m2-oof artifacts/m2_oof_foldout.npy --tag v6arm_foldout_s$SEED
done
stamp "STEP4c DONE"
