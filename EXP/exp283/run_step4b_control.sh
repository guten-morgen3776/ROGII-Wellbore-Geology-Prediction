#!/bin/zsh
# exp283 STEP4b — ★帰属の切り分け(本実験の要)。
#
# 監査で判明: v5na の src_stack_{quad,tri,warp_sg}_* 9列は **全て gain=0/split=0 の死列**。
#   原因 = stack に含まれる sc_ens_d が drift スケールでない(mean −132 / min −1155 / 単体RMSE 193.6)。
#   S13(quad, sc込み) 単体 RMSE 17.21 > persistence 15.91。
# 一方 add_cross_m2 の src_stack_penta_* は pf/beam/sc を外した S11 で、v6arm では gain 44.36% の首位。
#   S10(m2なし) 7.2753 / S11(m2あり) 7.1318 / corr(S10,S11)=0.99848。
# → v6arm の −0.204 は「M2 の寄与」でなく「死列の修理」の可能性が高い。
#
#   v6ctl(414列) = v5na + src_stack10_{std,range,mean}(M2 を一切含まない 10ソース)
#   Δ(v6ctl − v5na) = 修理の効果 / Δ(v6arm − v6ctl) = 修理の上に乗る M2 の効果
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp283
stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }
for SEED in 42 43 44; do
  stamp "v6ctl seed=$SEED (414) — placebo(M2なし・死列修理のみ)"
  $PY train_modelb.py --features v6ctl --expect-cols 414 --n-jobs 6 --seed $SEED --tag v6ctl_s$SEED
done
stamp "STEP4b DONE"
