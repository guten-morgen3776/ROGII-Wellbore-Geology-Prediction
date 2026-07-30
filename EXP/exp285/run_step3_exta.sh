#!/bin/zsh
# exp285 STEP3 (EXT-A) — confidence 4列を足した 415列版と、その対照。
#   U1  u1_conf  415 : T1(sdf_avg) + confidence 4列
#   U0  u0_ctl   415 : 同じ 4列を **井内 circular shift** した対照
#                      → 「4列足したこと自体 / 周辺分布 / frac との相互作用機会」の寄与を測る
#                      → U1 − U0 が「自井のその点の不確実性を知っていること」の正味効果
# ★trainer は fork していない。sidecar が 17→21列になるだけで 411→415列になる。
# ★事前登録: novelty ゲート(gate_novelty.json)は 点レベル PASS / 井レベル 0.042<0.05 で
#   conjunctive には落ちている。よって U1−U0 は **小さい(|Δ|<0.03)と予測**する。
#   それでも測るのは、ユーザ依頼が「幾つかの方法で加えて CV を測る」であり、
#   自作ゲートで依頼された変種を打ち切らないため。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
R=/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
E=$R/EXP/exp285/artifacts
T=$R/EXP/exp276/train_modelb.py
cd $R/EXP/exp285
mkdir -p logs

stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }

run () {  # run <tag> <sidecar_src> <seed>
  local tag=$1 src=$2 seed=$3
  stamp "$tag seed=$seed (415列)"
  $PY $T --features v5na --expect-cols 415 --n-jobs 6 --seed $seed \
     --sdf-oof        $E/anchors/sdf_avg_oof.npy \
     --sdf-sg-sidecar $E/sidecars/${src}_sg_path_features.parquet \
     --out-root $E/modelb --tag ${tag}_s${seed} 2>&1 | tee logs/${tag}_s${seed}.log
}

stamp "STEP3a  confidence sidecar 生成"
$PY build_unc_sidecar.py 2>&1 | tee logs/step3_unc_sidecar.log

for S in 42 43 44; do run u1_conf sdf_avgunc $S; done
for S in 42 43;    do run u0_ctl  sdf_avgctl $S; done

stamp "STEP3 EXT-A DONE"
ls -la $E/modelb/
