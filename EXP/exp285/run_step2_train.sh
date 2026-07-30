#!/bin/zsh
# exp285 STEP2 — Core 学習。exp276/train_modelb.py を **無改変**で呼ぶ(swap は CLI だけで足りる)。
#   V0  v5na     411 : exp283/artifacts/modelb/v5na_s4{2,3,4} を symlink 再利用(再学習しない)
#   T1  t1_avg   411 : SDF 源 → sdf_avg  (2版マップ平均 argmin, standalone 7.5081) ★本命
#   C1  c1_v351  411 : SDF 源 → sdf_v351 (v3.51 単独 argmin, 8.0256 = e264 と同品質) ★対照
#   C0  c0_nosdf 368 : SDF 由来 43列を --drop-cols で純削除 ★分母
#   H1  h1_half  411 : SDF 源 → sdf_half (0.5*e264+0.5*avg, 7.6340) ★public ヘッジ
# fold は exp276/foldmap_geo.json(既定)。seed は exp282 σ_run=0.0188 を踏まえ複数本。
# RAM 律速のため逐次。1 run 約 28 分。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
R=/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
E=$R/EXP/exp285/artifacts
T=$R/EXP/exp276/train_modelb.py
cd $R/EXP/exp285
mkdir -p logs $E/modelb

stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }

run () {  # run <tag> <src> <expect_cols> <seed> [extra args...]
  local tag=$1 src=$2 expect=$3 seed=$4; shift 4
  stamp "$tag seed=$seed (src=$src, cols=$expect)"
  $PY $T --features v5na --expect-cols $expect --n-jobs 6 --seed $seed \
     --sdf-oof        $E/anchors/${src}_oof.npy \
     --sdf-sg-sidecar $E/sidecars/${src}_sg_path_features.parquet \
     --out-root $E/modelb --tag ${tag}_s${seed} "$@" 2>&1 | tee logs/${tag}_s${seed}.log
}

# ── V0: exp283 の 3run を symlink(同一コード・同一入力・同一ハイパラ = 再学習不要) ──
for S in 42 43 44; do
  [ -e $E/modelb/v5na_s$S ] || ln -s $R/EXP/exp283/artifacts/modelb/v5na_s$S $E/modelb/v5na_s$S
done
stamp "V0 = exp283 v5na_s{42,43,44} を symlink 再利用 (6.773527 / 6.789984 / 6.778545)"

# ── Core ──
for S in 42 43 44; do run t1_avg  sdf_avg  411 $S; done
for S in 42 43 44; do run c1_v351 sdf_v351 411 $S; done
run c0_nosdf sdf_e264 368 42 --drop-cols @$R/EXP/exp285/sdf43.txt
for S in 42 43; do run h1_half sdf_half 411 $S; done

stamp "STEP2 CORE DONE"
ls -la $E/modelb/
