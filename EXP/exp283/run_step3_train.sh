#!/bin/zsh
# exp283 STEP3 — 学習マトリクス。RAM/ディスク律速のため **逐次**実行。
#   列数: v5na=411(=exp276 geo_v5na 再現ゲート) / v6mat=426(B層15) / v6arm=431(A層1+cross19)
#         v6full=481(A2+m2_sg17+B15+cross36)
#   fold は exp276/foldmap_geo.json(全アーム geo_kmeans 揃え)。seed は 42/43/44 の3本
#   (exp282: σ_run=0.0188 / MDE=0.0132 なので単発 A/B は測定不能)。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp283
stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }

for SEED in 42 43 44; do
  stamp "v5na  seed=$SEED (411)"
  $PY train_modelb.py --features v5na  --expect-cols 411 --n-jobs 6 --seed $SEED --tag v5na_s$SEED
  stamp "v6mat seed=$SEED (426)"
  $PY train_modelb.py --features v6mat --expect-cols 426 --n-jobs 6 --seed $SEED --tag v6mat_s$SEED
  stamp "v6arm seed=$SEED (431)"
  $PY train_modelb.py --features v6arm --expect-cols 431 --n-jobs 6 --seed $SEED --tag v6arm_s$SEED
  stamp "v6full seed=$SEED (481)"
  $PY train_modelb.py --features v6full --expect-cols 481 --n-jobs 6 --seed $SEED --tag v6full_s$SEED
done

stamp "STEP3c  v6mat FOLD-OUT seed=42 (426) — LOO vs fold-out A/B"
$PY train_modelb.py --features v6mat --expect-cols 426 --n-jobs 6 --seed 42 \
    --m2-features artifacts/m2_row_features_foldout.parquet --tag v6mat_foldout_s42

stamp "STEP3 DONE"
ls -la artifacts/modelb/
