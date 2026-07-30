#!/bin/zsh
# exp285 STEP1 — SDF 源ごとに sg pass sidecar + anchor npy を生成する。
#   sdf_e264 … ★G-DET 用。exp276 の既存 sidecar と byte 一致するはず(決定性の証明)
#   sdf_avg  … T1 本命 (2版マップ平均 argmin, standalone 7.5081)
#   sdf_v351 … C1 対照 (v3.51 単独 argmin, standalone 8.0256 = e264 と同品質)
#   sdf_half … EXT-B ヘッジ (0.5*e264 + 0.5*avg, 7.6340)
# 1源あたり約 10.3 分。exp276 の資産(sidecars/anchors)は読むだけで一切書かない。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
R=/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
cd $R/EXP/exp285
mkdir -p logs artifacts/sidecars artifacts/anchors

export ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1          # ★honest 固定(消すと自井 prior が 0.843ft リーク)
export ROGII_SDF_NPZ=$R/EXP/exp285/artifacts/sdf_sources.npz

stamp() { echo "\n########## $(date '+%m-%d %H:%M:%S')  $1 ##########"; }

if (( $# )); then
  TAGS=("$@")
else
  TAGS=(sdf_e264 sdf_avg sdf_v351 sdf_half)
fi
echo "sources: ${TAGS[@]}"

for TAG in "${TAGS[@]}"; do
  stamp "STEP1 $TAG"
  ROGII_SDF_KEY=$TAG $PY build_sidecars.py \
      --anchor sdf --mode sg --workers 4 --dump-anchor \
      --anchor-out-tag $TAG \
      --out artifacts/sidecars/${TAG}_sg_path_features.parquet 2>&1 | tee logs/step1_${TAG}.log
done

stamp "STEP1 DONE"
ls -la artifacts/anchors/ artifacts/sidecars/
