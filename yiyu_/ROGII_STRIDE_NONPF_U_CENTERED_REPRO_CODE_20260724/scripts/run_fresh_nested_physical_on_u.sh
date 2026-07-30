#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPETITION_ROOT="${1:?usage: run_fresh_nested_physical_on_u.sh COMPETITION_ROOT U_BEAM_NPZ [OUTPUT_ROOT]}"
U_BEAM_NPZ="${2:?missing U-beam oof_best.npz}"
OUTPUT_ROOT="${3:-$ROOT/experiments/fresh_nested_physical_on_u}"
FOLD_MAP="$ROOT/OOF/geo_kmeans_5fold.csv"
U_ARRAY="$OUTPUT_ROOT/u_beam_oof.npy"

mkdir -p "$OUTPUT_ROOT/surfaces" "$OUTPUT_ROOT/models"

python "$ROOT/cv/export_u_beam_oof.py" \
  --data-root "$COMPETITION_ROOT/train" \
  --fold-map "$FOLD_MAP" \
  --input "$U_BEAM_NPZ" \
  --prediction-output "$U_ARRAY" \
  --truth-output "$OUTPUT_ROOT/truth.npy"

for FOLD in 0 1 2 3 4; do
  python "$ROOT/cv/formation_surface_oof_knn.py" \
    --data-root "$COMPETITION_ROOT/train" \
    --fold-map "$FOLD_MAP" \
    --output "$OUTPUT_ROOT/surfaces/outer${FOLD}.npz" \
    --neighbors 96 \
    --samples-per-well 64 \
    --degree 2 \
    --ridge 0.03 \
    --distance-softening 5000 \
    --outer-held-fold "$FOLD"

  python "$ROOT/cv/stride_physical_lgb_geo5.py" \
    --data-root "$COMPETITION_ROOT/train" \
    --fold-map "$FOLD_MAP" \
    --stride-oof "$U_ARRAY" \
    --surface-predictions "$OUTPUT_ROOT/surfaces/outer${FOLD}.npz" \
    --output "$OUTPUT_ROOT/models/outer${FOLD}" \
    --held-fold "$FOLD" \
    --rounds 800 \
    --learning-rate 0.035 \
    --num-leaves 47 \
    --min-data-in-leaf 500 \
    --max-bin 127 \
    --no-save-features
done

python "$ROOT/cv/assemble_nested_physical_oof.py" \
  --data-root "$COMPETITION_ROOT/train" \
  --fold-map "$FOLD_MAP" \
  --input-root "$OUTPUT_ROOT/models" \
  --output "$OUTPUT_ROOT/assembled"

python "$ROOT/cv/analyze_physical_u_oof.py" \
  --data-root "$COMPETITION_ROOT/train" \
  --fold-map "$FOLD_MAP" \
  --u-beam "$U_BEAM_NPZ" \
  --physical "$OUTPUT_ROOT/assembled/oof_direct.npy" \
  --output "$OUTPUT_ROOT/blend"

echo "Fresh U-based physical experiment completed: $OUTPUT_ROOT"
echo "This is a new experiment and is not expected to equal the legacy 9.752183 result."
