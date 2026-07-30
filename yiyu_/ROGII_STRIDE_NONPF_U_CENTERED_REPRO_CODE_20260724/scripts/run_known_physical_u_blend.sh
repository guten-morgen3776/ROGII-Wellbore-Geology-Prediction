#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPETITION_ROOT="${1:?usage: run_known_physical_u_blend.sh COMPETITION_ROOT U_BEAM_NPZ PHYSICAL_OOF [OUTPUT]}"
U_BEAM_NPZ="${2:?missing U-beam oof_best.npz}"
PHYSICAL_OOF="${3:?missing reference nested physical oof_direct.npy}"
OUTPUT="${4:-$ROOT/experiments/nonpf_physical_u_reproduction}"

python "$ROOT/cv/analyze_physical_u_oof.py" \
  --data-root "$COMPETITION_ROOT/train" \
  --fold-map "$ROOT/OOF/geo_kmeans_5fold.csv" \
  --u-beam "$U_BEAM_NPZ" \
  --physical "$PHYSICAL_OOF" \
  --output "$OUTPUT" \
  --expected-rmse 9.752183032063975

python "$ROOT/cv/verify_reproduction.py" \
  --fold-map "$ROOT/OOF/geo_kmeans_5fold.csv" \
  --u-beam "$U_BEAM_NPZ" \
  --blend-summary "$OUTPUT/summary.json"
