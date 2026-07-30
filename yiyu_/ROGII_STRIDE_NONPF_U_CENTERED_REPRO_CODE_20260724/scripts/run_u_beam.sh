#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPETITION_ROOT="${1:?usage: run_u_beam.sh /path/to/competition [n_jobs] [output_root]}"
N_JOBS="${2:-8}"
OUTPUT_ROOT="${3:-$ROOT/experiments/beam_u_v5}"

test -d "$COMPETITION_ROOT/train" || {
  echo "missing directory: $COMPETITION_ROOT/train" >&2
  exit 2
}

ROGII_ROOT="$ROOT" \
ROGII_DATA_ROOT="$COMPETITION_ROOT" \
python "$ROOT/cv/stride_backbone_beam_v4.py" \
  --split train \
  --tag e3_u_firstprior_w105_full773 \
  --out-dir "$OUTPUT_ROOT" \
  --max-wells 0 \
  --n-jobs "$N_JOBS" \
  --backend threading \
  --h-grid 70,110,160,230,330,500 \
  --min-first-h 0 \
  --rate-min -0.20 \
  --rate-max 0.20 \
  --rate-step 0.01 \
  --beam-width 128 \
  --max-steps 100 \
  --like-stride 12 \
  --tw-step 0.25 \
  --gr-window 3 \
  --tw-gr-window 3 \
  --gr-sigma 22 \
  --len-median 230 \
  --len-sigma 0.66 \
  --len-weight 0.8 \
  --persist-weight 3 \
  --rate-sigma 0.04 \
  --trend-tail 300 \
  --init-rate-clamp 0.04 \
  --post-temp 8 \
  --tvt-bin 2 \
  --pos-bin 48 \
  --rate-bin 0.01 \
  --adapt-k 0 \
  --zero-pull 0 \
  --offset-cal \
  --no-avg-cauchy \
  --use-drilled-u \
  --first-rate-weight 1.05 \
  --first-rate-sigma 0.04
