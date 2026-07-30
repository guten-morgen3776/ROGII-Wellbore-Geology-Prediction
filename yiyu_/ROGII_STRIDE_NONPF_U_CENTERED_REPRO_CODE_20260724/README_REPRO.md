# ROGII STRIDE-U non-PF reproducibility package

Package date: 2026-07-24

This is a code-only package for the U-centered, non-particle-filter STRIDE
experiment. It contains no Kaggle data, model files, OOF predictions, feature
caches, or leaderboard submission.

## What can be reproduced

### From raw competition train files

The package can regenerate the U-centered beam:

```text
expected selected output: post
expected pooled RMSE:     12.014705
rows:                     3,783,989
wells:                    773
```

It can also train a new, fully nested physical head on that U-beam candidate.
That is a new experiment; it is not claimed to equal the reference `9.752183`.

### With the reference nested physical OOF supplied separately

The package can exactly recompute the reported two-arm result:

```text
nested physical OOF + U-beam OOF
outer-fold weights
degree-4 deterministic dU projection
expected pooled RMSE: 9.752183
```

The reference nested physical OOF is intentionally not included because this
archive is code-only. The historical physical head was trained on the earlier
`13.721006` HMM/DP/beam composite, whose complete legacy output assets are also
not included.

## This is non-PF

The active path consists of:

```text
variable-length beam/lattice search
log-normal segment-length prior
Cauchy GR/typewell likelihood
U = TVT + Z rate persistence
visible-heel first-action prior
optional fold-safe LightGBM physical residual head
```

It does not use particle propagation, resampling, PF swarms, `sp45`, `track6`,
or `track8`.

## Data layout

Download the Kaggle competition data yourself and arrange:

```text
/path/to/competition/
└── train/
    ├── <well_id>__horizontal_well.csv
    └── <well_id>__typewell.csv
```

The beam reads:

```text
horizontal: MD, Z, GR, TVT_input
typewell:   TVT, GR
```

The train-only evaluation reads hidden `TVT` only after inference to compute
the OOF metric. The optional surface/physical training additionally uses the
organizer train surface columns as fold-training labels; they are never used as
validation-well inference inputs.

## Environment

Reference runtime:

```text
Python 3.12.13
NumPy 2.2.6
Pandas 2.2.3
Numba 0.61.2
Joblib 1.5.3
LightGBM 4.7.0
SciPy 1.18.0
```

Create an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

## Reproduce the U-beam

```bash
bash scripts/run_u_beam.sh /path/to/competition 8
```

The command writes a timestamped directory under:

```text
experiments/beam_u_v5/
```

Verify the generated `oof_best.npz`:

```bash
python cv/verify_reproduction.py \
  --fold-map OOF/geo_kmeans_5fold.csv \
  --u-beam experiments/beam_u_v5/<run>/oof_best.npz
```

The locked configuration is also stored in:

```text
configs/u_beam_firstprior_locked.json
```

Do not run the Python decoder with its defaults; the defaults are deliberately
backward-compatible and do not equal the locked U-beam experiment.

## Recompute the known 9.752183 result

After placing the separately supplied reference physical OOF somewhere local:

```bash
bash scripts/run_known_physical_u_blend.sh \
  /path/to/competition \
  /path/to/u_beam/oof_best.npz \
  /path/to/reference_physical/oof_direct.npy
```

The script fails if the fixed fold map, row alignment, selected U-beam output,
or expected RMSE does not match.

## Run a fresh fully nested physical experiment

To avoid using any historical OOF asset:

```bash
bash scripts/run_fresh_nested_physical_on_u.sh \
  /path/to/competition \
  /path/to/u_beam/oof_best.npz
```

For outer fold `f`, surface features are built with fold `f` removed from every
fit. The physical model for fold `f` is then trained only on other-fold rows and
evaluated on `f`.

This fresh route is scientifically valid, but its result is a new experiment.
It must not be reported as a reproduction of the historical `9.752183` unless
it actually reaches that value.

## Code-only audit

```bash
bash scripts/verify_code_only.sh
```

The audit compiles every Python file, verifies the fixed fold-map checksum, and
fails if model/cache binaries are present.

## Important interpretation

This package reproduces the local `STRIDE-U` implementation. It is not a
byte-for-byte reproduction of Shrey Gandhi's unpublished implementation. The
write-up does not publish the complete decoder code, exact beam pruning,
configuration, or trained/deployed assets.

See:

```text
docs/HANDOFF_20260724_STRIDE_NONPF_U_CENTERED_UNDER10.md
```
