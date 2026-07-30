# exp287 add-on — the OOF files you reported as missing

**Supplement to `ROGII_EXP287_SHARE_20260730.zip`. That archive is unchanged.**

## First: the submission was never blocked by this

`submission_exp287_argmin_sg_p3.ipynb` reads **only** the competition data and the three Kaggle
datasets listed in the main archive. None of the files below appear anywhere in the notebook — you can
grep it. What failed is the optional check `source/verify_blend.py`, which resolved these arrays from
paths inside our repository.

## What is here

The six files, **at the exact paths you named**, unmodified (byte-for-byte copies), plus fixed
scripts that read them:

```
EXP/exp276/artifacts/modelb/geo_v5na/oof.npy                       15.1 MB   ModelB drift
EXP/exp271/oof_raw_geo.npz                                          9.2 MB   WARP
EXP/exp223/cv773_hmm.npz                                          121.1 MB   HMM
EXP/exp284/artifacts/arm284_canonical.npz                          50.5 MB   CNN-SDF (2-version)
EXP/exp264/arm264_canonical.npz                                    25.5 MB   CNN-SDF (v3.1 only)
yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/
    frozen_oof/canonical_compact.npz                                6.4 MB   truth / folds / wells
scripts/reproduce_cv.py        recomputes the reported CV numbers from the files above
scripts/verify_blend.py        drop-in replacement for source/verify_blend.py
scripts/infer_exp287.py        copy of the engine, so verify_blend.py can read its frozen constants
SHA256SUMS
```

`EXP/exp264/arm264_canonical.npz` was not on your list but is needed for the `e264_argmin` row of the
grid, so it is included.

Requirements: **numpy + scipy only**. No torch, no LightGBM, no competition data.

## Usage

```bash
cd ROGII_EXP287_OOF_ADDON_20260730
python scripts/reproduce_cv.py --quick     # ~1 min  — the submitted cell only
python scripts/reproduce_cv.py             # ~15 min — the full 4 x 4 grid
python scripts/verify_blend.py             # ~1 min  — frozen coefficients vs the experiment
```

Both resolve the data relative to the add-on root by default; use `--root /path/to/repo` if you would
rather point them at a checkout of ours. Both print `PASS`/`FAIL` and exit non-zero on failure.

Verified here, reading only the files in this archive:

```
[1] sanity
  OK   flat persistence                15.909853  (expected 15.909900)
[2] arm standalone RMSE
  OK   modelb                           6.773527
  OK   warp                            11.054243
  OK   hmm                             11.044438
  OK   e264_argmin                      8.083019
  OK   e284_avg_argmin                  7.508142
  OK   e284_avg_argmin_sg               7.490351
  OK   e284_avg_fused                   7.450769
[3] held-fold cross-fitted CV
  OK   e284_avg_argmin_sg|P3            6.493221   <- SUBMITTED
       mean held-fold weights: modelb 0.4481 / warp 0.0930 / hmm 0.0908 / sdf 0.3682
[4] frozen deployment coefficients (in-sample value of the full-OOF fit; NOT a CV)
  OK   fullfit in-sample                6.409141
PASS
```

The full grid also reproduces all 13 cells, including `e264_argmin|P3` = 6.6234 and
`e284_avg_fused|P3` = 6.4788.

## One thing to know about the arrays

Everything is in canonical row order: 3,783,989 evaluation rows (`TVT_input` is NaN), wells
concatenated in canonical order, matching `canonical_compact.npz`.

**Two of the files hold absolute TVT, not drift.** The blend works in drift space
(`TVT − last visible TVT_input`), so the scripts convert:

| file | key | space | conversion applied |
|---|---|---|---|
| `exp271/oof_raw_geo.npz` | `pred` | absolute TVT | `pred − (true − truth)` |
| `exp223/cv773_hmm.npz` | `hmm` | absolute TVT | `hmm − (true − truth)` |
| `exp276/.../oof.npy` | — | **already drift** | none |
| `exp284/arm284_canonical.npz` | `e284_avg_*` | **already drift** | none |
| `exp264/arm264_canonical.npz` | `exp264_argmin` | **already drift** | none |

If you write your own comparison, apply the same conversion or the arms will not be on a common
scale. The unused keys in those npz files (`pf`, `per`, `rw_*` in the HMM file; `e284_v351_argmin`,
`e284_avg_vit_best` in the SDF file) are other arms/decodes, not needed here.

## Two numbers, do not mix them up

- **6.493222** — held-fold cross-fitted CV. For held fold `k`, the blend weights *and* the cubic
  coefficients are fitted on the other four folds only. **This is the number to quote.**
- **6.409141** — in-sample value of the full-OOF fit whose coefficients are frozen in the engine and
  used at inference. A deployment diagnostic, **not a CV**.

For reference: `geo_v5na` alone is CV **6.7735** / public LB **5.939**. The 4-arm blend is CV
**6.4932** / public LB **5.822**. The 5.822 belongs to the blend, not to ModelB.

## Bonus: the grid shows savgol should be dropped

All four SDF decode variants are here, so you can reproduce the finding that
`e284_avg_argmin | P3` scores **6.4808** versus **6.4932** for the submitted `argmin_sg`. The smoothed
arm is better standalone (7.4904 < 7.5081) but worse inside the blend, because smoothing removes the
decorrelated variance the blend was exploiting. If you rebuild the notebook, use `avg_argmin`.
