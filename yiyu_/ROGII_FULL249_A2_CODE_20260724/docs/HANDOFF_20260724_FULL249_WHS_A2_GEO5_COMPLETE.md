# Handoff 2026-07-24: full249-WHS A2 Canonical Geo5 Models

## Result

The requested five-fold A2 model suite is complete.

```text
full249:                         8.148732
full249-WHS A2:                 7.298638  (delta -0.850094)
full249 + GSN fixed:            7.046076
full249-WHS A2 + GSN fixed:     6.705756  (delta -0.340321)
```

The GSN diagnostic keeps the previously frozen weights:

```text
0.4823746208 * (full249 or A2) + 0.5176253792 * GSN
```

No GSN prediction was used as an A2 training feature.

The subsequent two-arm best-weight scan gives:

```text
formal fold-weight-crossfit:  6.683424
mean weights:                 0.596343 A2 + 0.403657 GSN
full-OOF fixed optimum:       6.650055
fixed diagnostic weights:     0.597729 A2 + 0.402271 GSN
```

The full-OOF optimum is diagnostic only. The formal blend row uses weights
fitted on the other four folds for each held fold. Both inherit A2's non-nested
quarantine status.

## Five Folds

| Fold | full249 | A2 | Delta | A2 best iteration |
|---:|---:|---:|---:|---:|
| 0 | 8.981635 | 8.041693 | -0.939942 | 679 |
| 1 | 8.058577 | 6.884764 | -1.173813 | 190 |
| 2 | 6.992040 | 6.465918 | -0.526123 | 156 |
| 3 | 8.915682 | 7.610048 | -1.305634 | 474 |
| 4 | 7.642451 | 7.409393 | -0.233058 | 134 |

All five folds improve. The large variation in best iteration and fold gain
shows that the sidecar effect remains fold-dependent.

## Configuration

```text
base:               canonical full249, 249 features
A2 sidecar:         49 features
total:              298 features
paths:              full249, WARP, HMM, STRIDE-U
evidence:           raw paths, full249-relative deltas, WHS/all consensus,
                    pairwise disagreement, path/U rates, U roughness,
                    101/301/801-row disagreement summaries
split:              OOF/geo_kmeans_5fold.csv
fold SHA256:        ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
parallel training:  up to 4 folds x 32 threads = 128 threads
```

The dominant features across folds are `cons_all_median`, `cons_all_mean`,
`path_full249_d`, `cons_whs_mean`, sign agreement, WHS median and HMM path.

## Metrics

| Metric | full249 | A2 | Delta |
|---|---:|---:|---:|
| pooled RMSE | 8.148732 | 7.298638 | -0.850094 |
| level RMSE | 6.026663 | 5.241661 | -0.785002 |
| swing RMSE | 5.484629 | 5.078888 | -0.405741 |
| mean per-well RMSE | 6.337767 | 5.772515 | -0.565252 |

A2 improves 468/773 wells (`60.54%`). The fixed A2+GSN blend improves 438/773
wells (`56.66%`) against the fixed full249+GSN blend.

## Good/Hard-Well Diagnostic

Buckets use true full249 per-well error and are diagnostic only.

| Bucket | full249 | A2 | A2 delta | full249+GSN | A2+GSN | Blend delta |
|---:|---:|---:|---:|---:|---:|---:|
| Q1 easiest | 2.310323 | 2.593981 | +0.283658 | 2.464622 | 2.635434 | +0.170812 |
| Q2 | 3.521915 | 3.969496 | +0.447581 | 3.478954 | 3.712869 | +0.233915 |
| Q3 | 4.945133 | 5.185304 | +0.240171 | 4.586754 | 4.816310 | +0.229556 |
| Q4 | 7.058134 | 6.650481 | -0.407653 | 6.089164 | 6.019780 | -0.069384 |
| Q5 hardest | 15.362586 | 13.018952 | -2.343634 | 13.003562 | 11.919261 | -1.084301 |

The score is strong, but the failure shape remains unsuitable for immediate LB
promotion: A2 improves hard wells while degrading Q1-Q3.

## OOF Strictness

The original 249-feature frames are outer-fold honest. The A2 feature builder
is Private-safe and does not read hidden horizontal TVT. However, this is a
standard stacked-OOF experiment, not a fully nested `outer5 x inner4` stack:
base OOF values used on outer-train rows were not rebuilt inside each outer
fold. Therefore `7.298638` is quarantined and must not be described as a fully
honest end-to-end promotion CV.

## Artifacts

```text
training script:  cv/train_full249_whs_a2_geo5_20260724.py
experiment root:  OOF/full249_whs_a2_geo5_20260724/
models:           OOF/full249_whs_a2_geo5_20260724/models/model_fold{0..4}.txt
OOF:              OOF/full249_whs_a2_geo5_20260724/oof.npy
OOF SHA256:       12ad50b35442a552255d99aeedcc0f9cdad95818ca8562a7cc8dd827ea34d91f
summary:          OOF/full249_whs_a2_geo5_20260724/SUMMARY.json
inference notes:  OOF/full249_whs_a2_geo5_20260724/INFER_PROTOCOL.json
blend scan:       OOF/blend_full249_a2_gsn_geo5_20260724/SUMMARY.json
blend crossfit:   OOF/blend_full249_a2_gsn_geo5_20260724/crossfit_oof.npy
```

Model SHA256 values are recorded in `SUMMARY.json`. Test deployment code has
not been built: online inference must recreate the same WARP/HMM/STRIDE paths
and 49 A2 features, then combine them with each fold's matching 249-feature
frame.

## Next Step

Do not submit the direct A2 suite yet. The next experiment should use
same-well pseudo-cutoff reliability to gate or shrink `A2 - full249`, with an
explicit Q1-Q3 protection constraint. If that succeeds, validate the compact
route with `outer5 x inner4` rebuilding before Kaggle packaging.

No Kaggle submission was made. `rogii-exp.md` was not modified.
