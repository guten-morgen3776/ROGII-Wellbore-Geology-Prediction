# Handoff 2026-07-24: full249-A2 + GSN/WARP/HMM/STRIDE Weight Scan

## Result

The five-arm scan does not improve the honest weight-crossfit result.

| Blend | Full-OOF fitted diagnostic | Strict weight-crossfit |
|---|---:|---:|
| A2 + GSN | 6.650055 | **6.683424** |
| A2 + GSN + WARP + HMM + STRIDE-U | **6.642223** | 6.723090 |

The five-arm full-OOF fit gains only `-0.007832`, while strict crossfit worsens
by `+0.039666`. It improves only held fold2 and worsens the other four folds.

## Full-OOF Continuous Optimum (Diagnostic Only)

```text
full249-A2   0.550325
HMM          0.037666
WARP         0.011722
GSN          0.397785
STRIDE-U     0.002503
RMSE         6.642223
```

The rounded 1% grid gives `0.55/0.04/0.01/0.40/0.00 = 6.642323`.

## Strict Crossfit

Mean fold weights:

```text
full249-A2   0.538820
HMM          0.041124
WARP         0.012191
GSN          0.397170
STRIDE-U     0.010694
RMSE         6.723090
```

Fold RMSE:

```text
fold0  7.425099
fold1  5.955105
fold2  5.626682
fold3  7.592175
fold4  6.790989
```

The A2 model already consumes WARP/HMM/STRIDE path, consensus and physical
features. Adding those same arms again as global blend legs mostly double-counts
their information. STRIDE receives effectively zero full-OOF weight, and the
small HMM/WARP weights are not stable enough across folds.

## Artifacts

```text
script:   cv/blend_sweep_full249_a2_5arm_geo5_20260724.py
root:     OOF/blend_sweep_full249_a2_5arm_geo5_20260724/
summary:  OOF/blend_sweep_full249_a2_5arm_geo5_20260724/SUMMARY.json
OOF:      OOF/blend_sweep_full249_a2_5arm_geo5_20260724/crossfit_oof.npy
```

All results inherit full249-A2's standard stacked-OOF quarantine. No Kaggle
submission was made and `rogii-exp.md` was not modified.
