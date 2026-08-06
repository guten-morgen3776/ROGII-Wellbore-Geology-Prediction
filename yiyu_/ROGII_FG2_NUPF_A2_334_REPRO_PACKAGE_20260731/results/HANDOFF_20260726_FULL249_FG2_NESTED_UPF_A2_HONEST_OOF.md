# Full249 + FG2 + Nested-UPF10 (+ Nested-A2) Honest OOF

Date: 2026-07-26

## Outcome

The cached-UPF quarantine in the preceding experiment was removed by rebuilding the only learned-model-dependent UPF feature independently for every outer fold. Both requested five-fold models are complete:

| Model | Pooled row RMSE | Mean per-well RMSE |
|---|---:|---:|
| full249 + FG2 + nested-UPF10 | **7.704225** | **5.978147** |
| full249 + FG2 + nested-UPF10 + nested-A2 | **7.071852** | **5.587205** |

No hidden target is used in any validation feature. The result is honest target-OOF under the project's existing nested protocol. The one declared approximation is that nested full249 inner heads reuse the corresponding outer-train imputer/preprocessing frame rather than rebuilding preprocessing for all 20 double-held splits. This approximation is unsupervised and does not expose inner-held targets, but it is not a bit-for-bit fully nested preprocessing rebuild.

## Canonical Protocol

- Fold map: `/root/rogii/OOF/geo_kmeans_5fold.csv`
- Fold SHA256: `ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da`
- Rows: `3,783,989`
- Wells: `773`
- Five outer folds; each outer validation row is predicted only by a final LightGBM model trained without that outer fold.
- Outer-training learned paths are inner cross-fit before they enter the final outer model.
- Primary metric: pooled row-level RMSE.
- Secondary metric: unweighted mean per-well RMSE.

## Cached UPF10 Problem

Nine UPF columns are deterministic same-well physical features computed from test-visible inputs. They do not require cross-fitting. The problematic column was:

```text
upf_level_vs_full249_base
```

It is the UPF well-level drift minus the mean full249 predicted drift for that well. The old global cache used a historical full249 OOF vector, not the current geo5 nested path. Therefore:

1. outer-training rows did not receive outer-specific inner-OOF full249 paths;
2. outer validation rows referenced the historical split rather than current canonical geo5 full249 OOF.

The new sidecar uses:

```text
/root/rogii/OOF/full249_whs_a2_nested_paths_geo5_20260724/full249_nested_by_outer.npy
```

For outer fold `k`:

- fold-k validation rows use the full249 model trained on folds other than k;
- every training row in fold j uses a full249 inner head trained without folds k and j;
- the nine deterministic UPF columns remain bit-identical to the old cache;
- only `upf_level_vs_full249_base` is recomputed.

Nested UPF root:

```text
/root/rogii/OOF/upf10_nested_geo5_20260726/
```

## Feature Composition

| Variant | Composition | Features |
|---|---|---:|
| FG2_NUPF | full249 249 + FG2 26 + nested-UPF10 | 285 |
| FG2_NUPF_A2 | preceding 285 + nested-A2 49 | 334 |

FG2 remains fold-aware: outer-validation TopMarker coordinates exclude the held outer fold; outer-training markers are inner-held; formation surfaces exclude the current training well; validation surfaces use outer-training wells only.

A2 reads one sidecar per outer fold from:

```text
/root/rogii/OOF/full249_whs_a2_nested_geo5_20260724/sidecars/a2_sidecar_outer{k}.npy
```

## Results

### Overall

| Model | Pooled CV | Mean per-well | Delta vs full249 |
|---|---:|---:|---:|
| full249 | 8.148732 | 6.337767 | 0.000000 |
| FG2 | 8.132102 | 6.292698 | -0.016629 |
| nested-A2 | 7.317748 | 5.791529 | -0.830984 |
| quarantined FG2+cached-UPF | 7.713642 | 5.994938 | -0.435089 |
| **FG2+nested-UPF** | **7.704225** | **5.978147** | **-0.444506** |
| quarantined FG2+cached-UPF+A2 | 7.097563 | 5.617822 | -1.051169 |
| **FG2+nested-UPF+nested-A2** | **7.071852** | **5.587205** | **-1.076880** |

Replacing cached UPF with nested UPF improves pooled CV by `0.009417` without A2 and `0.025711` with A2. The A2 model improves the existing nested-A2 reference by `0.245896`.

### Per-fold

| Fold | FG2+nested-UPF | Delta vs cached | FG2+nested-UPF+A2 | Delta vs cached |
|---:|---:|---:|---:|---:|
| 0 | 8.005875 | -0.013170 | 7.674339 | +0.005621 |
| 1 | 7.538418 | -0.042135 | 6.711010 | -0.065757 |
| 2 | 6.601044 | -0.027097 | 6.328998 | -0.011085 |
| 3 | 8.591551 | +0.060543 | 7.267822 | -0.057340 |
| 4 | 7.646513 | -0.039217 | 7.317949 | -0.002169 |

Nested UPF improves the cached version in 4/5 folds for both variants. The pooled result improves despite fold3 regression in the model without A2.

### Well Buckets

Buckets are assigned from full249 per-well OOF RMSE.

| Variant | Good `<=6` | Medium `(6,10]` | Hard `>10` | Improved / worsened wells |
|---|---:|---:|---:|---:|
| FG2+nested-UPF | -0.009821 | -0.395064 | -1.780839 | 471 / 302 |
| FG2+nested-UPF+A2 | -0.001773 | -1.038982 | -3.437990 | 498 / 275 |

The strongest result has a better control-first profile than the quarantined version:

- the good-well bucket is effectively neutral and slightly improved;
- the cached A2 version previously worsened good wells by `+0.016357`;
- medium and hard wells retain large gains;
- hard wells improve in 93/112 cases and worsen in 19/112.

## Model and Runtime

Both variants use the established full249 LightGBM parameters:

```text
learning_rate=0.02
num_leaves=127
min_child_samples=80
subsample=0.8
subsample_freq=1
colsample_bytree=0.6
reg_alpha=1.0
reg_lambda=10.0
max_bin=256
n_estimators=8000
early_stopping_rounds=200
random_state=43+fold
```

Five outer folds ran concurrently with 25 threads per process. Fold4 FG2+nested-UPF required 2954 iterations and about 1050 seconds; this explains most wall time. Ten fold models were saved successfully. The rebuilt comparator contributes only about `0.23%` to `0.73%` of total model gain across folds and does not dominate the final estimators.

## Artifacts

```text
Builder: /root/rogii/cv/build_nested_upf10_geo5.py
SHA256 0fbb5845fb95a6025a3ced2a60bcdd84431abebd39ca742fae6ace976c36b1c2

Training: /root/rogii/cv/train_full249_fg2_nestedupf_a2_onefold.py
SHA256 f6d2a6790f32451ab1496fc8e8f682b2b4af548ab0e12f9d4489f73b14630f7d

Aggregation: /root/rogii/cv/summarize_full249_fg2_nestedupf_a2_geo5.py
SHA256 1d4bd6632f8d1c270572f11543cdff080e5edb39eae3eae72600e4920fd37879

Experiment: /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_20260726/

FG2_NUPF/oof/oof.npy
SHA256 6dc26f8802432cab2c320391ec04baacc74e2dd36c3e99f6e12627c6de09c8ff

FG2_NUPF_A2/oof/oof.npy
SHA256 e2e8759b4d63ae174d412a9083a9c92e684bb77a891352dc2b2feb51d389fd42

SUMMARY.json
SHA256 7a4853438089c0088d6dc19eb0f623210d0e00fd442bfab611cf60edb7ca9efa
```

## Reproduction

Use `/root/rogii/.venv_gbdt`; `/root/.venv` does not contain LightGBM.

```bash
/root/rogii/.venv_gbdt/bin/python /root/rogii/cv/build_nested_upf10_geo5.py \
  --out /root/rogii/OOF/upf10_nested_geo5_REPRO

mkdir -p /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO/logs
seq 0 4 | xargs -P 5 -I '{}' bash -c \
  '/root/rogii/.venv_gbdt/bin/python /root/rogii/cv/train_full249_fg2_nestedupf_a2_onefold.py \
   --fold "$1" --threads 25 \
   --upf-root /root/rogii/OOF/upf10_nested_geo5_REPRO \
   --out-root /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO \
   > /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO/logs/fold"$1".log 2>&1' _ '{}'

/root/rogii/.venv_gbdt/bin/python \
  /root/rogii/cv/summarize_full249_fg2_nestedupf_a2_geo5.py \
  --root /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO
```

Every reproduction directory must be new because the scripts intentionally refuse to overwrite fold and sidecar roots.

## Private-Safe Status

The inference semantics are Private-safe:

- UPF9 uses only same-well visible prefix, hidden-segment GR, trajectory, and that well's typewell;
- nested full249 and A2 learned paths use target-OOF predictions during final outer training;
- FG2 validation markers and surfaces exclude held wells;
- no public-LB labels, overlap truth, or hidden test truth is used.

This removes the old UPF cache quarantine and is eligible for the next deployment audit under the declared target-OOF protocol. Before calling it a mathematically exact full-pipeline outer5 x inner4 preprocessing rebuild, full249 feature imputers would still need regeneration for all 20 double-held splits. That stricter check affects preprocessing isolation, not target isolation.

No Kaggle submission was made. This result was not added to `rogii-exp.md` because that file requires explicit user approval.
