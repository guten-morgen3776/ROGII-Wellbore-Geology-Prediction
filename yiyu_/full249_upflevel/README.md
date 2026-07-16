# full249 + UPF-level Model Documentation

## Overview

This model enhances the full249 baseline (249-feature LightGBM 5-fold) with 10
UPF-level (Unified PF-level) particle-filter-derived features, forming a
259-feature model. The UPF features are compressed from cached paths of 4 PF
families, providing independent physical evidence for level/datum selection.

## CV and LB Scores

| Metric | Value |
|---|---|
| **5-fold pooled CV** | **7.5745** |
| level_resid | 5.4838 |
| swing_resid | 5.2251 |
| **Public LB** | **7.474** |
| Kaggle ref | 54598825 (2026-07-12, COMPLETE) |
| LB - CV | -0.10 (honest transfer) |

### Comparison with full249 baseline

| Model | CV | level | swing | LB |
|---|---|---|---|---|
| full249 raw (249 features) | 7.877 | 5.834 | 5.292 | ~7.0-7.1 |
| **full249 + UPF-level (259 features)** | **7.574** | **5.484** | **5.225** | **7.474** |
| delta | -0.302 | -0.350 | -0.067 | — |

UPF-level primarily improves level (-0.35), with a small swing improvement (-0.07).

### Per-fold CV

| Fold | CV | level | swing | best_iter |
|---|---|---|---|---|
| 1 | 6.944 | 4.912 | 4.908 | 797 |
| 2 | 7.817 | 5.723 | 5.325 | 365 |
| 3 | 6.975 | 4.939 | 4.926 | 932 |
| 4 | 7.947 | 5.457 | 5.777 | 820 |
| 5 | 8.108 | 6.270 | 5.140 | 860 |
| **pooled** | **7.574** | **5.484** | **5.225** | — |

## Feature Construction Method

### Data Source: Cached Paths from 4 PF Families

UPF features do not rerun the particle filter. Instead, they use pre-computed
aggregate paths from 4 PF families (`.pkl` files):

| Family | Cache file | pf_scale | Prior weight | obs_power | Characteristics |
|---|---|---|---|---|---|
| **struct** | `predictions_full_struct_hybrid_revert_s16_p120.pkl` | pf_scale_3 | 1/6 | 1.00 | Standard PF, full observation strength |
| **softobs** | `predictions_full_struct_hybrid_softobs055_revert_s32_p300.pkl` | pf_scale_3 | 1/6 | 0.55 | Soft observation, more tolerant GR matching |
| **rate075** | `predictions_full_struct_hybrid_softobs060_rate075_revert_s16_p120.pkl` | pf_scale_8 | 1/3 | 0.60 | Reduced rate noise (0.75x) |
| **starttight** | `predictions_full_struct_hybrid_softobs060_rate075_starttight_revert_s16_p120.pkl` | pf_scale_8 | 1/3 | 0.60 | Tighter early-segment prior |

Each `.pkl` file contains multiple PF seed paths (s16_p120 = 16 seeds x 120
particles; s32_p300 = 32 seeds x 300 particles), row-aligned to the eval zone
of 773 training wells.

### Construction Pipeline

```
4 PF family cached paths
-> Convert each family's paths to drift (subtract last_tvt)
-> Compute per-seed likelihood -> softmax to get seed weights
-> Family prior x seed weight = final weight per path
-> Stack all paths as (n_paths, n_rows) matrix + weight vector
-> Aggregate by weight into UPF features
```

### 10 UPF Features Explained

#### Path-type

**1. `upf_path_d`** — Weighted-average PF path
```
upf_path = sum(weights[i] * paths[i])  over all paths
```
The weighted average of all PF family paths, serving as a consolidated PF drift
prediction. LGB importance rank 1 (1246).

**2. `upf_level_d`** — Weighted-average level (scalar, per-well)
```
upf_level = sum(weights[i] * mean(paths[i]))  per-well constant
```
The weighted average of each path's per-well mean (level), representing the PF
consensus on absolute datum. LGB importance rank 4 (619).

#### Conflict-type

**3. `upf_level_vs_full249_base`** — Conflict between UPF level and full249 level
```
= upf_level - mean(full249_oof)  per-well
```
Positive = PF thinks TVT should be higher; negative = lower. LGB importance
rank 2 (963) — the most informative conflict signal for LGB.

**4. `upf_level_vs_pf_ancc`** — Conflict between UPF level and pf_ancc_d level
```
= upf_level - mean(pf_ancc_d)  per-well
```
Disagreement between UPF consensus and the PF-ANCC feature inside full249.
LGB importance rank 3 (755).

#### Mode-uncertainty-type

All PF paths' per-well levels are clustered into **modes** using a 6ft gap,
where each mode's probability = sum of path weights within that mode.

**5. `upf_mode_std`** — Mode standard deviation
```
= sqrt(sum(mode_prob[i] * (mode_level[i] - upf_level)^2))
```
Standard deviation of the mode distribution. High = PF is uncertain, multiple
competing datums exist.

**6. `upf_mode_range`** — Effective mode range
```
= max(kept_mode_levels) - min(kept_mode_levels)
```
Only modes with probability > 3% or cumulative probability <= 95% are kept.
High = modes are widely spread.

**7. `upf_entropy`** — Normalized entropy
```
= -sum(mode_prob[i] * log(mode_prob[i])) / log(n_modes)
```
Normalized to [0, 1]. High = modes are uniformly distributed (maximum
uncertainty); low = one mode dominates.

**8. `upf_top_prob`** — Strongest mode probability
```
= max(mode_probs)
```
Weight of the highest-probability mode. Near 1 = PF highly confident; near 0.5
= two modes competing.

**9. `upf_top2_gap_ft`** — Top1-top2 mode separation
```
= |mode_level[0] - mode_level[1]|  (ft)
```
Level distance between the two strongest modes. 10-25ft is the typical GR
alias separation in Eagle Ford rhythmic carbonate/marl sequences.

**10. `upf_neartie_10_25`** — Near-tie mode detector (binary)
```
= 1 if (10 <= top2_gap <= 25) and (mode_prob[1] >= 0.6 * mode_prob[0]) and (mode_prob[1] >= 0.20)
```
Detects whether there exist near-tied modes separated by 10-25ft — the
characteristic spacing of Eagle Ford rhythmic carbonate/marl aliasing. These
wells are the hardest datum-selection cases.

### Clustering Method

Mode clustering uses simple gap-based hierarchical clustering:
```
1. Sort all PF paths' per-well levels
2. Iterate sorted levels; when adjacent gap > cluster_gap (6ft), start a new cluster
3. Each cluster's level = weighted average of levels within the cluster
4. Each cluster's probability = sum of weights within / total weight
```

## LightGBM Parameters

```python
learning_rate = 0.02
n_estimators = 2000
num_leaves = 127
min_child_samples = 80
subsample = 0.8
colsample_bytree = 0.6
reg_alpha = 1.0
reg_lambda = 10.0
max_bin = 256
random_state = 42 + fold
n_splits = 5  # GroupKFold by well
early_stopping = 200
```

## Package Contents

```
full249_upflevel/
├── README.md                              — This documentation
├── models/
│   ├── fold1.txt ... fold5.txt            — 5 LightGBM fold models
├── feature_columns.json                   — 259-feature list
├── base_feature_columns.json              — 249 full249 base features
├── upf_features.json                      — 10 UPF feature names
├── manifest.json                          — Model metadata (CV, params, sources)
├── summary_5fold.csv                      — Per-fold training summary
├── oof.npy                               — 5-fold OOF prediction (3,783,989,)
├── cache/
│   └── upf_level_cached_gap6_features.parquet — Pre-computed UPF sidecar
└── code/
    ├── public_train19_upf_level_fold1.py  — UPF 10-feature construction script
    ├── train_full249_upf_level5fold_save.py — 5-fold training + save script
    ├── public_xgb_train19_source.py       — full249 base feature builder (136KB)
    └── public_train19_lgb5fold_repro.py   — LGB 5-fold training wrapper
```

## Prerequisites

- The full249 base features require the competition's official train/test data
  (`horizontal_well.csv` / `typewell.csv`)
- UPF sidecar construction requires 4 PF family cache `.pkl` files (located at
  `cv/artifacts/pf_motion_prior/`)
- The package includes the pre-computed UPF sidecar parquet, which can be used
  directly for training/inference without rerunning PF
- Model files (`.txt`) can be loaded directly with LightGBM for inference
  without retraining

## Private-safe Statement

- The 4 PF family paths are derived from train wells' OOF PF (self-contained
  physics using only the well's own GR/typewell/trajectory)
- UPF feature construction uses only PF paths + full249 OOF + pf_ancc_d (all
  OOF/private-safe)
- No hidden truth, no oracle, no public-LB-specific logic
- For online deployment, PF must be regenerated (cache is for training-side CV
  only)

## Technical References

- Feature construction code: `cv/public_train19_upf_level_fold1.py`
- Training code: `cv/train_full249_upf_level5fold_save.py`
- Handoff: `HANDOFF_20260712_FULL249_UPF_LEVEL_V1.md`
- Kaggle dataset: `yiyu0716/rogii-full249-upflevel-lgb5fold-assets-v001`
