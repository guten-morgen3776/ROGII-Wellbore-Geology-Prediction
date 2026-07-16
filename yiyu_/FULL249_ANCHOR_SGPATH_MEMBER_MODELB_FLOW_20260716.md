# full249 Anchor -> sg_path/member Posterior -> Final ModelB Flow

Date: 2026-07-16

This document describes the current `full249 anchor + sg_path + member_lgb posterior + final LGB ModelB` route, plus the ablation where `sg_prop_d` is submitted directly without the final ModelB.

## Scope

The route is intentionally a no-strongbase route:

```text
full249 features
-> full249 5-fold LGB anchor drift
-> sg_path candidate pool
-> cluster selector
-> segmented posterior path
-> member_lgb posterior path features
-> final 295-feature LGB ModelB
-> TVT = last_tvt + predicted drift
```

It does not run the old strong_base generator, Engine-A, or Engine-E. The only online base/anchor is the `full249` 5-fold LGB prediction.

## Main Assets And Code

| Component | Path |
|---|---|
| Training script | `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py` |
| full249 base asset | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets` |
| online sg/member asset | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` |
| final ModelB asset | `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` |
| local sidecar cache | `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/sgpath_member_full249_anchor_v1` |
| final Kaggle kernel | `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgmember-submission-v001` |
| sg_prop direct Kaggle kernel | `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgprop-submission-v001` |

Key online functions:

| Stage | Function |
|---|---|
| candidate pool | `sg_path_online_lib.py::build_candidate_pool()` |
| candidate clustering | `sg_path_online_lib.py::build_cluster_table()` |
| cluster scoring | `sg_path_online_lib.py::score_clusters_with_selector()` |
| segmented posterior | `sg_path_online_lib.py::segmented_posterior_path()` |
| sg/member sidecars | `member_path_online_lib.py::build_sg_and_member_path_features()` |
| member scoring | `member_path_online_lib.py::score_member_candidates()` |

## CV Summary

The CV scheme is 5-fold `GroupKFold` by `well`. Training rows use out-of-fold anchor predictions; validation rows never use a same-fold full249 base prediction.

| Route | Features Used | Output | RMSE | Level RMSE | Swing RMSE |
|---|---:|---|---:|---:|---:|
| full249 anchor only | 249 | `public_lgb_base_d` | 7.8769707 | 5.8340913 | 5.2924518 |
| sg_path direct ablation | anchor + sg candidate posterior | `sg_prop_d` directly | 7.5846439 | 5.6698356 | 5.0378355 |
| final ModelB | 249 + 17 sg + 29 member = 295 | 5-fold LGB drift | 7.0167675 | 4.9636874 | 4.9595213 |

Final ModelB fold breakdown:

| Fold | RMSE | Level RMSE | Swing RMSE | Best Iteration |
|---:|---:|---:|---:|---:|
| 1 | 6.2160907 | 4.2894101 | 4.4989715 | 1002 |
| 2 | 7.0101380 | 4.9422708 | 4.9715190 | 186 |
| 3 | 6.6482191 | 4.9129915 | 4.4789877 | 975 |
| 4 | 7.2185893 | 4.4791365 | 5.6608615 | 712 |
| 5 | 7.8806272 | 6.0152597 | 5.0912614 | 122 |

The `sg_prop_d` direct version was submitted as Kaggle code submission ref `54751070` with message:

```text
full249 anchor sg_path sg_prop_d direct CV7.584644 private-safe
```

The user asked not to wait for the LB score, so no final LB score is recorded here for that direct ablation.

## Step 1: full249 Features

`full249` is the baseline row-wise feature table built by the public train19 feature pipeline and cached under:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache
```

The model target is drift from the visible prefix anchor, and the final TVT is recovered as:

```text
TVT = last_tvt + drift_prediction
```

The full249 base asset stores:

```text
249 feature columns
5 LightGBM fold models
OOF drift predictions for training
```

At training time, `public_lgb_base_d` is loaded from:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_lgb5fold/oof.npy
```

At test time, `public_lgb_base_d` is the mean prediction of the five full249 LGB fold models.

This OOF/train versus 5-fold-mean/test rule is the main private-safe constraint of the route.

## Step 2: full249 Anchor Path

For each hidden row, the anchor TVT path is:

```text
anchor_tvt = last_tvt + public_lgb_base_d
```

The anchor is not treated as truth. It is only the center around which candidate paths are generated and later scored.

The current cached anchor-only CV is:

```text
RMSE 7.8769707
level 5.8340913
swing 5.2924518
```

## Step 3: sg_path Candidate Pool

The sg_path generator builds about 60 candidate paths per well around the full249 anchor. Candidate generation is online and deployable because it uses only the test well's visible prefix, the full hidden GR/log inputs available in the competition test files, typewell files, and train-space priors packaged in the asset.

Main candidate families:

| Family | Meaning |
|---|---|
| `anchor` | keep the full249 anchor path |
| `level_grid` | constant/ramped level shifts around the anchor |
| `piecewise_u` | low-order/sparse-control paths in `U = TVT + Z` space |
| `prefix_u_rate` | extend the visible heel's U-space trend |
| `selfgr` | same-well GR motif matching between known and hidden segments |
| `formation_contact` | train-space formation surface prior calibrated by the known heel |

The candidate pool stores each candidate path as a drift sequence. The online code also keeps per-candidate evidence such as family, level delta, prefix-continuity costs, family indicators, and aggregated cluster features.

## Step 4: Cluster Selector

Candidates are grouped into datum/mode clusters by `mean_level_delta`, using an approximately 8 ft gap rule. This turns many path variants into a smaller set of level/mode hypotheses.

The cluster selector then scores each cluster using two online models from the common memberpath asset:

```text
sg_selector_models/*.joblib
sg_selector_lgb/*.txt
```

The selector deliberately avoids target/oracle columns. In the current online library it also filters out many same-evidence or leaky feature names when constructing cluster aggregates.

The cluster selector output is:

```text
tab_score
```

This is the first learned score used to rank candidate modes.

## Step 5: Segmented Posterior For `sg_prop_d`

Within each well, the top candidate paths are passed through a segmented posterior smoother:

```text
top 24 candidate paths
segment length = 64 rows
emission = score_weight * robust_z(candidate_score) - geology_beta * geology_sequence_cost
transition = path continuity and jump penalty between adjacent segments
posterior = forward-backward over candidate states
path = posterior mean path per segment
```

Current key parameters:

```text
score_weight = 0.15
geology_beta = 0.4
transition_sigma = 2.0
jump_sigma = 18.0
temperature = 1.0
```

The posterior path is not fully trusted. It is blended back into the anchor with a ramp and clipping:

```text
sg_prop_d = anchor_d + 0.64 * clip(posterior_d - anchor_d, -12, +12) * ramp
```

This produces the 17 sg_path features:

```text
sg_base_d
sg_prop_d
sg_move_d
sg_abs_move_d
sg_move_x_frac
sg_abs_move_x_frac
sg_abs_move_x_mdsqrt
sg_prop_minus_ext50
sg_prop_minus_ext200
sg_prop_minus_extall
sg_prop_minus_pf_ancc
sg_prop_minus_beam_mean
sg_prop_minus_sc_ens
sg_prop_minus_cal_proj
sg_prop_minus_noc_proj
sg_candidate_disagree_std
sg_candidate_disagree_range
```

The direct sg_path ablation simply submits:

```text
drift = sg_prop_d
TVT = last_tvt + sg_prop_d
```

Its local CV is:

```text
RMSE 7.5846439
level 5.6698356
swing 5.0378355
```

This shows that sg_path is a better path proposal than the raw full249 anchor, but it is still not strong enough to be the final prediction by itself.

## Step 6: member_lgb Posterior Path Features

The member path layer reuses the same candidate pool, clusters, and segmented posterior mechanism, but adds a candidate/member-level LightGBM selector:

```text
member_selector_online_common_lgb.txt
```

The member selector is applied to individual candidate members, not only to clusters. For each candidate, the scoring stack is roughly:

```text
cluster tab_score
+ prefix_member_score
+ member_weight * member_lgb_score
```

Multiple posterior paths are generated with different `member_weight` values:

```text
0.0, 0.25, 0.5, 1.0, 2.0, 4.0
```

These become:

```text
memb_path_mtw0_d
memb_path_mtw0p25_d
memb_path_mtw0p5_d
memb_path_mtw1_d
memb_path_mtw2_d
memb_path_mtw4_d
```

The final member sidecar has 29 features:

```text
memb_base_d
memb_prop_best_d
memb_prop_mean_d
memb_prop_std_d
memb_prop_range_d
memb_best_minus_memberbase
memb_mean_minus_memberbase
memb_best_minus_sg_prop
memb_mean_minus_sg_prop
memb_best_minus_ext50
memb_best_minus_ext200
memb_best_minus_pf_ancc
memb_best_minus_beam_mean
memb_best_minus_sc_ens
memb_best_minus_cal_proj
memb_best_minus_noc_proj
memb_abs_best_move_x_frac
memb_abs_best_sg_gap_x_frac
memb_prop_std_x_frac
memb_prop_range_x_frac
memb_abs_best_move_x_mdsqrt
memb_path_mtw0_d
memb_path_mtw0p25_d
memb_path_mtw0p5_d
memb_path_mtw1_d
memb_path_mtw2_d
memb_path_mtw4_d
memb_candidate_disagree_std
memb_candidate_disagree_range
```

The member layer is important because it does not force a single hard candidate. It exposes best path, mean path, uncertainty, disagreement, and several posterior temperature/member-weight variants to the final LGB.

## Step 7: Final LGB ModelB

Final ModelB trains one 5-fold LightGBM drift model on:

```text
249 full249 features
+ 17 sg_path features
+ 29 member_path features
= 295 total features
```

The final model consumes the candidate posterior outputs as sidecar evidence. It does not blindly overwrite the full249 anchor with the selector's best path.

Final prediction:

```text
drift = mean(final_LGB_fold_predictions)
TVT = last_tvt + drift
```

Local CV:

```text
RMSE 7.0167675
level 4.9636874
swing 4.9595213
```

This is much better than direct `sg_prop_d`, especially on level error, because ModelB can learn when candidate posterior evidence should move the full249 anchor and when it should ignore or hedge it.

## Private-Safe Notes

The private-safe policy recorded in metadata is:

```text
Pseudo-test strips hidden target-only columns; anchor is OOF for train and must be 5fold-mean full249 prediction for test.
```

Concretely:

1. Training candidate generation uses a pseudo-test layout so the online code sees training wells in a test-like file structure.
2. The full249 anchor is OOF on train rows, avoiding same-fold leakage into sg_path/member sidecars.
3. At official test time, the same anchor column is computed from the five trained full249 fold models.
4. Final ModelB is trained with `GroupKFold` by `well`, so validation wells are held out as complete wells.
5. The online kernel uses only packaged public/private assets and the official test input files.

## Interpretation

`sg_path` by itself is a proposal generator. It improves the full249 anchor, but its selector/posterior is not reliable enough to be trusted as the final answer for every well.

The successful part of the route is the role separation:

```text
full249 LGB = stable row-wise anchor
sg_path = candidate path proposal and mode evidence
member_lgb = candidate/member posterior evidence
final ModelB = learned consumer that decides how much to trust the sidecars
```

This is why the direct `sg_prop_d` CV is `7.5846439`, while the final ModelB CV improves to `7.0167675`.

