# ROGII Strict Geo5 CV6.101265

## Technical Reproduction and Deployment Guide

This package documents and reproduces the strict Geo5 version of the ROGII
five-arm D pipeline. It replaces the former `6.093588` result, whose UPF
structural cloud did not exclude the complete held outer fold.

The corrected formal score is:

```text
strict outer-crossfit CV: 6.101265172372747
old quarantined CV:       6.093587739803292
strictness cost:         +0.007677432569455 ft
```

The small score change is important: it shows that nearly all of the original
gain remains after the material fold-boundary issue is removed.

This document uses **OOF** precisely. It does not use “private-safe” and “OOF”
as synonyms.

---

## 1. Canonical protocol

All learned validation predictions use the fixed well-level split:

```text
protocol/geo_kmeans_5fold.csv
SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
```

The split contains 773 wells:

```text
fold0 154 wells
fold1 155 wells
fold2 155 wells
fold3 155 wells
fold4 154 wells
```

No row-wise random split is used. A well belongs to exactly one fold and all
unknown-tail rows from that well remain together.

The prediction target is drift from the last visible TVT value:

```text
target(row) = true_TVT(row) - last_visible_TVT(well)
```

Validation scoring covers only the unknown future tail.

---

## 2. Meaning of the OOF labels in this document

### Strict target-OOF

For a validation well in outer fold `k`, the model or learned target-dependent
component producing its prediction was fitted without target labels from fold
`k`.

### Outer-safe preprocessing

The validation feature was generated without donors or fitted preprocessing
labels from fold `k`. Training rows may still use preprocessing fitted on the
outer-training cohort. This is valid for evaluating the outer validation fold,
but it is not necessarily inner-OOF for every outer-training row.

### Double-held nested feature

For outer model `k`, a training row in inner fold `j` uses a side model fitted
after excluding both `k` and `j`. This is stronger than ordinary outer-safe
preprocessing and prevents a base prediction feature from being in-sample on
the D-model training row.

### Fold-independent

The component has no cross-well learned target parameters. OOF is not the
right concept, but the component can still be private-safe.

### Deployment-only

Parameters fitted on all OOF rows for test inference. They are valid deployment
parameters but their in-sample score must not be reported as CV.

---

## 3. End-to-end architecture

```text
Canonical Geo5
  |
  +-- full249 base features and five LightGBM folds
  |
  +-- FG2 formation marker and formation-consistency evidence
  |
  +-- strict UPF9/UPF10, complete outer fold removed from structural cloud
  |
  +-- A2 four-path consensus/physics sidecar
  |     full249 nested path
  |     final Geo5 WARP path
  |     HMM path
  |     nested STRIDE path
  |
  +-- strict nested M2 path and 19 M2 cross features
  |
  +-- 354-dimensional D LightGBM, five outer folds
  |
  +-- five final arms
        D / GSN ensemble / WARP / HMM / M2
          -> row-wise Winsor, kappa 1.25
          -> outer-crossfit nonnegative simplex weights
          -> outer-crossfit odd cubic
          -> formal CV 6.101265172
```

---

## 4. OOF status by component

| Component | Used as | OOF status | Evidence / limitation |
|---|---|---|---|
| Canonical Geo5 CSV | split definition | Not a prediction | Fixed hash; 773 unique wells |
| full249 validation predictions | base path / base model | **Strict target-OOF** | Fold-k model trains on wells outside k |
| full249 fold features | 249 D inputs | **Outer-safe** | Fold-specific feature construction; validation targets attached only after feature build |
| full249 early stopping | checkpoint selection | **Standard held-fold early stopping** | Outer validation labels select best iteration; not a nested model-selection estimate |
| FG2 marker/surface features | 26 D inputs | **Outer-safe preprocessing** | Fold-k validation wells excluded from fitted marker/surface models |
| FG2 features on D training rows | 26 D inputs | Not double-held | Preprocessor may be in-sample for outer-training rows; it does not use hidden test truth |
| strict UPF9 physical paths | 9 physical dimensions | **Strict outer-safe** | Complete held outer fold excluded from structural donor cloud; overlap asserted zero |
| UPF10 full249 comparator | 10th UPF dimension | **Nested target-safe** | Uses outer-specific nested full249 comparator |
| WARP standalone OOF | final arm and A2 path | **Strict target-OOF** | Fold-k 100-epoch Geo5 checkpoint replay; fold cache membership verified |
| A2 full249 path on training rows | D feature | **Double-held nested** | Outer k and row fold j excluded |
| A2 WARP path on training rows | D feature | **Double-held nested** | Existing outer5 x inner4 WARP blocks retained |
| A2 outer-validation WARP | D feature | **Strict target-OOF** | Replaced from final Geo5 checkpoint replay |
| A2 STRIDE path | D feature | **Nested** | Uses pre-existing nested STRIDE matrix and provenance |
| HMM | A2 path and final arm | **Fold-independent** | Non-learned per-well forward/backward inference; copied into Geo5 suite |
| M2 foldout arm | final arm | **Strict target-OOF** | Validation fold excluded from donor/fallback fit |
| M2 path on D training rows | D feature | **Double-held nested** | Excludes union of outer k and inner row fold j |
| 354-dimensional D validation prediction | final arm | **Strict target-OOF** | Fold-k D model excludes fold-k training labels |
| D early stopping | checkpoint selection | **Standard held-fold early stopping** | Fold-k labels select the LightGBM iteration |
| GSN v3.51 OOF replay | GSN field | **Fold-checkpoint OOF replay verified** | Every row uses fold-k checkpoint and membership is verified |
| GSN v3.51 checkpoint training history | provenance | **Incomplete source provenance** | Source RAR has no training logs; logs are not fabricated |
| GSN v3.1 OOF replay | GSN field | **Fold-checkpoint OOF replay verified** | Local checkpoints used by OOF and new Kernel are hash-identified |
| v3.1 + v3.51 map ensemble | final GSN arm | **Strict OOF prediction protocol** | Average SDF/seg fields from fold-k checkpoints before decode |
| row Winsor | final postprocess | Target-free | Uses only the five predictions on the same row |
| held-fold blend weights | formal OOF | **Strict meta-OOF** | For held k, weights fit only on folds other than k |
| held-fold cubic | formal OOF | **Strict meta-OOF** | Cubic fit only on folds other than k |
| fullfit weights and cubic | Kernel parameters | **Deployment-only, not OOF** | Fitted on all OOF rows; 6.020896 is diagnostic only |
| Kaggle test predictions | submission | Not OOF | Private-safe inference from training priors and visible test inputs |

### Bottom line

The formal `6.101265` final prediction is strict target-OOF at the arm level and
strict meta-OOF at the blending/calibration level. The main remaining protocol
qualification is standard held-fold early stopping for full249 and D, rather
than a second nested split for iteration selection. GSN checkpoint replay is
verified, but the original v3.51 training logs were not supplied by the source
archive, so checkpoint training provenance cannot be reconstructed beyond the
manifest, hashes, code, fold naming, and successful OOF membership replay.

---

## 5. full249 base

### Source

```text
code/full249_source/public_xgb_train19_source.py
code/full249_source/feature_columns.json
code/cv/rebuild_full249_geo_kmeans_fold_oof.py
```

The base contains 249 engineered features spanning trajectory, physical PF,
formation geometry, GR matching, local shape, and confidence/mode evidence.

For outer fold `k`:

1. construct a pseudo competition root containing only outer-training wells;
2. fit train-derived imputers and structural objects on that root;
3. construct train and validation feature frames with the same feature code;
4. attach official validation targets only after feature construction;
5. train LightGBM on outer-training wells;
6. predict the complete unknown tails of fold-k wells.

The script fingerprints the fold CSV, source file, feature list, and well lists
before allowing cache reuse.

### OOF judgment

Validation predictions are target-OOF. Feature construction is outer-safe.
Best-iteration selection uses the held outer fold, which is normal LightGBM CV
practice but should not be confused with nested hyperparameter evaluation.

---

## 6. FG2 formation evidence

### Source

```text
code/cv/formcoord_standalone_geo5.py
code/cv/full249_fg1_fold0.py
code/cv/full249_fg234_fold0.py
```

FG2 adds 26 dimensions:

```text
11 marker/thickness dimensions
15 formation consistency dimensions
```

The marker branch estimates ordered formation transition levels in typewell
space. The consistency branch compares those levels with spatial formation
surfaces and derives gap, dispersion, maximum deviation, and thickness-residual
features.

### OOF judgment

For an outer validation well, the fitted marker/surface objects exclude its
complete outer fold. This is outer-safe. These preprocessing models are not
double-held for every D training row, so FG2 is not described as nested OOF.

---

## 7. Strict UPF9/UPF10

### Source

```text
code/cv/build_upf10_strict_geo5_20260729.py
code/upf_fg2_deploy/pf_torch_motion_prior_exact.py
code/upf_fg2_deploy/upf_online_legacy.py
```

Four exact physical-path families are run:

```text
struct_hybrid_revert
struct_hybrid_softobs055_revert
struct_hybrid_softobs060_rate075_revert
struct_hybrid_softobs060_rate075_starttight_revert
```

Their prior masses are normalized from:

```text
1/6, 1/6, 1/3, 1/3
```

For outer fold `k`, all formation-surface donors in fold `k` are removed before
building any cKDTree. The same fold-excluded physical cloud is used to generate
features for outer-training and outer-validation rows.

The ten outputs are:

```text
upf_path_d
upf_level_d
upf_level_vs_full249_base
upf_level_vs_pf_ancc
upf_mode_std
upf_mode_range
upf_entropy
upf_top_prob
upf_top2_gap_ft
upf_neartie_10_25
```

Every `OUTER{k}_METADATA.json` records donor counts, zero held overlap, row
count, sidecar hash, family-path hash, and runtime.

### Why the rebuild mattered

Against the old UPF sidecar, outer0 changed on every row. The ten-feature RMS
difference was `2.0095`, and mode-range/top2-gap changed by about `3.8 ft` RMS.
This was the material strictness correction in the former CV6.09 chain.

### OOF judgment

UPF does not learn the final TVT target. It is nevertheless treated as
fold-sensitive preprocessing because formation surfaces from validation wells
can carry local structural information. Complete outer-fold donor exclusion
makes it strict outer-safe.

---

## 8. Final Geo5 WARP

### Source

```text
code/warp/train_exp204/
code/warp/train_exp207/
code/warp/deploy_warp.py
code/cv/replay_final_warp_geo5_checkpoints_20260729.py
```

WARP is a typewell-aware 1D U2Net that predicts incremental TVT drift along the
unknown horizontal sequence and integrates increments from the visible anchor.

The promoted checkpoints are the existing final 100-epoch canonical Geo5 raw
checkpoints, not the rejected fresh 30-epoch run.

Checkpoint-driven replay result:

| Fold | RMSE |
|---:|---:|
| 0 | 11.068968 |
| 1 | 10.586392 |
| 2 | 10.194746 |
| 3 | 11.316930 |
| 4 | 10.919095 |
| pooled | 10.824098 |

For every fold, normalization is recomputed from folds other than the held
fold. The replay script loads the checkpoint, predicts held wells, and packs
the exact same state and normalization into the deployment bundle.

### OOF judgment

Strict target-OOF. The cache fold assignment is checked against the canonical
CSV for all 773 wells. Four folds replay bit-identically; fold3 differs from
its historical training OOF by at most `0.0009766 ft` due to GPU floating-point
replay.

---

## 9. A2 consensus and physics sidecar

### Source

```text
code/cv/build_full249_a2_nested_paths_geo5_20260724.py
code/cv/build_full249_a2_nested_warp_geo5_20260724.py
code/cv/build_full249_a2_nested_stride_weights_geo5_20260724.py
code/cv/assemble_a2_warp_paths_strict_geo5_20260729.py
code/cv/train_full249_whs_a2_nested_geo5_20260724.py
```

A2 consumes four path estimates:

```text
full249 / WARP / HMM / STRIDE
```

It creates 49 path, consensus, physics-rate, U-rate, roughness, and rolling
disagreement dimensions.

For outer model `k`:

```text
outer validation row in k:
  use ordinary fold-k OOF path

outer training row in inner fold j:
  use path fitted after excluding outer k and inner j
```

The strict assembler preserves the existing double-held WARP blocks for D
training rows and replaces exactly the outer-validation blocks with the final
Geo5 checkpoint replay OOF.

### OOF judgment

The learned full249/WARP/STRIDE path features are nested for D training rows and
strict OOF for D validation rows. HMM is fold-independent. This is one of the
strongest OOF parts of the pipeline.

---

## 10. M2 structural arm

### Source

```text
code/cv/build_m2_nested_geo5_20260729.py
code/d_deploy/m2_arm.py
```

M2 estimates a structural path from geometry, distance bins, local dip
orientation, position decay, and a fitted fallback direction.

The builder creates:

```text
standard foldout:
  validation fold k excludes k

nested D sidecar:
  outer-k training row in inner j excludes union(k, j)
```

Ten unordered fold-pair fits cover all ordered outer/inner combinations.

### OOF judgment

Strict target-OOF as a final arm and double-held nested as a D training feature.

---

## 11. GSN v3.1 + v3.51

### Source

```text
code/gsn/v31/code/
code/gsn/v351/code/
code/cv/gsn_v31_honest_oof_20260726.py
code/cv/gsn_v351_honest_oof_geo5_20260728.py
code/cv/gsn_v31_v351_map_ensemble_oof_geo5_20260728.py
code/cv/audit_existing_gsn_v351_geo5_provenance_20260729.py
```

Both models predict SDF and segmentation fields over a TVT-by-horizontal grid.
The ensemble averages v3.1 and v3.51 SDF/seg fields before decoding; it does not
average already-decoded TVT paths.

The promoted dual decoder combines Viterbi-0.05 and smoothed argmin evidence.

```text
v3.51 dual CV:           7.865915706
v3.1+v3.51 ensemble CV: 7.447391892
```

### OOF judgment

Every OOF row is aligned to its canonical fold and is predicted only with the
matching fold checkpoint. The prediction protocol is strict OOF.

The original v3.51 RAR does **not** include epoch logs. It includes code, best
checkpoints, README, and a hash manifest. Other local GSN logs have different
checkpoint hashes. The package therefore records the missing-log status instead
of attributing unrelated logs.

This is a provenance limitation, not evidence of target leakage. It means an
auditor can verify checkpoint identity and OOF replay membership, but cannot
reconstruct the original epoch-by-epoch training history from the supplied
archive.

---

## 12. The 354-dimensional D model

### Source

```text
code/cv/train_fg2_nupf_a2_m2_onefold_20260729.py
code/cv/train_full249_fg2_nestedupf_a2_onefold.py
```

Feature count:

```text
249 full249
 26 FG2
 10 strict UPF10
 49 nested A2
 20 nested M2 path/cross
---
354 total
```

M2 cross features include signed and absolute differences against full249,
WARP, HMM, STRIDE, UPF, WHS consensus, and all-path consensus, plus a 35% M2
blend and five-path dispersion.

Strict direct results:

| Fold | RMSE | Best iteration |
|---:|---:|---:|
| 0 | 7.282399 | 586 |
| 1 | 6.617106 | 186 |
| 2 | 6.251048 | 131 |
| 3 | 7.182419 | 734 |
| 4 | 7.462652 | 113 |
| pooled | 6.971474 | - |

All five model files contain exactly 354 unique feature names in identical
order.

### OOF judgment

Fold-k D is trained without target rows from k. Its validation prediction is
strict target-OOF. Early stopping uses fold-k targets to choose an iteration;
therefore the result follows standard held-fold early stopping rather than a
fully nested checkpoint-selection protocol.

---

## 13. Five-arm postprocessing

### Source

```text
code/cv/cv62_m2_bc_postprocess_geo5_20260729.py
reproduce_strict_final_oof.py
```

The five raw arms are:

```text
D strict / GSN ensemble / WARP / HMM / M2
```

### 13.1 Target-free row Winsor

For one row, let `a` contain the five arm predictions:

```text
median = median(a)
spread = population_std(a)
lower  = median - 1.25 * spread
upper  = median + 1.25 * spread
clipped_arm = clip(arm, lower, upper)
```

This uses no target values.

### 13.2 Held-fold weight fit

For held fold `k`, nonnegative weights constrained to sum to one are fitted on
the other four folds. Multiple starts include a residual-covariance convex
solution, the prior weight vector, and uniform weights.

### 13.3 Held-fold odd cubic

After obtaining the weighted drift `v`, fit without intercept:

```text
prediction = c1*v + c2*v*abs(v) + c3*v^3
```

The coefficients for held fold `k` are fitted only on the other four folds.

### Formal result

| Held fold | RMSE |
|---:|---:|
| 0 | 6.600098 |
| 1 | 5.786202 |
| 2 | 5.186450 |
| 3 | 6.480480 |
| 4 | 6.355660 |
| pooled | **6.101265** |

This layer is strict meta-OOF.

### Deployment-only parameters

The Kernel uses parameters fitted on all OOF rows:

```text
D       0.35798565297971185
GSN     0.43485449930185543
WARP    0.06620431900277728
HMM     0.024765765087449307
M2      0.11618976362820620

cubic:
  1.0801892081380233
 -0.001947516977184056
  0.00010013663482112436
```

The same-row fullfit diagnostic is `6.020895960`. It is not OOF and must never
replace `6.101265172` in experiment reporting.

---

## 14. Reproduce the final CV without retraining

Install:

```bash
python -m pip install numpy scipy pandas pyarrow lightgbm
```

Run from the package root:

```bash
python reproduce_strict_final_oof.py
```

Expected terminal result:

```text
formal_outer_crossfit_cv = 6.101265172372747
cv_abs_delta = 0.0
expected_oof_max_abs_delta <= 1e-5
```

The package contains frozen row-aligned arrays:

```text
frozen_oof/canonical_compact.npz
frozen_oof/d_strict_oof.npy
frozen_oof/gsn_ensemble_oof.npy
frozen_oof/warp_final_geo5_oof.npy
frozen_oof/hmm_oof.npy
frozen_oof/m2_foldout_oof.npy
frozen_oof/expected_strict_outer_oof.npy
```

These arrays reproduce the final statistical layer exactly. They do not replace
the training-code audit.

---

## 15. Full rebuild order

Paths in the original scripts default to `/root/rogii`. When installing under
a different root, update the `ROOT` constants or preserve the same layout.

### Stage A: full249

```bash
python code/cv/rebuild_full249_geo_kmeans_fold_oof.py --help
```

Required external inputs include the competition train directory, official
truth cache, the fixed fold CSV, and the original full249 source listed in
`ASSET_MANIFEST.json`.

### Stage B: nested base paths

```bash
python code/cv/build_full249_a2_nested_paths_geo5_20260724.py
python code/cv/build_full249_a2_nested_warp_geo5_20260724.py
python code/cv/build_full249_a2_nested_stride_weights_geo5_20260724.py
```

### Stage C: strict UPF

Run one outer process per GPU:

```bash
python code/cv/build_upf10_strict_geo5_20260729.py --outer 0
python code/cv/build_upf10_strict_geo5_20260729.py --outer 1
python code/cv/build_upf10_strict_geo5_20260729.py --outer 2
python code/cv/build_upf10_strict_geo5_20260729.py --outer 3
python code/cv/build_upf10_strict_geo5_20260729.py --outer 4
python code/cv/build_upf10_strict_geo5_20260729.py --assemble
```

Do not proceed unless all five metadata files report zero held donor overlap.

### Stage D: final WARP replay

```bash
python code/cv/replay_final_warp_geo5_checkpoints_20260729.py --cmd all --gpus 0,1,2,3
```

This reuses existing final checkpoints. Do not retrain WARP merely to reproduce
the strict pipeline.

### Stage E: corrected A2

```bash
python code/cv/assemble_a2_warp_paths_strict_geo5_20260729.py
python code/cv/train_full249_whs_a2_nested_geo5_20260724.py --cmd sidecar --sidecar-jobs 128
```

### Stage F: M2

```bash
python code/cv/build_m2_nested_geo5_20260729.py
```

Reuse the existing strict M2 nested asset when hashes match the manifest.

### Stage G: GSN

```bash
python code/cv/audit_existing_gsn_v351_geo5_provenance_20260729.py
```

Reuse the existing v3.1/v3.51 checkpoints and OOF. Do not retrain them for this
reproduction. The OOF scripts are included to replay predictions if needed.

### Stage H: D five folds

Run folds independently, passing explicit strict roots:

```bash
python code/cv/train_fg2_nupf_a2_m2_onefold_20260729.py \
  --fold 0 \
  --upf-root /path/to/upf10_outer_excluded \
  --a2-root /path/to/a2_sidecar_strict_warp_geo5_v2 \
  --m2-root /path/to/m2_nested \
  --threads 25
```

Repeat for folds 1 through 4.

### Stage I: five-arm outer crossfit

```bash
python code/cv/cv62_m2_bc_postprocess_geo5_20260729.py \
  --variant d \
  --exp-root /path/to/strict_D_root \
  --gsn /path/to/gsn_ensemble_oof.npy \
  --warp /path/to/warp_final_geo5_oof.npy \
  --hmm /path/to/hmm_oof.npy \
  --m2 /path/to/m2_foldout_oof.npy
```

### Stage J: integrity verification

```bash
python code/cv/verify_cv610_strict_rebuild_20260729.py
```

---

## 16. Kaggle deployment

The local Kernel source is:

```text
deployment/kernel/rogii-cv610-strict-d-geo5-v002.py
```

It uses:

```text
final canonical Geo5 WARP checkpoint bundle
local v3.1 checkpoints used by OOF
v3.51 checkpoints whose hashes match local OOF
five strict 354-dimensional D models
strict fullfit weights and cubic from one summary
```

At test time there is no outer held fold. Structural priors may use all training
wells, while test features use only visible horizontal/typewell inputs.

The Kernel must create:

```text
/kaggle/working/submission.csv
```

Package status at creation:

```text
new datasets uploaded: no
new Kernel pushed:     no
LB submission made:    no
```

Kaggle dataset upload and Kernel push are intentionally not performed by this
package builder.

---

## 17. External assets

`ASSET_MANIFEST.json` lists individual external files with paths, sizes, and
SHA256 values; large generated directories are referenced by path without
rehashing every cached parquet shard:

```text
full249 fold features/models
nested full249/WARP/STRIDE path matrices
strict nested M2 matrix
WARP feature cache and five final checkpoints
GSN v3.1 checkpoints
GSN v3.51 checkpoints
```

The raw competition dataset and large feature caches are not embedded in this
code archive. Frozen OOF is embedded so the reported score remains independently
reproducible.

---

## 18. Known limitations and audit conclusions

1. No hidden-test target leakage was found.
2. The former material issue was UPF structural donor leakage across the outer
   Geo5 fold. It is corrected here.
3. The old A2 WARP path was already numerically almost identical to the final
   Geo5 checkpoint replay; the rebuild mainly makes provenance explicit.
4. LightGBM early stopping uses the held fold. A fully nested iteration-selection
   study would be stricter but is not the protocol used for this result.
5. The v3.51 source archive does not include training logs. Checkpoint identity,
   fold OOF replay, and OOF membership are verified; epoch history is unavailable.
6. The fullfit `6.020896` score is not formal CV.
7. No Public-LB overlap override or Public-only hack is present.

---

## 19. Package verification

After extracting the archive:

```bash
sha256sum -c SHA256SUMS
python reproduce_strict_final_oof.py
```

Both commands must pass before using the package as a reproduction source.
