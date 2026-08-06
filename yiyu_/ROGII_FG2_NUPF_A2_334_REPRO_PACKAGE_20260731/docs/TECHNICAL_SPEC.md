# FG2-NUPF-A2 334D — Technical Specification

**Package:** `ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731`  
**Recipe:** `249 (full249) + 26 (FG2) + 10 (nested UPF) + 49 (nested A2) = 334` LightGBM features  
**Protocol:** `geo_kmeans_5fold + future_only_unknown_segment + private_safe`  
**Canonical pooled row RMSE:** **7.071852** (mean per-well RMSE **5.587205**)  
**Fold map SHA256:** `ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da`

This document describes how the FG2-NUPF-A2 **334-dimensional** tabular model is constructed end-to-end: data contracts, nested cross-fitting, feature groups (full249, FG2, UPF, A2 path distillations from full249 / WARP / HMM / STRIDE), training, evaluation, and how to reproduce or deploy from this package.

---

## 1. Purpose and Scope

### 1.1 What this model is

FG2-NUPF-A2 is a **single LightGBM regressor** (one booster per outer geo5 fold) that predicts **TVT drift** on the **unknown / future segment** of each well (`h_ps` onward; eval rows with `md_since = 1..eval_len`).

It is **not** a multi-arm blend. WARP, HMM, and STRIDE enter only as **path sources** that are distilled into the **49 nested A2 sidecar features**. FG2 and UPF are additional feature blocks concatenated with the base 249 tabular columns.

### 1.2 What this package contains

| Included | Not included (listed in `ASSET_MANIFEST.json`) |
|---|---|
| All Python builders / trainers / summarizers needed for 334 | Multi-GB feature matrices (`.npy` / `.parquet`) |
| Feature name lists (249 / 26 / 10 / 49 / 334) | Competition raw CSVs |
| Canonical fold map + SHA256 | Nested path stacks (`*_nested_by_outer.npy`) |
| Frozen fold LightGBM models + OOF vector | A2 / UPF sidecars, WARP checkpoints, GR cache |
| Deploy helper trees (UPF/FG2, A2, WARP train stubs) | Full Xy / imputer caches |

Large tensors remain on the host at the absolute paths recorded in `ASSET_MANIFEST.json` (with SHA256 when the path is a file). Re-running builders regenerates them under `OOF/`.

### 1.3 Canonical experiment root

```text
/root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_20260726/
```

Related nested assets:

```text
/root/rogii/OOF/full249_whs_a2_nested_paths_geo5_20260724/   # path stacks
/root/rogii/OOF/full249_whs_a2_nested_geo5_20260724/         # A2 sidecars + nested-A2 OOF
/root/rogii/OOF/upf10_nested_geo5_20260726/                  # UPF10 sidecars
/root/rogii/OOF/geo_kmeans_5fold.csv                         # official fold map
```

---

## 2. Evaluation Protocol (Hard Rules)

### 2.1 Fold split

- **Only official map:** `/root/rogii/OOF/geo_kmeans_5fold.csv` (`well_id`, `fold`), 773 wells, folds `0..4`.
- Construction (matches teammate `CV_SPLIT_STRATEGY = "geo_kmeans"`): well (X, Y) centroid KMeans (`seed=5`) stratify + `StratifiedGroupKFold` with groups = typewell GR-hash (~752 groups).
- Changing the fold map **requires full retrain / re-push of OOF**. Relabeling old OOF is forbidden.

### 2.2 Scoring segment

- Score **only the unknown / future segment** after `h_ps` (Xy `eval` rows).
- Primary metric: **pooled row-level RMSE** over all scored rows (~3.78M).
- Secondary: unweighted **mean per-well RMSE**.

### 2.3 Private-safe / no leakage

**Allowed at inference (available on test):**

- Known-segment `TVT_input`, trajectory geometry, GR, typewell curves/calibration on the known prefix.
- Models trained on outer-train wells only; val wells never train that fold’s final booster.

**Forbidden:**

- Using unknown-segment true `TVT` / `target` as features, anchors, or decode inputs.
- Using train-only labels such as `true_ps` in submission decode (submission must derive `h_ps` from `TVT_input`).
- Cross-fold peeking of val wells under the same fold map.
- Fitting on all 773 wells and reporting CV on the same wells.

Diagnostic / oracle scripts must be named `diagnostic_*` / `oracle_*` and must not be cited as official CV.

### 2.4 Nested target-OOF (learned paths)

Any feature that depends on a **learned path predictor** (full249 head, WARP, STRIDE distill, A2 path columns, `upf_level_vs_full249_base`) must be **target-OOF**:

- Outer fold `k` validation rows: predictors trained **without** fold `k`.
- Outer-train rows that also need path features: use **inner** heads that hold out both the outer fold and the row’s own fold (`outer5 × inner4`).

HMM is treated as **fold-independent** emission/smoothing on test-visible inputs (see Stage 4); its OOF vector is still consumed only as an A2 path source under the nested assembly rules.

### 2.5 Declared approximation (SOFT)

Nested full249 **inner** heads reuse the corresponding **outer-train** imputer / preprocessing frame instead of refitting unsupervised preprocessing on every double-held split (20 combinations). This does **not** expose held targets, but it is **not** a bit-for-bit fully nested preprocessing rebuild. Official status remains **honest target-OOF** with this SOFT boundary noted in `SUMMARY.json`.

---

## 3. Feature Composition (334)

Exact ordered list: `protocol/fg2_nupf_a2_features_334.json`.

| Block | Dim | Source | Nested? |
|---|---:|---|---|
| full249 | 249 | Public train19 tabular geometry / GR / typewell / TDSC stack | Base features; fold models are outer OOF |
| FG2 | 26 | 11 TopMarker tau/thickness + 15 surface-gap / thickness-residual consistency | Fold-aware markers & surfaces |
| Nested UPF | 10 | 9 deterministic UPF + 1 full249-comparator residual | Only comparator is nested |
| Nested A2 | 49 | Paths + consensus + physics rates + window disagreement | Paths from nested stacks |
| **Total** | **334** | | |

Intermediate variant **FG2_NUPF** = 249 + 26 + 10 = **285** (same training script, without A2 columns).

### 3.1 FG2 (26)

From `protocol/fg2_features_26.json`:

- **11 marker geometry (`FG1`):** `tm_tau_*_d` for ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA; adjacent `tm_thick_*`.
- **15 consistency (`FG234`):** per-formation `tm_surface_gap_*`, gap mean/std/range/maxabs, and `tm_surface_thick_resid_*` between adjacent surfaces.

Rules:

- Validation TopMarker coordinates exclude the held outer fold (marker OOF).
- Training markers use inner-held coordinates.
- Formation surfaces exclude the current training well; validation surfaces use outer-train wells only.

Builders: `code/cv/formcoord_standalone_geo5.py`, `full249_fg1_fold0.py`, `full249_fg234_fold0.py`, `full249_fg2_onefold.py`.

### 3.2 Nested UPF (10)

From `protocol/upf_features_10.json`:

```text
upf_path_d
upf_level_d
upf_level_vs_full249_base          # LEARNED COMPARATOR — nested
upf_level_vs_pf_ancc
upf_mode_std
upf_mode_range
upf_entropy
upf_top_prob
upf_top2_gap_ft
upf_neartie_10_25
```

The nine non-comparator columns are deterministic same-well physical / PF features from test-visible prefix + hidden GR + trajectory + typewell. They are bit-identical to the legacy cache parquet.

`upf_level_vs_full249_base = upf_level_d − mean(full249_path_d)` where the full249 path is taken from the **nested** stack `full249_nested_by_outer.npy` for the active outer fold (val = outer OOF; train = inner double-held).

Builder: `code/cv/build_nested_upf10_geo5.py`  
Strict rebuild helper: `code/cv/build_upf10_strict_geo5_20260729.py`  
Deploy libs: `code/upf_fg2_deploy/`

### 3.3 Nested A2 (49)

From `protocol/a2_features_49.json` / template `protocol/feature_sets.json` key `A2_consensus_physics`.

**A. Raw paths & diffs (10)**

- `path_full249_d`, `path_warp_d`, `path_hmm_d`, `path_stride_d`
- `path_{warp,hmm,stride}_minus_full249` and absolute variants

**B. Consensus (13)**

- WHS (warp/hmm/stride) and all-four mean/median/std/range
- Residuals vs full249; pairwise warp−hmm / warp−stride / hmm−stride
- Sign-positive count and sign agreement

**C. Physics rates (12)**

- Per path (`full249`, `warp`, `hmm`, `stride`): `phys_*_rate`, `phys_*_u_rate`, `phys_*_u_rough`

**D. Window disagreement (14)**

- Windows 101 / 301 / 801: disagree mean/max; WHS−full249 mean/std

Path stacks feeding A2:

| Path | Nested tensor | Builder notes |
|---|---|---|
| full249 | `full249_nested_by_outer.npy` | Outer5×inner4 LightGBM heads on 249 features |
| WARP | `warp_nested_by_outer.npy` | Nested WARP training / replay (`build_full249_a2_nested_warp_geo5_*`, `replay_final_warp_*`) |
| HMM | `hmm_exp224/oof.npy` (assembled into nested layout) | `run_hmm_h_oof_geo_kmeans.py`, `exact_hmm_smoother_*`, `hmm_h_emission.py` |
| STRIDE | `stride_nested_by_outer.npy` | Nested stride weights + path distill |

Sidecar writer / nested-A2 trainer: `code/cv/train_full249_whs_a2_nested_geo5_20260724.py`  
Deploy: `code/a2_deploy/`, WARP: `code/warp/`

---

## 4. Build Pipeline (Stage Order)

High-level DAG (each stage writes under `/root/rogii/OOF/`):

```text
[0] Competition data + geo_kmeans_5fold.csv
        │
        ▼
[1] full249 geo5 features + outer fold OOF / models
        │
        ├──────────────────────┐
        ▼                      ▼
[2] formcoord + FG2 (26)   [3] HMM OOF (fold-indep.)
        │                      │
        │                      │
        ▼                      ▼
[4] Nested path stacks (outer5×inner4): full249 / WARP / STRIDE (+ HMM assemble)
        │
        ├──────────────────────┐
        ▼                      ▼
[5] A2 49D sidecars/outer   [6] Nested UPF10 sidecars/outer
        │                      │
        └──────────┬───────────┘
                   ▼
[7] Train FG2_NUPF (285) and FG2_NUPF_A2 (334) per outer fold
                   ▼
[8] Summarize pooled OOF → SUMMARY.json
```

### Stage 0 — Inputs

- Competition dataset: `datasets/rogii-wellbore-geology-prediction`
- Fold map: `OOF/geo_kmeans_5fold.csv`
- Row index / canonical frame (see manifest): `Xy.parquet` and/or `canonical_fold_honest_frame.parquet`

### Stage 1 — full249 (249)

- Feature builder / reference: `code/full249_source/public_xgb_train19_source.py`, `code/cv/full249_reference_bundle.py`
- Geo5 rebuild: `code/cv/rebuild_full249_geo_kmeans_fold_oof.py`
- Typical asset root: `OOF/full249_geo5fold_20260723_094041/` (also mirrored under newer geo5 feature roots)
- Output: per-fold feature matrices, imputers, outer OOF `oof.npy`, reference RMSE ~**8.148732**

### Stage 2 — FG2 (26)

1. `formcoord_standalone_geo5.py` → marker OOF CSV  
2. `full249_fg2_onefold.py` (uses FG1 + FG234 helpers) per fold  
3. Optional: `summarize_full249_fg2_geo5.py`  
- Standalone FG2 reference RMSE ~**8.132102**

### Stage 3 — HMM path

- `hmm_h_emission.py`, `run_hmm_h_oof_geo_kmeans.py`, `exact_hmm_smoother_geo5_20260726.py`
- Canonical vector referenced by A2: `OOF/hmm_exp224/oof.npy`

### Stage 4 — Nested path stacks

Primary orchestrator:

```bash
python code/cv/build_full249_a2_nested_paths_geo5_20260724.py \
  --out-dir /root/rogii/OOF/full249_whs_a2_nested_paths_geo5_20260724 \
  --workers 128 --threads-per-job 16
```

Supporting:

- `build_full249_a2_nested_warp_geo5_20260724.py` — nested WARP paths  
- `build_full249_a2_nested_stride_weights_geo5_20260724.py` — STRIDE weights  
- `build_full249_a2_nested_path_distill_geo5_20260724.py` — path distill  
- `assemble_a2_warp_paths_strict_geo5_20260729.py`, `replay_final_warp_geo5_checkpoints_20260729.py` — strict geo5 WARP replay  

Outputs (manifest):

- `full249_nested_by_outer.npy`
- `warp_nested_by_outer.npy`
- `stride_nested_by_outer.npy`

### Stage 5 — Nested A2 sidecars (49)

```bash
python code/cv/train_full249_whs_a2_nested_geo5_20260724.py \
  --cmd all \
  --path-root /root/rogii/OOF/full249_whs_a2_nested_paths_geo5_20260724 \
  --output /root/rogii/OOF/full249_whs_a2_nested_geo5_20260724 \
  --sidecar-jobs 128 --threads-per-fold 32
```

Produces `sidecars/a2_sidecar_outer{k}.npy` and nested-A2-only reference OOF (~**7.317748**).

Deploy cache helper: `build_full249_a2_deploy_caches_20260725.py`.

### Stage 6 — Nested UPF10

```bash
python code/cv/build_nested_upf10_geo5.py \
  --out /root/rogii/OOF/upf10_nested_geo5_20260726 \
  --nested-full249 /root/rogii/OOF/full249_whs_a2_nested_paths_geo5_20260724/full249_nested_by_outer.npy
```

Produces `upf10_sidecar_outer{k}.npy`. Deterministic UPF9 columns come from the legacy parquet listed in the manifest.

### Stage 7 — Final 334 / 285 LightGBM

Per outer fold:

```bash
python code/cv/train_full249_fg2_nestedupf_a2_onefold.py \
  --fold K \
  --upf-root /root/rogii/OOF/upf10_nested_geo5_20260726 \
  --out-root /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO \
  --threads 25
```

Typical LightGBM hyperparameters (established full249 family):

```text
n_estimators=8000, early_stopping=200
learning_rate ≈ 0.03, num_leaves, min_data_in_leaf, feature/bagging fractions
reg_lambda=10.0, objective=RMSE on drift
```

Five folds may run concurrently (e.g. 25 threads each on a 132-core host). GPU is **not** required for this tabular arm.

### Stage 8 — Aggregate

```bash
python code/cv/summarize_full249_fg2_nestedupf_a2_geo5.py \
  --root /root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO
```

Expected canonical numbers if assets match:

| Variant | Pooled RMSE | Mean per-well |
|---|---:|---:|
| FG2_NUPF (285) | 7.704225 | 5.978147 |
| **FG2_NUPF_A2 (334)** | **7.071852** | **5.587205** |

---

## 5. Package Layout

```text
ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/
├── README.md
├── BUILD_ORDER.md
├── ASSET_MANIFEST.json          # absolute paths + SHA256 for large host assets
├── SHA256SUMS                   # digests of files inside this package
├── docs/
│   └── TECHNICAL_SPEC.md        # this document
├── protocol/
│   ├── geo_kmeans_5fold.csv
│   ├── FOLD_SHA256.txt
│   ├── full249_features_249.json
│   ├── fg2_features_26.json
│   ├── upf_features_10.json
│   ├── a2_features_49.json
│   ├── fg2_nupf_a2_features_334.json
│   └── feature_sets.json        # A1–A4 A2 recipe templates
├── code/
│   ├── cv/                      # builders & trainers (see §4)
│   ├── full249_source/          # public 249 feature source + column list
│   ├── upf_fg2_deploy/          # UPF / FG2 deploy & PF helpers
│   ├── a2_deploy/               # A2 sidecar deploy
│   └── warp/                    # deploy_warp.py + exp204/exp207 train trees
├── frozen_models/canonical_334/ # model_fold{0..4}.txt + importances
├── frozen_oof/                  # oof.npy + A2/UPF protocol JSON copies
└── results/                     # handoffs + SUMMARY + per-fold summaries
```

Repackager (host): `/root/rogii/cv/build_fg2_nupf_a2_334_repro_package_20260731.py`

---

## 6. Training Data Contract (Final Booster)

For outer fold `k`, the final FG2_NUPF_A2 model:

1. Loads the **249** feature matrix for train wells (folds ≠ `k`) with the outer-train imputer.
2. Appends **FG2 26** computed under fold-aware marker/surface rules.
3. Appends **UPF 10** from `upf10_sidecar_outer{k}.npy` (aligned to canonical row order).
4. Appends **A2 49** from `a2_sidecar_outer{k}.npy`.
5. Fits LightGBM on **train unknown-segment** targets; early-stops on outer val if configured by the trainer.
6. Predicts outer val unknown-segment drift → writes fold OOF slice + `model_fold{k}.txt`.

Row alignment must match the official 3,783,989-row index used by full249 / nested stacks. Misaligned concat silently corrupts CV.

---

## 7. Inference / Deployment Notes

For test / private LB:

1. Build full249 features from **test-visible** inputs only (same public source).
2. Build FG2 with markers/surfaces fitted on **train** wells only (no test labels).
3. Run UPF9 deterministic features on each test well; set `upf_level_vs_full249_base` using the **fullfit or stacked** full249 path that would be used in production (kernel often uses fullfit — note that **formal CV** used nested OOF paths, so kernel fullfit ≠ formal CV number).
4. Build A2 49 from production path predictors (full249 / WARP / HMM / STRIDE) with the same feature recipes as `a2_deploy`.
5. Average or stack the five fold boosters as in the competition kernel policy.

Deploy asset builders:

- `code/cv/build_fg2_nupf_deploy_assets_20260726.py`
- `code/cv/build_full249_a2_deploy_caches_20260725.py`
- `code/upf_fg2_deploy/fg2_nupf_deploy.py`
- `code/a2_deploy/a2_deploy.py`

---

## 8. Relation to Adjacent Experiments

| Artifact | Relation to 334 |
|---|---|
| Nested A2 only (~7.32) | A2 block alone; 334 adds FG2 + nested UPF on top of 249 |
| FG2_NUPF 285 (~7.70) | Same as 334 without A2 49 |
| Quarantined cached-UPF + A2 (~7.10) | Obsolete; used non-nested full249 comparator |
| Strict CV≈6.10 “D” recipe (354D+) | **334 + nested M2 (20)** plus GSN/WARP/HMM blend arms — different product |
| FGSG428 / ModelB / exp287 | Separate ModelB 411 + SG arms; FG2 may appear as SG features, not this 334 booster |

Do **not** cite physical 54-group or old shared GR-fingerprint folds as official CV for this model.

---

## 9. Integrity Checks

1. Fold CSV SHA256 must equal `protocol/FOLD_SHA256.txt`.
2. `len(protocol/fg2_nupf_a2_features_334.json) == 334` and all names unique.
3. Concat order must be `249 || 26 || 10 || 49`.
4. Compare rebuilt OOF to `frozen_oof/fg2_nupf_a2_334_oof.npy` (SHA256 in `ASSET_MANIFEST` / handoff).
5. Pooled RMSE should match **7.071852** within float noise if all nested assets are the canonical ones.
6. Run `python verify_package.py` from the package root (checks presence of code + protocol + model files).

---

## 10. Compute Guidance (This Host)

- CPU: **132 cores**; prefer `--workers 128` / `n_jobs=128` / `--sidecar-jobs 128` for nested path and sidecar builds; leave a few cores free.
- Final LGB folds: ~25 threads × 5 processes is a proven schedule.
- Default GPU policy for this repo does **not** apply to this LightGBM-only 334 arm; WARP nested training uses GPU when those scripts are run (single-GPU default unless user requests multi-GPU).

---

## 11. References Inside Package

- `results/HANDOFF_20260726_FULL249_FG2_NESTED_UPF_A2_HONEST_OOF.md` — canonical honest-OOF writeup  
- `results/HANDOFF_20260729_CV610_STRICT_GEO5_REBUILD.md` — strict D / nested hygiene (superset context)  
- `results/canonical_334_SUMMARY.json` — machine-readable metrics  
- `ASSET_MANIFEST.json` — host paths for tensors not shipped in the tarball  

---

## 12. Quick Reproduce (Assuming Host Assets Exist)

```bash
PKG=/root/rogii/OOF/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731
PY=/root/rogii/.venv_gbdt/bin/python   # or project GBDT venv

# Nested UPF (needs nested full249 stack already on disk)
$PY $PKG/code/cv/build_nested_upf10_geo5.py \
  --out /root/rogii/OOF/upf10_nested_geo5_REPRO

# Final 334
OUT=/root/rogii/OOF/full249_fg2_nestedupf_a2_geo5_REPRO
mkdir -p $OUT/logs
seq 0 4 | xargs -P 5 -I{} bash -c \
  '$PY '"$PKG"'/code/cv/train_full249_fg2_nestedupf_a2_onefold.py \
     --fold "$1" --upf-root /root/rogii/OOF/upf10_nested_geo5_REPRO \
     --out-root '"$OUT"' > '"$OUT"'/logs/fold"$1".log 2>&1' _ {}

$PY $PKG/code/cv/summarize_full249_fg2_nestedupf_a2_geo5.py --root $OUT
```

Cold-start from competition CSVs alone requires Stages 1–5 first (full249, FG2, HMM, nested paths, A2 sidecars); see `BUILD_ORDER.md`.
