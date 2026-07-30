# full249-A2 Technical Guide

**Package:** `ROGII_FULL249_A2_CODE_20260724`  
**Date:** 2026-07-24  
**Protocol:** `geo_kmeans_5fold + future_only_unknown_segment + private_safe`  
**Fold map:** `metadata/geo_kmeans_5fold.csv`  
**SHA256(fold map):** `ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da`

This package documents and ships the **code path** used to build **full249-A2**: a LightGBM model that stacks the canonical **249-feature full249** frame with a **49-feature WHS consensus / physics sidecar** derived from WARP, HMM, and STRIDE-U drift paths.

It is a **code + schema + protocol** package. It does **not** include large OOF arrays (multi-GB sidecar / feature caches) or trained LightGBM fold weights. Those remain under the original experiment roots listed in §8.

---

## 1. Motivation

The four baseline arms (full249, WARP, HMM, GSN) and later STRIDE-U already provide strong standalone or blend scores. full249-A2 asks a different question:

> Can LightGBM **learn to reconcile** tabular full249 features with **label-free structural evidence** from WARP / HMM / STRIDE paths (consensus, rates, multiscale disagreement), instead of only convex-blending raw arm drifts?

 empirically, yes on hard wells — but with a clear Q1–Q3 tax and a validation quarantine (see §6).

---

## 2. Headline results (canonical geo5, future-only drift RMSE)

| Model | Overall RMSE | Notes |
|---|---:|---|
| full249 | 8.148732 | Honest fold-OOF tabular baseline |
| **full249-A2** | **7.298638** | Δ −0.850 vs full249; **QUARANTINED** stacked-OOF |
| full249 + GSN (fixed diagnostic weights) | 7.046076 | `0.482375·full249 + 0.517625·GSN` |
| A2 + GSN (same fixed weights) | 6.705756 | Diagnostic only |
| **A2 + GSN (fold weight-crossfit)** | **6.683424** | Formal blend CV; inherits A2 quarantine |

Five-fold A2 RMSE: `8.041693 / 6.884764 / 6.465918 / 7.610048 / 7.409393` (improves all 5 folds vs full249).

Crossfit mean weights: **`0.596343·A2 + 0.403657·GSN`**.

Full JSON: `metadata/SUMMARY_a2.json`, `metadata/SUMMARY_a2_gsn_blend.json`.

---

## 3. Method overview

```text
                    ┌──────────────────────────────┐
   train CSVs  ──►  │ WARP / HMM / STRIDE-U decode │ ──► path drifts (ft)
                    └──────────────────────────────┘
                                      │
                                      ▼
                    ┌──────────────────────────────┐
  path drifts  ──►  │ A2 sidecar builder (49 feats)│ ──► cons_* / phys_* / win_*
  + MD,Z,GR,TVT_in  └──────────────────────────────┘
                                      │
   fold-honest                        ▼
   full249 249 feats ──────► concat 298 feats ──► LightGBM (per geo5 fold)
                                      │
                                      ▼
                                 A2 OOF drift
                                      │
                         optional convex blend with GSN
```

**Important:** GSN is **never** used as an A2 *training feature*. It only appears in a downstream two-arm blend.

---

## 4. Feature construction (the 49 A2 features)

Source of truth: `metadata/a2_features.json` (also the `A2_consensus_physics` list in `metadata/feature_sets.json`).

Builder: `cv/full249_whs_augmented_fold0_20260724.py` → `build_one()` / `build_sidecar()`.

### 4.1 Inputs (private-safe)

For each well’s **unknown segment** (`TVT_input` missing; eval rows after `h_ps`):

| Input | Role |
|---|---|
| `MD`, `Z`, `GR` | Geometry / log on unknown rows |
| Known-segment `TVT_input` | Last known TVT anchor only |
| Typewell `TVT`,`GR` | Calibration of GR emission (known segment only) |
| Drift paths | `full249`, `WARP`, `HMM`, `STRIDE-U projected` OOF drifts |

No hidden horizontal true `TVT` / `target` is read when building features.

### 4.2 Feature groups (49 total)

1. **Raw paths & vs-full249 (10)**  
   `path_{full249,warp,hmm,stride}_d`, signed and absolute differences vs full249.

2. **Consensus (15)**  
   WHS = {WARP, HMM, STRIDE}. Means / medians / std / range for WHS and for all-four; WHS/all minus full249; pairwise arm deltas; sign agreement counts.

3. **Physical rates (12)**  
   For each arm: `d(path)/dMD`, residual vs drilled rate `−dZ/dMD`, and roughness `|d(u_rate)/dMD|·120`.

4. **Multiscale disagreement windows (12)**  
   Rolling mean/max of path std and of `(WHS_median − full249)` over windows `{101, 301, 801}` rows.

Screening variants A1–A4 also build GR-replay and SG-confidence features (`feature_sets.json`), but **promoted A2 uses only `A2_consensus_physics` (49)**.

### 4.3 Alignment

Sidecar rows are written on the **canonical fold-honest frame** order (`canonical_fold_honest_frame.parquet`). Training joins each fold’s `Xy_train` / `Xy_val` IDs into that frame via indexer positions.

---

## 5. Training recipe

Script: `cv/train_full249_whs_a2_geo5_20260724.py`

| Item | Value |
|---|---|
| Base features | 249 from `full249_geo5fold_current/features.json` |
| Sidecar | 49 A2 names |
| Total | 298 |
| Objective | LightGBM regression (RMSE) on **drift** target |
| LR / leaves / min_data | 0.02 / 127 / 80 |
| Bagging / feature frac | 0.8 / 0.6 |
| L1 / L2 | 1.0 / 10.0 |
| max_bin | 256 |
| Rounds / early stop | 8000 / 200 |
| Seed | `43 + fold` |
| Parallelism | up to 4 folds × 32 threads (≤ 128 cores) |

Per fold:

1. Load fold-honest `Xy_train.parquet` / `Xy_val.parquet` (249 cols + id/well/target).  
2. Map IDs → sidecar rows; concat `[base | A2]`.  
3. Train with early stopping on the held fold.  
4. Save `models/model_fold{k}.txt` and fold OOF shard.  
5. Assemble full `oof.npy` on the canonical frame.

Dominant gain features (see `reference/importance_mean.csv`):  
`cons_all_median`, `cons_all_mean`, `path_full249_d`, `cons_whs_mean`, sign agreement, WHS median, HMM path.

---

## 6. Validation honesty (quarantine)

Feature **semantics** are private-safe (test/PB can rebuild the same quantities without hidden TVT).

The reported **7.298638** is nevertheless a **standard stacked-OOF** score, **not** a fully nested `outer5 × inner4` estimate:

- On outer-train wells, base arm OOF paths used inside the sidecar were **not** rebuilt from an inner 4-fold stack local to that outer fold.
- Therefore A2 (and any blend that consumes A2 OOF) is labeled **QUARANTINED** in `rogii-exp.md` (#24 / #25).
- Do **not** describe 7.298638 as an end-to-end leakage-free promotion CV.

Failure shape (diagnostic buckets by full249 well difficulty): A2 helps **Q5 hard wells**, hurts **Q1–Q3**. See `reference/baseline_error_buckets.csv` and the handoff in `docs/`.

---

## 7. Downstream A2 + GSN blend

Script: `cv/blend_full249_a2_gsn_crossfit_geo5_20260724.py`  
Helpers: `cv/a2_package_utils.py`

Convex blend without intercept:

```text
pred = w · A2 + (1 − w) · GSN,   w ∈ [0, 1]
```

- **Fixed full-OOF fit** of `w` → diagnostic only (`6.650055`).  
- **Formal CV:** for each held fold `f`, fit `w` on folds `≠ f`, apply on fold `f` → **6.683424**.

This weight layer is honest conditional on the (quarantined) A2 OOF input.

---

## 8. External assets required to re-run (not in this zip)

| Asset | Typical path on the original machine |
|---|---|
| Fold map | `OOF/geo_kmeans_5fold.csv` (also copied into `metadata/`) |
| full249 fold features | `OOF/full249_geo5fold_current/features/fold_{k}/Xy_{train,val}.parquet` |
| Canonical frame | `OOF/sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet` |
| Arm drifts | `OOF/OOF_exp265/{full249,warp,hmm,gsn}_d.npy` |
| STRIDE-U projected / raw / U-beam | `OOF/stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/...` and `u_beam_oof.npy` |
| Built sidecar (≈2.6 GB) | `OOF/full249_whs_augmented_fold0_20260724/whs_sidecar.npy` |
| Trained A2 models / OOF | `OOF/full249_whs_a2_geo5_20260724/` |
| Truth / wells / folds (repro) | `experiments/repro_1086/{truth,wells,folds}.npy` |
| Train CSVs | `datasets/rogii-wellbore-geology-prediction/train/` |

Scripts hard-code `/root/rogii` paths; retarget `ROOT` / `OOF` if relocating.

---

## 9. How to reproduce (on a machine that has the assets)

```bash
# 1) Build / refresh the WHS sidecar (writes whs_sidecar.npy + feature_sets.json)
python cv/full249_whs_augmented_fold0_20260724.py --threads 128

# 2) Train A2 on all five geo_kmeans folds
python cv/train_full249_whs_a2_geo5_20260724.py \
  --parallel-folds 4 --threads-per-fold 32

# 3) Optional: A2 × GSN weight-crossfit blend
python cv/blend_full249_a2_gsn_crossfit_geo5_20260724.py
```

Expected A2 overall RMSE: **7.298638** (within floating noise).  
Expected crossfit blend: **6.683424**.

---

## 10. Online / test inference (not packaged as a Kaggle kernel)

From `metadata/INFER_PROTOCOL.json`:

1. For each fold `k`, rebuild the **249** test features with that fold’s train-well imputers.  
2. Run full-training WARP / HMM / STRIDE inference on the test well (no train-only OOF sidecar file).  
3. Build the same **49** A2 features online from those paths + known-segment calibration.  
4. Score with `model_fold{k}.txt`; average the five fold predictions.  
5. Optionally convex-blend with GSN using production weights (prefer crossfit mean ≈ `0.596 / 0.404`, or refit on train-only if regenerating).

Do **not** ship `whs_sidecar.npy` as a test asset.

---

## 11. Package layout

```text
ROGII_FULL249_A2_CODE_20260724/
  TECHNICAL.md                 ← this document
  README.md                    ← short pointer
  MANIFEST.txt
  SHA256SUMS
  cv/
    full249_whs_augmented_fold0_20260724.py   # sidecar + fold0 screen
    train_full249_whs_a2_geo5_20260724.py     # 5-fold A2 train
    blend_full249_a2_gsn_crossfit_geo5_20260724.py
    a2_package_utils.py
  metadata/
    a2_features.json, base_features.json, features.json
    feature_sets.json, sidecar_features.json
    geo_kmeans_5fold.csv
    PROTOCOL.json, INFER_PROTOCOL.json
    SUMMARY_a2.json, SUMMARY_a2_gsn_blend.json
  reference/
    importance_mean.csv
    baseline_error_buckets.csv
  docs/
    HANDOFF_20260724_FULL249_WHS_A2_GEO5_COMPLETE.md
    HANDOFF_20260724_FULL249_A2_5ARM_BLEND_SCAN.md
```

---

## 12. Recommended next steps (from the original handoff)

1. Gate or shrink `A2 − full249` with same-well pseudo-cutoff reliability; protect Q1–Q3.  
2. If gated gains hold, rebuild with true **`outer5 × inner4`** nested stacks before any LB claim.  
3. Only then package a Kaggle kernel with online path rebuild + fold ensemble.

---

## 13. Citation keys (local experiment log)

| Key | Overall | Status |
|---|---:|---|
| `rogii-exp.md` #24 full249-A2 | 7.298638 | QUARANTINED |
| `rogii-exp.md` #25 A2 + GSN crossfit | 6.683424 | inherits #24 quarantine |
