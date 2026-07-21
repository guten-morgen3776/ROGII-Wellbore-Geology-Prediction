# Technical Documentation: Online Memberpath Runtime & ModelB-v2 WARP-SG Assets

**Pack:** `rogii_memberpath_modelb_v2_assets_pack_20260718`  
**Competition:** `rogii-wellbore-geology-prediction`  
**Kaggle owner:** `yiyu0716`  
**Date:** 2026-07-18

This pack bundles two complementary Kaggle datasets used by the ModelB-v2 online
submission stack (including WARP35 loose pair-gate / Scheme2 kernels):

| Component | Kaggle slug | Role |
|---|---|---|
| A | `yiyu0716/rogii-online-common-memberpath-assets-v001` | Online **sidecar feature runtime** (code + selectors) |
| B | `yiyu0716/rogii-modelb-v2-warpsg-assets-v001` | Final **ModelB-v2 LightGBM weights** (329 features) |

They are designed to be used **together**, but they are not interchangeable:

```text
full249 (+ optional WARP)
        │
        ▼
[A] memberpath runtime  ──►  sg_path / member_path / warp_sg features
        │
        ▼
[B] ModelB-v2 folds     ──►  challenger drift prediction
        │
        ▼
pair-gate / Scheme2 vs protected anchor (e.g. WARP35)
```

---

## 1. Asset A — `rogii-online-common-memberpath-assets-v001`

### 1.1 Purpose

Provide a **private-safe online harness** that, at test time, rebuilds the same
family of path features that were used when training ModelB-v2:

- **sg_path** features (segmented / cluster-selected structural paths)
- **member_path** posterior features (multi-temperature member selector paths)
- supporting candidate-pool generation and selector models

This dataset is primarily a **runtime library + selector weight** package, not the
final ModelB-v2 predictor.

### 1.2 Local / remote locations

| Location | Path / slug |
|---|---|
| Local source | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/` |
| Pack copy | `assets/rogii-online-common-memberpath-assets-v001/` |
| Kaggle dataset | `yiyu0716/rogii-online-common-memberpath-assets-v001` |

Approximate size: **~93 MB** (24 files in this pack inventory).

### 1.3 Recipe & reported local metrics

From `manifest.json`:

- **Recipe:** `public_train19_sgpath_online_common_memberpath_runtime_v001`
- **Feature layout (historical member final model):** 249 base + 17 sg_path + 29 member_path ≈ **295** columns
- **Reported local CV (member final LGB, fold0 pooled):** RMSE **6.699**, level **4.861**, swing **4.610**

Notes from the manifest:

- sg_path semantics preserve the older **strong-base** online construction path;
  do not silently swap in cheapbase / level-E bases without retraining.
- member_path semantics use the live-v2 candidate pool, sg cluster selector
  `tab_score`, the online-common member LGB selector, and segmented posterior
  paths for temperatures `mtw ∈ {0, 0.25, 0.5, 1, 2, 4}` (best path typically `mtw4`).

### 1.4 Contents (what each major file does)

#### Online Python libraries (imported by kernels)

| File | Role |
|---|---|
| `sg_path_online_lib.py` | Builds sg_path candidate pools, cluster tables, selector scoring, segmented posterior paths; produces `sg_*` feature columns for a chosen `base_source` column (e.g. `public_lgb_base_d` or `warp_base_d`). |
| `member_path_online_lib.py` | Builds member posterior path features on top of the sg candidate machinery (`memb_*` columns, multi-temperature paths). Entry used by kernels: `build_sg_and_member_path_features(...)`. |
| `live_v2_candidate_generator.py` | Shared live-v2 candidate / surface helpers consumed by the path libs. |
| `strong_base_online_lib.py` | Strong-base helper used by older sg_path semantics. |
| `rawpfmean_strong_base_kernel.py` | Helper kernel/module referenced by strong-base online construction. |
| `public_xgb_train19_source.py` | Snapshot of the public-train19 feature builder (often also provided by the full249 base asset; kept here for harness completeness). |

#### Selector models (weights)

| File / directory | Role |
|---|---|
| `member_selector_online_common_lgb.txt` | Single LightGBM booster used as the **online-common member selector**. |
| `sg_selector_lgb/lgb_selector.txt` | LightGBM sg cluster / path selector. |
| `sg_selector_models/et.joblib` | ExtraTrees (joblib) companion selector artifact. |
| `final_lgb_member_folds/fold{1..5}.txt` | Optional 5-fold **member-final** LGB models (295 features). Useful for member-direct routes / debugging; **ModelB-v2 warpsg does not replace these**—ModelB-v2 is a separate 329-feature head in Asset B. |

#### Schemas & metadata

| File | Role |
|---|---|
| `feature_columns.json` | Column list for the 295-feature member-final model. |
| `member_selector_feature_columns.json` | Columns consumed by the member selector. |
| `selector_feature_columns.json` | Columns consumed by sg selector scoring. |
| `final_feature_groups.json` | Feature-group bookkeeping for the member-final model. |
| `feature_importances.csv` | Importances for the member-final model. |
| `final_summary.csv` / `summary.csv` | Per-fold / pooled CV summaries. |
| `manifest.json` | Canonical recipe, feature counts, feature-env flags, semantics notes. |
| `metadata.json` / `dataset-metadata.json` | Packaging / Kaggle dataset metadata. |

### 1.5 How kernels use Asset A

Typical online call pattern (as in ModelB-v2 pairgate / Scheme2 kernels):

1. Build public tabular features and predict **full249** drift into `public_lgb_base_d`.
2. (Optional) Predict WARP drift into `warp_base_d`.
3. Call:
   - `build_sg_and_member_path_features(df, data_root, asset_root, base_source="public_lgb_base_d")`
   - `build_sg_path_features(df, data_root, asset_root, base_source="warp_base_d")` then prefix `warp_`
4. Concatenate the returned sidecar frames onto the working dataframe.

**Important:** the `base_source` column is the structural anchor for path decoding.
Changing it (full249 → exp249, etc.) changes the sidecar geometry and requires a
model trained against that same semantics (e.g. ModelB-v3), not Asset B as-is.

### 1.6 Dependencies / co-assets usually required

Asset A alone is not a full submission. Online kernels also need:

- Competition data: `rogii-wellbore-geology-prediction`
- Base tabular models: `yiyu0716/rogii-public-train19-lgb5fold-assets` (full249)
- WARP deploy bundle when WARP / WARP35 is used: `yiyu0716/rogii-warp-arm-v001`
- Final challenger head: Asset B (ModelB-v2) or a later ModelB-v3 package

---

## 2. Asset B — `rogii-modelb-v2-warpsg-assets-v001`

### 2.1 Purpose

Provide the **final ModelB-v2 residual / drift LightGBM ensemble** used as the
**challenger** in WARP35 loose pair-gate (P00) and related Scheme2 stacks.

Training recipe (from `manifest.json`):

```text
modelb_v2_full249_sgmember_warpsg_rel_v001
```

Feature stack (329 columns):

- **249** public-train19 base features
- **17** sg_path features (full249-anchored sidecars)
- **29** member_path features (full249-anchored sidecars)
- **17** WARP-anchored sg_path features (`warp_*`)
- **17** cross-source features (disagreement / blends between full249, sg, member, WARP sg, etc.)

### 2.2 Local / remote locations

| Location | Path / slug |
|---|---|
| Local source folder | `/root/rogii/datasets_upload/rogii-modelb-v2-full249-sgmember-warpsg-assets-v001/` |
| Pack copy (Kaggle slug name) | `assets/rogii-modelb-v2-warpsg-assets-v001/` |
| Kaggle dataset slug | `yiyu0716/rogii-modelb-v2-warpsg-assets-v001` |

**Naming note:** the local upload directory historically used a longer name
(`...-full249-sgmember-warpsg-...`), but `dataset-metadata.json` publishes the
shorter Kaggle id `rogii-modelb-v2-warpsg-assets-v001`. This pack uses the Kaggle
slug as the directory name for clarity.

Approximate size: **~90 MB** (11 files in this pack inventory).

### 2.3 Reported local metrics

From `final_summary.csv` / `manifest.json` (OOF / replay pooled):

| Metric | Value |
|---|---:|
| RMSE | **6.414543** |
| Level residual | 4.556536 |
| Swing residual | 4.514901 |
| Features | 329 |

Per-fold RMSE (same file): 5.829 / 6.220 / 6.043 / 6.544 / 7.330.

### 2.4 Contents

| File / directory | Role |
|---|---|
| `final_lgb_modelb_v2_warpsg_rel_folds/fold{1..5}.txt` | Five LightGBM boosters. Online inference averages the five fold predictions. |
| `feature_columns.json` | Exact 329-column schema / order expected by the boosters. |
| `feature_importances.csv` | Feature importance audit. |
| `final_summary.csv` | Per-fold and pooled training / OOF summary. |
| `local_training_metadata.json` | Training run pointers and bookkeeping. |
| `manifest.json` | Recipe, CV numbers, required co-assets, anchor policy. |
| `dataset-metadata.json` | Kaggle dataset id/title. |

### 2.5 Anchor policy (critical for correct online use)

From `manifest.json`:

> Train uses OOF full249 and OOF WARP anchors. Test must use **full249 5-fold mean**
> plus the **deployed WARP path** before generating sidecars.

Also required online:

- base asset: `yiyu0716/rogii-public-train19-lgb5fold-assets`
- memberpath runtime: Asset A
- WARP deploy asset (or equivalent): `yiyu0716/rogii-warp-arm-v001` (`deploy_warp.py` + `warp_raw_bundle.pt`)
- WARP-anchored sg_path sidecars must be generated online (not shipped as static arrays in this package)

**Do not** feed ModelB-v2 with exp249-anchored sidecars and expect the published
6.41 CV semantics. That path belongs to ModelB-v3 assets, not Asset B.

### 2.6 How kernels use Asset B

1. Ensure the working frame contains every name in `feature_columns.json`.
2. Load `final_lgb_modelb_v2_warpsg_rel_folds/fold*.txt`.
3. Average the five booster predictions → ModelB-v2 drift.
4. Gate against a protected anchor, e.g.:
   - loose pair-gate: `α=1.0`, `cap=12`, `margin=0`, `gap=0` with anchor `WARP35 = 0.65*full249 + 0.35*WARP`
   - or strict Scheme2 multi-candidate pool with the same ModelB-v2 challenger

Asset B does **not** include gate logic; gating lives in the kernel.

---

## 3. Relationship between A and B

| Question | Answer |
|---|---|
| Can A run alone? | Only as a feature/runtime harness (or member-direct 295 model). Not the ModelB-v2 warpsg head. |
| Can B run alone? | No. It needs online features produced with Asset A (+ full249 + WARP). |
| Who owns feature construction? | **A** |
| Who owns the final 329-dim LGB head? | **B** |
| Shared concept | Both assume private-safe test inputs: visible columns, full hidden GR, known-heel calibration only where legally available. |

Minimal combined online graph for ModelB-v2 WARP35 pairgate:

```text
public-train19 LGB  → full249_d
warp-arm            → warp_d
memberpath (A)      → sg/member from full249_d
memberpath (A)      → warp_sg from warp_d
cross features      → disagreement / blend columns
ModelB-v2 (B)       → challenger_d
WARP35              → 0.65*full249_d + 0.35*warp_d
pair-gate           → final drift
```

---

## 4. Pack layout

```text
rogii_memberpath_modelb_v2_assets_pack_20260718/
  README.md
  TECHNICAL_DOCUMENTATION.md          ← this file
  PACK_MANIFEST.json                  ← file inventory + sha256
  assets/
    rogii-online-common-memberpath-assets-v001/
      ... (runtime libs, selectors, member folds, schemas)
    rogii-modelb-v2-warpsg-assets-v001/
      ... (ModelB-v2 5-fold boosters + schemas)
```

Zip archive (sibling of the directory):

```text
/root/rogii/packages/rogii_memberpath_modelb_v2_assets_pack_20260718.zip
```

`PACK_MANIFEST.json` lists every packaged file with byte size and SHA-256 for
integrity checks after extraction.

---

## 5. Integrity & reproduction checklist

1. Extract the zip and confirm both asset directories exist under `assets/`.
2. Verify `PACK_MANIFEST.json` hashes if transferring across machines.
3. On Kaggle, attach both dataset slugs (or upload these folders as datasets with
   the same ids if recreating).
4. For ModelB-v2 online parity:
   - `public_lgb_base_d` must be full249 (not exp249)
   - WARP sg sidecars must be present with the `warp_` prefix
   - feature missing-count against Asset B `feature_columns.json` must be 0
5. Do not mix Asset B weights with ModelB-v3 / exp249 sidecar semantics.

---

## 6. References (workspace)

- Memberpath local source: `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/`
- ModelB-v2 local source: `/root/rogii/datasets_upload/rogii-modelb-v2-full249-sgmember-warpsg-assets-v001/`
- Example consumer kernel: `/root/rogii/code/kaggle_kernel_rogii-modelb-v2-pairgate-warp35-v001/`
- ModelB-v2 training script: `/root/rogii/cv/public_train19_sgpath_member_warp_modelb_v2.py`
- Flow writeup: `/root/rogii/FULL249_ANCHOR_SGPATH_MEMBER_MODELB_FLOW_20260716.md`
