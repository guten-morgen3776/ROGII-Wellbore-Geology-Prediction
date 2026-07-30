# exp287 — ModelB as an *arm*, not the final product

**773-well honest CV = 6.4932  |  public LB = 5.822** (team best as of 2026-07-30)

This bundle contains everything needed to reproduce the submission on Kaggle, except the
competition data itself.

---

## 1. What changed, in one sentence

Our previous best (`exp276 geo_v5na`, a 411-column LightGBM stack, CV 6.7735 / **LB 5.939**) used its
ModelB output **directly** as the prediction. exp287 keeps that model **byte-for-byte unchanged** and
instead treats it as **one arm out of four**, convex-blended with WARP, HMM and a CNN-SDF arm.

| | exp276 geo_v5na | **exp287** | Δ |
|---|---:|---:|---:|
| 773-well honest CV (geo_kmeans 5-fold) | 6.7735 | **6.4932** | **−0.2803** |
| public LB (~52 wells) | 5.939 | **5.822** | **−0.117** |
| gap (LB − CV) | −0.834 | −0.671 | +0.163 |

Transfer rate ΔLB/ΔCV = **42%**. That number matters: every previous CV win we measured transferred at
**0%** (exp280 AutoML, exp285 SDF source swap) or even **−100%** (exp283, sign flip). This is the first
axis where CV gains actually showed up on the public LB.

CV improved on **all 5 folds** with the same sign (−0.17 … −0.43), and the biggest gains were on the
hardest folds (fold3 −0.433, fold2 −0.326).

---

## 2. Architecture

```
full249 (5-fold mean)
  → WARP (e207 bundle ensemble)
  → CNN-SDF                       ← one forward pass, TWO outputs (see §3)
  → HMM (exp224, non-learned)
  → exp249 anchor = 0.60·full249 + 0.20·WARP + 0.20·HMM
  → sg / member / warp_sg / hmm_sg / sdf_sg path sidecars
  → cross features (63)
  → ModelB geo_v5na  (411 features, LightGBM, 5 folds)      ← UNCHANGED from exp276
  ─────────────────────────────────────────────────────────
  → 4-arm convex blend:
        row-wise Winsor (kappa = 1.25)
        non-negative simplex weights
        odd cubic calibration
  → submission.csv
```

### Blend coefficients (frozen; fitted on all OOF rows)

```
weights   ModelB 0.44881313 | WARP 0.09198749 | HMM 0.09155900 | SDF_arm 0.36764039   (sum = 1.0)
winsor    per row: clip(arm, median ± 1.25 · std)      # target-free
cubic     drift = 1.10231043·v − 0.00595908·v|v| + 0.00013105·v³
```

All reported CV numbers use **held-fold cross-fitting**: for held fold `k`, the weights and the cubic
coefficients are fitted on the other four folds only (strict meta-OOF). The frozen coefficients above
are the full-OOF fit used for inference — the in-sample value of that fit is 6.4091 and **must not be
quoted as CV**.

### Arm ablation (P3 post-processing, ModelB/WARP/HMM held fixed)

| arms | CV |
|---|---:|
| ModelB alone | 6.7735 |
| ModelB + SDF | 6.5223 |
| ModelB + SDF + WARP | 6.5242 (+0.002 — WARP alone contributes **nothing**) |
| ModelB + SDF + HMM | 6.4862 (−0.036) |
| **ModelB + SDF + WARP + HMM** | **6.4788** (fused SDF) / **6.4932** (argmin_sg SDF, this submission) |

HMM is the arm that pays; WARP only helps once HMM is present (−0.007). Consistent with exp277:
WARP specialises in small displacements, HMM in large ones, and pooled RMSE is driven by the
large-displacement tail.

---

## 3. The one structural difference from the exp276 notebook

CNN-SDF is run **once** but decoded **twice**, producing two different arrays:

| output | how it is built | standalone CV | used for |
|---|---|---:|---|
| `sdf_base_d` | **v3.1 only**, 5-fold field mean → argmin | 8.083 | ModelB's 43 SDF **features** — identical values to exp276 |
| `sdf_arm_d` | **v3.1 + v3.51**, 10-model field mean → argmin → savgol(101,3) on the future segment | **7.490** | the **blend arm** |

Because the feature path is untouched, ModelB's 411 features are bit-identical to exp276 and its
trained models are reused as-is.

**v3.51 is required.** The name `avg_argmin_sg` combines two independent axes — `avg` = the two-version
map average (this is where v3.51 enters), `argmin_sg` = the decode. The version average is worth
**−0.141** in the blend; savgol is worth about a tenth of that. Dropping v3.51 puts you back at 6.622.

**Known improvement, not in this submission:** dropping savgol is *better*. `avg_argmin` scores
**6.4808** vs `avg_argmin_sg` 6.4932 — the smoothed arm is better standalone (7.4904 < 7.5081) but
**worse in the blend** (+0.0124, ~7× the seed sd of 0.0017), because smoothing removes exactly the
decorrelated variance the blend was using. savgol(101,3) is also a hyperparameter that was selected on
the 773-well OOF, whereas plain argmin has no free knob. **If you rebuild this, drop savgol.**
See `source/sdf_version_ablation.json`.

---

## 4. Datasets to upload

Upload each directory under `kaggle_datasets/` as a Kaggle dataset **using exactly the name of that
directory**. The notebook's path cell expects these absolute paths:

| # | Dataset name | Kaggle path the notebook reads | Size | Notes |
|---|---|---|---:|---|
| 1 | *(competition data)* | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | — | not in this bundle |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | 231 MB | same dataset exp276 used for LB 5.939 |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | 315 MB | `code/` **and** `weights/` are both used |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | 314 MB | only `weights/` is used; `code/` comes from #3 |

Note the nesting for #3 and #4: the dataset root must contain a `kaggle_infer_v3.1` /
`kaggle_infer_v3.51` folder, which is how they are laid out here. Upload the *contents* of
`kaggle_datasets/rogii-cnn-sdf-v31/`, not the folder itself.

Inside dataset #2:

```
full249/          canonical full249 deploy (well-fold 5 models + feature list + source)
memberpath/       sg / member online libs + selectors
warp/             deploy_warp.py + warp_raw_bundle.pt  (WARP variant e207)
cross/            build_cross_features.py (with_sdf variant)
modelb_geo_v5na/  features.json (411) + model_fold{1-5}.txt   ← the ModelB used here
modelb_geo_v5/    not used by exp287 (kept so the dataset matches the uploaded one)
```

---

## 5. How to run

1. Create a new Kaggle notebook, import `submission_exp287_argmin_sg_p3.ipynb`.
2. Attach the competition data plus datasets #2–#4.
3. **Accelerator: GPU (T4)**. Internet off.
4. Run all. Output is `/kaggle/working/submission.csv` plus `submission_summary.json`.

Smoke test: set `ROGII_MAX_TEST_WELLS=N` to process only the first N wells.

The notebook has exactly four cells: an attachment table (markdown), a **single path-configuration
cell**, the engine, and `main()`. All paths live in that one config cell — if a dataset name differs on
your side, that is the only place to edit. Each path is existence-checked and the cell asserts before
any compute starts.

CNN-SDF now runs 10 models instead of 5, so that stage takes roughly twice as long as in the exp276
notebook (a few minutes). GPU memory is released after the SDF stage and before HMM, which uses
numba.cuda — do not reorder those two.

### Log lines worth checking

```
[cfg] ...                       all 12 paths must print OK (otherwise the assert fires)
[sdf] folds=5+5                 both bundles loaded
[sdf:feat_v31_argmin]           persistence fallback rate should be low
[sdf:arm_avg_argmin_sg]         same
[sdf] feat vs arm: corr=... rms_diff=...      must be non-zero
[blend] w={...} kappa=1.25 cubic=(...)
[blend]   per-arm clip_rate     OOF reference: modelb 0.071 / warp 0.554 / hmm 0.276 / sdf 0.148
[sanity] rows=... wells=...
```

If it stops with `[sdf] feat と arm が同一` ("feat and arm are identical"), the v3.51 weights are
resolving to the same files as v3.1 — i.e. dataset #4 is attached wrong.

---

## 6. Files in this bundle

```
README.md                                  this file
submission_exp287_argmin_sg_p3.ipynb       ★ the submission notebook
source/infer_exp287.py                     inference engine (embedded in the notebook)
source/build_nb.py                         notebook generator + 12 pre-flight checks
source/verify_blend.py                     re-applies the frozen coefficients to the OOF arms
                                           and diffs them against exp287_blend_results.json
source/exp287_blend_results.json           full grid: 3 SDF variants x 4 post-processing levels,
                                           per-fold RMSE, held-fold weights, seed sd, bootstrap
source/sdf_version_ablation.json           SDF version axis x savgol ablation (see §3)
kaggle_datasets/                           the three datasets from §4
SHA256SUMS                                 checksums for everything above
```

If you edit `source/infer_exp287.py`, regenerate the notebook with
`python source/build_nb.py` (it re-runs the pre-flight checks) and re-run
`python source/verify_blend.py` (needs numpy/scipy and the OOF arrays from our repo, not torch).

---

## 7. Caveats

- **public LB is one draw of ~52 wells**; ±0.09 noise is normal. −0.117 is only modestly outside that,
  so treat it as a real but not decisive improvement. Our selection criterion stays the 773-well
  honest CV as the proxy for private.
- The blend recipe was chosen after evaluating several combinations on the same 5 folds, so the usual
  human-level selection optimism applies to the *difference* between nearby recipes.
- Arms come from the canonical deploy assets (full249 on well folds, WARP e207), while ModelB was
  trained on geo_kmeans folds. At inference there are no folds and every arm is a 5-fold ensemble, so
  this mismatch averages out; it is the same configuration that produced LB 5.939.
- WARP carries weight 0.092 but contributes almost nothing on its own — do not read the weight as
  importance.
