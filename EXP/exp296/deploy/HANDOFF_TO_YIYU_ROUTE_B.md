# HANDOFF — Adding our arms to your CV6.10 kernel (2026-08-04)

**To:** yiyu
**From:** takatoshi (exp296 / exp297)
**Status:** All numbers below are measured on **your** canonical Geo5 frame and **your** fold map.
No action needed from us beyond shipping 1–2 Kaggle datasets.

---

## 0. Why this handoff

We found that **C354 (`FG2_NUPF_A2_M2`) is the single arm we did not have**, and that adding it to our
blends is worth a lot (our 5-arm 6.3134 → **6.0731**, our 6-arm 6.0744 → **5.9947**).

But C354 inference needs your whole stack (full249+A2+stride / FG2+UPF / your WARP / M2), and two of the
required Kaggle datasets are marked `LOCAL_STAGED_NOT_UPLOADED` in your
`results/DEPLOYMENT_STAGING.json`. **You already have a working 1338-line kernel that computes all of it.**

So the cheaper direction is the reverse: **add our arms to your kernel**, not your stack to ours.

### Protocol used for every number here (identical to yours)

```text
protocol : geo_kmeans_5fold + future_only_unknown_segment + private_safe
fold map : geo_kmeans_5fold.csv   SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
frame    : your frozen_oof/canonical_compact.npz  (3,783,989 rows / 773 wells)
post     : row-wise Winsor(κ=1.25) → held-fold non-negative weights summing to 1 → odd cubic
           (held-fold crossfit; identical implementation to your D postprocess)
gate     : flat persistence 15.9099 reproduced; your CV6.10 D reproduced to 6.101265
```

---

## 1. What we have that you do not

| Arm | Ours | Standalone | ρ(resid) vs your nearest | Verdict |
|---|---|---:|---|---|
| **TabM** | BatchEnsemble MLP (Gorishniy et al. ICLR2025), 421 features, seed 42/43 × 5 fold = 10 models | **6.7058** | vs C354 **0.833** | ★new axis |
| **M2 (exp233)** | local-linear path-integral, pure geometry, **no GR**, fitted on the fly from train wells (no weights) | **9.3354** | vs your `m2_nested` **0.944** (yours 9.8692) | ★strictly better version of an arm you already have |
| ModelB441 | LGBM stack, 441 cols | 6.4906 | vs C354 0.846 | not worth it (see §3) |
| CNN-SDF `avg_argmin` | v3.1+v3.51 map-average → **argmin** decode | 7.5081 | vs your `gsn dual` **0.994** | not worth it (see §3) |

Conversely, of your five arms, **only C354 is new to us** — your `hmm` is identical to ours (ρ 1.000),
your `gsn dual` is our CNN-SDF with a different decode (ρ 0.994), and your `m2_nested` is a weaker
version of our M2 (ρ 0.944, 9.87 vs 9.34).

---

## 2. ★Recommended change to your kernel

### Tier 2 (recommended) — add **TabM** and **M2(exp233)**, drop `m2_nested`

```text
arms  = [C354, gsn_ensemble, warp, hmm, TabM(ours), M2_exp233(ours)]      # m2_nested removed
CV    = 6.0003      (vs your CV6.10 6.101265,  Δ = −0.1010)
well-level paired bootstrap vs CV6.10 : CI90 [−0.169, −0.035],  P(improve) = 0.997
```

Full-fit deployment parameters (do **not** round):

```python
# order: [c354, gsn_ensemble, warp, hmm, tabm, m2_exp233]
BLEND_W     = (0.222719, 0.350173, 0.043360, 0.014022, 0.205332, 0.164394)
BLEND_CUBIC = (1.0997706536152356, -0.002139543764426348, 9.853317455674907e-05)
# same shape as your D: drift = CUBIC applied to (W @ winsorized_arm_matrix)
```

### Tier 1 (cheapest, ~30 min of work) — add **M2(exp233)** only, drop `m2_nested`

```text
arms = [C354, gsn_ensemble, warp, hmm, M2_exp233(ours)]
CV   = 6.0504      (Δ = −0.0508 vs CV6.10),  CI90 [−0.086, −0.017], P(improve) = 0.995
```
```python
# order: [c354, gsn_ensemble, warp, hmm, m2_exp233]
BLEND_W     = (0.337125, 0.431267, 0.056563, 0.026025, 0.149020)
BLEND_CUBIC = (1.080137726241328, -0.0017232794218745952, 9.260755379304216e-05)
```

This is a **pure swap of your `m2_nested` for our M2** plus re-fitting the weights. Our M2 carries no
trained weights — it fits its field and κ from the 773 train wells at submission time (~40 s).

---

## 3. What we checked and do **not** recommend

| Change | CV | vs Tier 2 | Why not |
|---|---:|---:|---|
| Tier 2 + our CNN-SDF **alongside** your GSN | 6.0163 | **+0.016 worse** | ρ 0.994 — pure redundancy, it only dilutes the weights |
| Tier 2 with GSN **replaced** by our CNN-SDF `avg_argmin` | 6.0073 | **+0.007 worse** | your `dual` decode is fine; **do not change your decode** |
| Tier 2 + our ModelB441 | 5.9944 | −0.006 | below our measured MDE (0.0132). Costs a 441-feature pipeline + 40 MB for nothing |
| Tier 2 keeping `m2_nested` as a 7th arm | 6.0082 | +0.008 | its weight goes to **0.000** once our M2 is present |

★ Notably **Tier 2 (6.0003) is statistically indistinguishable from our own best config**
(our 7-arm engine with C354 = 5.9947; Δ 0.0056 < MDE 0.0132). So there is no reason to port your
stack into ours — your kernel plus two arms reaches the same place.

---

## 4. What we will ship you

| # | Kaggle dataset | Size | Needed for | Contents |
|---|---|---:|---|---|
| 1 | `rogii-exp283-m2lib` | small | **Tier 1 & 2** | `m2_arm.py` + `build_cross_features.py`. API: fit on train wells → predict per well. No weights. |
| 2 | `rogii-exp292-tabm` | 101 MB | Tier 2 | 10 TabM checkpoints (seed 42/43 × 5 fold) + per-fold quantile-transform state |
| 3 | `rogii-exp276-geo-assets` | — | Tier 2 | feature builder for the 421 columns TabM consumes (411 v5na + UPF10) |
| 4 | `rogii-cnn-sdf-v31` / `v351` | — | Tier 2 | needed only to build the 43 SDF **feature** columns inside the 421. You already have equivalent GSN v3.1 / v3.51 datasets — reuse yours if the checkpoints match. |

**Tier 2 caveat:** TabM's input is our 421-column feature matrix, so adopting it means running our
feature builder (#3, plus #4 for its 43 SDF columns) inside your kernel. UPF10 you already build.
If that is too much, **Tier 1 alone is already −0.05 for almost no work.**

---

## 5. Two things worth knowing

1. **Your `m2_nested` should be retired.** In every configuration where our M2(exp233) is present,
   `m2_nested` takes weight **0.000**. Ours is better standalone (9.3354 vs 9.8692) and they are
   ρ 0.944 correlated.
2. **C354 does not subsume M2** even though it carries 20 M2-derived columns (gain share 25%).
   Adding M2 as a linear arm on top of C354 still buys −0.05 to −0.07. GBDT-mediated exposure is much
   weaker per unit than linear-layer exposure — we measured the same asymmetry in our exp285/exp293.

## 6. Open question — public LB

All of the above is 773 CV. We have measured, repeatedly, that CV gains concentrated on the hardest
wells do **not** transfer to public LB (our exp279 / exp283 / exp285 / exp293 all showed 0 % or negative
transfer). Tier 2's gain is likewise concentrated in the hardest quintile. Our current public best is
**5.789** and we are treating these configurations as **private-selection candidates (773 CV basis)**,
not as public pushes. If you have a public LB anchor for C354 alone, that would let us forecast the
blend's LB directly via our gap model.

---

## 7. Alternative ask — just send us the weights, and we run C354 ourselves

We re-checked what your kernel actually requires at startup. **All deploy code and all feature
definitions are already in the repro package you sent us** (`a2_deploy.py`, `fg2_nupf_deploy.py`,
`fg2_nupf_a2_m2_deploy.py`, `m2_arm.py`, `stride_deploy.py`, `deploy_warp.py`, `upf_torch_deploy.py`,
and every `*_features.json`). **The only thing missing is trained weights / fitted state.**

If you send the files below (~100–300 MB total, as a Kaggle dataset or any file transfer), we can do
feature generation and inference on our side and keep the submission in our own notebook. No retraining
needed on either side.

| From asset | Files we need |
|---|---|
| `rogii-full249-a2-geo5-deploy-assets-v001` | `full249_models/model_fold{0..4}.txt`<br>`a2_models/model_fold{0..4}.txt`<br>`imputers/imputers_fold{0..4}.joblib`<br>`stride_models/fold{0..4}.txt` + `stride_surface_index.npz` |
| `rogii-fg2-nupf-geo5-deploy-assets-v001` | `marker_models/marker_fold{0..4}.txt` + `median_tau_fold{0..4}.npy`<br>`surface_models/surface_fold{0..4}.npz` |
| `rogii-cv610-strict-d-geo5-assets-v002` | `fg2_nupf_a2_m2_models/model_fold{0..4}.txt` (21.7 MB, sha256 `b968c471…`, `8b6fb854…`, `92ddaf56…`, `b821ce58…`, `2adc73b9…`) |
| `rogii-warp-geo5-final-v002` | `warp_raw_bundle.pt` (sha256 `a1831ea7869c6c522eeee3675246bfb65e450b0da71b19f79bbfaa398731b58c`) |

We do **not** need: `folds/train_wells_fold{k}.json` (we can regenerate from `geo_kmeans_5fold.csv`),
the UPF torch side (no weights — we already ran your PF on Kaggle T4 in exp289), or your `m2_arm`
weights (it fits at inference time).

Either ask works for us — §2 (you add our two arms) is less work overall, §7 (you send weights) keeps
the submission on our side. Whichever is easier for you.
