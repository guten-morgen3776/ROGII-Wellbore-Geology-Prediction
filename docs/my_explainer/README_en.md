# Method Overview (for the team) — Multi-arm Blend & PF Speedup

This is an overview of my (aoki) pipeline for ROGII - Wellbore Geology Prediction.
Built around the 3 experiments near my best CV/LB (**exp226 / exp234 / exp236**), it covers
(1) each arm and its CV/LB, (2) the CV strategy, (3) the blend method and ratio tuning, and then
summarizes the **massive PF (particle filter) speedup** with its CV/LB change vs. the base and inference times.

> **Terminology (prerequisites)**
> - **honest 773 CV**: OOF-predict the 773 training wells with a typewell-fold split, then pool all eval points into one RMSE. **Identical to the official aggregation (pooled RMSE over all prediction points).** Sanity-checked every run against `persistence pooled = 15.9099`.
> - **public LB**: pooled RMSE over a **fixed 52 wells (26%)** of the 200 test wells. private = the remaining 148 wells.
> - **projection**: a post-process that robust-fits the prediction to a low-order polynomial in the "geometry-residual `dU` space along the formation" (exp094, deg4 / raw_w0.30). No training needed.
> - **persistence**: the baseline that simply carries the PS-point TVT forward (CV 15.91).

---

## The big picture (one screen)

The skeleton of the method is: **convex-blend arms with different underlying principles
(PF / CB / CNN / WARP / HMM / geo / persistence), while verifying their decorrelation on the honest 773 CV.**

- Final results:
  - **private headliner = `exp234_balanced` (honest CV 7.1774)**
  - **best public = `exp236` (public LB 6.775 = team best)**
- Every decision rests on the **2-axis model (exp175)**:
  - `honest CV = the private expectation` (148 wells, the primary judgment metric)
  - `public LB = a separate fact about a fixed 52 wells` (moves with favorable-draw exposure; never used as the absolute final-selection metric)

---

# Part I: The Multi-arm Blend

## 1. The arms and their CV/LB

Because each arm rests on a **different principle**, their residuals are weakly correlated, so a convex blend
cancels errors. The table below shows **standalone** values.

| arm | method summary | honest CV | standalone LB | LB−CV | role in the blend |
|---|---|---:|---:|---:|---|
| **PF** (exp219) | decorrelated PF: selector_decorr + cseg anchor + gate + UK rescue for collapsed wells (4 PFs = base/stiff/combined/cseg) | 9.352 | 8.098 | −1.25 | workhorse + heavy-tail (divergent-well) rescue |
| **CB** (exp218 / exp234 `m23add`) | CatBoost + geometry-drift features (`exp195_d` together with `m2_d`/`m3_d`) | 8.225 → **8.113** | 8.011 | −0.21 | strongest standalone, stable core |
| **CNN** (exp176) | U2Net (refined-31 features, 5-stage, input likpf = exp160 canonical PF) | 9.259 | 9.107 | −0.15 | model-class diversity |
| **WARP** (exp207) | GR warp (`dz/dmd` integrator; geometry × GR synergy; absolute level unused) | 11.309 | 9.422 | −1.89 | strong decorrelation, public-favorable |
| **HMM** (exp224) | exact 2nd-order forward-backward smoother (GPU numba.cuda) | 11.050 | 8.604 | −2.44 | decorrelation, most public-favorable |
| **geo** (exp233 M3) | public NB v2 geometry arm (local-linear drift field) | 9.358 | 10.359 | **+1.00** | private-only (carries a public penalty) |
| **persistence** | carry the PS-point TVT forward | 15.910 | 15.883 | −0.03 | de-shrink correction via a negative weight |

### Arm-by-arm explanation

The 7 arms fall into **4 families by principle**: **in-well trackers (PF/HMM/WARP), machine-learning
(CB/CNN), spatial interpolation (geo), and baseline (persistence)**. The more different the family, the less
their residuals correlate, and the more they help the blend.

#### PF (particle filter, exp219) — workhorse
- **Core idea**: sequential Monte Carlo. State = `(TVT position, dip-rate)`. Each particle propagates the TVT
  trajectory via "mom = 0.998 persistence + process noise", scores each point's well GR by **its match to the
  typewell (vertical reference well) GR** → weight & systematic resample. Ensemble of **128 seeds × 500 particles**.
  It tracks the property "TVT is nearly constant along the formation in the eval zone" via GR pattern matching.
- **Weakness**: a raw PF **diverges on some wells (seeds run away)** — a heavy tail where the worst 5% of wells
  account for 51% of the SSE. And **adding seeds/particles saturates** (exp181: CV unchanged from 128→512 seeds),
  because the bottleneck is the structural wall of "per-well level offset", not Monte-Carlo resolution.

##### ★ PF variants — the lineup for decorrelation
The key to fighting divergence is *not* averaging the same PF. **PF-internal variants share a residual-correlation
floor of 0.88** (exp203, a shared nugget is the wall), so mixing them saturates. Instead we build **variants that
each carry error in a slightly different direction** and cancel divergent wells via a decorrelated blend.

| variant | definition (delta from base) | pooled CV |
|---|---|---:|
| **base** | canonical PF (mom 0.998 / pn 1.0 / scale 5 / typewell reference / 128 seed × 500 particles) | 10.72 |
| **stiff** | process noise scaled uniformly by **×0.7** (tightens the spread) | 11.08 |
| **combined** | likelihood reference swapped to a distance-fused ramp of "**self-build × typewell**" (`w = clip(1−d/2400)`) | 10.52 |
| **cseg** | trajectory model changed from per-row momentum to a **piecewise-linear segment SMC** (exp212) | 10.68 |
| **selector** | public sel15-spread3: handles divergence with **scale routing + beam search + persistence-hold** | 10.17 |
| **selector_decorr** | selector's base component replaced by the decorrelated blend `0.65·base + 0.35·stiff` (exp211) | 10.08 |

- **Correlation hierarchy**: PF-internal variants sit at ρ ≈ 0.88 (floor). Against that, **cseg vs stiff is ρ 0.72**,
  **HMM vs PF is 0.58**, and **WARP vs PF is 0.46–0.51** — the further out the method, the stronger the decorrelation.
  So "mix in cseg / HMM / WARP" beats "pile on more PF".

##### ★ The exp219 winner
- **anchor (core of the prediction)** = `0.65·selector_decorr + 0.35·cseg`.
- **gate** = `dis(selector_decorr, combined)` = the disagreement between two PF predictions detects "wells about to collapse" (AUC 0.75).
- **rescue** = **only wells flagged as collapsed get rescued by UK (spatial kriging)** (healthy wells stay pure PF, so UK's public penalty isn't imported).
- **Why it works**: cseg is **not redundant with stiff — it's additive** (matched-control: cseg −0.219 vs stiff −0.027 = **8×**).
  The piecewise-linear segment PF carries error in a different direction than stiff, so mixing it into the anchor is what unlocks the −0.22.
- **CV/LB**: honest 9.35 / LB **8.098** (best LB among PF-family submissions). In the blend it's the workhorse + heavy-tail rescue.

#### HMM (exp224) — in-well tracker family; the strongest decorrelation axis
- **Idea**: a hidden Markov model over state `(TVT position, dip-rate)`. The motion model (mom = 0.998 + GR emission)
  is **identical to PF**, but instead of particle sampling it **marginalizes exactly over a grid** = **"the exact,
  bidirectional (forward-backward) version of PF."**
- **Behavior**: standalone it's 11.04, *worse* than PF base (10.72) — grid marginalization **over-smooths** wells that
  aren't over-determined, blunting PF's sharp localization. But its **residual correlation with PF is only 0.58**, far
  below the PF-internal floor of 0.88 = **the first qualitatively different decorrelation axis in the PF family**. As a
  pure tracker independent of neighbor density it is the most public-favorable (LB−CV −2.44).
- **CV/LB**: honest 11.05 / LB 8.604. Not used standalone; **added to exp226 as a decorrelation arm at α = 0.16**. Fast via GPU numba.cuda.

#### WARP (exp207) ★ my own arm — an incremental integrator that does geometry-conditioned waveform registration
Not a port of a public method — a **self-built decorrelation arm**. I dissected how it works and *why* it works in exp214 / exp239 / exp240 / exp241.

- **Architecture**: a small 1D CNN (**SCA-U2Net, 6 stages, ~410k params** + **typewell cross-attention** + cumsum head).
  Trained per typewell fold, run **to 100 epochs** (★the biggest lever turned out to be epoch count — cutting off at
  40ep was severe undertraining giving 13.16; converging at 100ep gives 11.31, Δ−1.84. EMA, stage count, and backbone are all wash).
- **I/O**: input = **15 channels** (7 GR-family = raw GR, 1st/2nd derivative, envelope, sm5/sm15 smoothing, local std;
  8 geometry = `z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth`) + typewell tokens (typewell GR, typewell TVT-relative).
  Output = **per-step TVT increment `inc`** → **integrated by cumsum** to reconstruct the TVT trajectory.
- **Mechanism (one line)**: an **incremental integrator of the local geometry slope `dzdmd`**. It **multiplicatively gates**
  GR by geometry to form tiny increments and integrates them along the well. It **does not use TVT absolute level (per-well offset).**

##### Why it works (mechanism analyzed in exp214/239/240/241 — just the takeaways)

- **GR and geometry are each weak alone, but the accuracy lives in the "GR × geometry" interaction** (training on GR-only
  or geometry-only is weak; only with both does it drop to 11.31). WARP decodes this interaction in two stages:
  "read the GR **waveform** over a ~12–24 ft window, **multiplicatively gate** it with geometry to make tiny increments,
  and **integrate** them along the well."
- **It does not use absolute level (per-well offset).** It integrates the local geometry slope to recover only the **shape**.
  → So its error direction differs from PF/UK (which **register GR level to the typewell**), and it **decorrelates strongly**
  (this is the source of its blend value).
- **The same features fed to HGB don't produce this** (it plateaus). "Read the waveform over a window × geometry gate ×
  integrate" cannot be built by trees that process one point at a time — **the loss is architecture, not features**
  (adding hand-crafted sequence features barely closes the gap).
- **Beyond this, more capacity (model size) doesn't help (info-limited).** About 2/3 of the error is "the per-well absolute
  level offset", which no method can predict structurally without a well ID as input (it's like an integration constant).
  The remaining "shape" part is already learned to the floor.

> **In one line**: WARP is a net that "integrates the geometry slope, gated by the GR waveform, without registering the
> absolute level." Standalone it's weak (11.31), but its **unique "no GR-level-registration" error direction** decorrelates
> strongly from PF/UK, yielding a large **−1.60 in the PF×WARP blend**.

- **CV/LB**: honest 11.31 / LB 9.422. **Inference is orders of magnitude lighter** (200 test wells in a few minutes;
  the 5-fold ensemble is essentially free; 410k params) = adding a light, different-method arm on top of heavy PF is very
  runtime-efficient ("runtime budget is part of the model").

#### CB (CatBoost, exp218 / exp234 `m23add`) — strongest standalone, stable core
- **Idea**: gradient-boosted trees (**symmetric trees + ordered boosting**). Trained on exp034's 773 wells / 3.78M points,
  typewell 5-fold OOF, post-process `apply_pp`. Moving from HGB to CB made it the strongest standalone (the gain is a
  consistent **−0.12 to −0.13 improvement in the within (in-well shape) component** = symmetric trees suppress shape overfitting).
- **Features (roughly, `aug_top50` = 50 columns)**:
  - **33 parquet columns** (public-NB 195 features pruned by importance): **phase-shifted correlations** with the typewell GR
    (`tda*`/`tdbc*`/`tdpf*`), **beam agreement** (`beam_cons_d` etc. = PF beam consensus), slopes (`slp_*`), neighbor density
    (`dense_*`), geometry (`dx/dy/dxdmd/md_since`).
  - **14 e70 columns** (exp070 near-well geometry/GR): **spatial drift** estimated from neighbor wells (`geom_drift_o/c/global`),
    neighbor distance, strike, GR differences (`dgr*`/`absdgr*`), typewell-normalized GR.
  - **3 NEW columns**: **`exp195_d`** (K16-kNN geometry-drift prediction = most important, sole rank 1), **`pf_combined_d`**
    (PF prediction), **`pf_seedstd`** (PF seed spread = a collapse marker).
  - exp234's `m23add` adds **`m2_d`/`m3_d`** (exp233's **shrunk** drift predictions) to reach 52 columns.
    ★The right move is to keep the raw drift (`exp195_d`) and **use both together** (replacing it kills the amplitude info and backfires).
- **CV/LB**: honest **8.11** (m23add) / LB **8.011**. An honest arm whose CV → LB transfers ≈1:1. The stable core of the blend.

#### CNN (U2Net, exp176) — model-class diversity
- **Idea**: a segmentation-style 1D CNN (U2Net, **refined-31 features, deepest-pool-removed 5-stage**, 324k params, 5-fold ensemble).
  It takes the well feature series as **31 channels** and regresses the TVT of the eval zone.
- **Features (roughly, `refined-31` = 31ch; the public 56ch with the 25 harmful columns removed by ablation)**:
  - **GR/geometry**: `gr, gr_env, dz_dmd, dx_dmd, md_since, frac`
  - **PF**: `pf_ancc_d, pf_ens_d, pf_std, likpf_s3/5/8/12` (**the 4 likpf = exp160 canonical PF likelihoods**, the most important),
    `tdpf_n5`, `beam_cons_d, beam_sm5_d`
  - **DTW (typewell-GR alignment)**: `dtw_stoch_mean_d, dtw_r50_d, dtw_slope_mean, dtw_vs_beam, dtw_vs_pf, tddtw_n5/0, dtw_stoch_cv`
  - **surface/TVT**: `form_mean_d, tvtF_ANCC_d, tvtF_BUDA_d, tvt_dense_d, tvt_densew_d, tdbc_n5, sig_std`
- **Behavior**: refined-31 (25 harmful columns removed) is the **LB-transferring base** (full64 with all features spawns
  catastrophic wells and fails on LB; refined31 is the right base). Different architecture from trees/PF, so it's a
  **decorrelation source**. CV → LB transfers 1:1 (the harness is LB-faithful).
- **CV/LB**: honest 9.26 / LB 9.107.

#### geo (exp233 M3) — pure geometry, private-only
- **Idea**: pure-geometry path integral (**no GR**). Estimate a spatial drift field from neighbor wells (donors) and
  path-integrate via `TVT += κ·(−dZ + ĉ)`. M2/M3 = **local-linear ridge** + **√pos decay** (shrink toward the end of the
  lateral, where cumulative error grows) + **θ_loc committee** (tail rescue via local dip azimuth) + dual field.
- **Behavior**: standalone honest 9.36 isn't bad, but it carries the UK/geometry family's **"public penalty"** (CV gains
  don't transfer to public; LB−CV **+1.00**). → Added as an independent arm it **helps private but hurts public** (shown in exp234).
  A **private-only card**.
- **CV/LB**: honest 9.36 / LB 10.359.

#### persistence — baseline + de-shrink correction
- **Idea**: simply carry the PS-point TVT forward (the crudest prediction, using the property that TVT is nearly constant
  along the formation in the eval zone).
- **Role**: standalone CV 15.91 is naturally weak, but in the blend a **negative weight** (−0.08 to −0.17) **pushes back**
  the amount the other arms over-shrink toward persistence — a **de-shrink correction term**.

**Reading notes**:
- **CB is the strongest standalone** (CV 8.11 / LB 8.01). The others are weaker standalone, but **because they decorrelate they help when added to the blend.**
- `LB−CV` (= public favorability) **varies a lot by arm**. HMM −2.44 / WARP −1.89 / PF −1.26 are "in-well trackers
  independent of neighbor density", so they don't suffer the spatial CV optimism and are **favorable on the fixed 52 wells**.
  Conversely **geo is +1.00 = a public penalty** (the geometry family is public-unfavorable, exp175 axis 2).
- This `LB−CV` spread is exactly the key that separates the "public specialist (exp236)" from the "private headliner (exp234)" below.

---

## 2. How the CV is computed

Every accept/reject decision is made on the **honest 773 CV**. Here's how it's computed.

- **honest 773 tw-fold OOF**: split the 773 training wells into typewell folds; predict each fold OOF from a model that
  excluded that fold; pool all eval points into one RMSE. **This matches the official aggregation (pooled RMSE over all points).**
- **Always measure on the full 773**: subsets get optimistic for heavy-tail methods (e.g. PF), so we don't use them
  (PF measured on 160 wells reads 9.45, but 11.08 on the full 773 — a −1.6 ft optimism).
- **Aggregation sanity check**: every run, confirm `persistence pooled = 15.9099` (exp001) matches (if not, it's an aggregation bug).
- **Measure with the projection post-process included**: report CV on the blend prediction *after* robust deg4 projection
  into `dU` space (geometry residual along the formation, 0-anchored at PS) (exp094, no training).
- **Weights are validated by nested group-5fold OOS**: refit the weights within each fold → evaluate on the holdout to see
  whether they transfer (never pick weights on in-sample CV alone).

---

## 3. Blend method and ratio tuning

### Basic form
- **Convex blend + a negative persistence weight (Σ = 1)**, finished with projection.
- Example (exp226 safe, constrained α_HMM = 0.16):

```
pred = 0.1848·PF + 0.4158·CB + 0.1848·CNN + 0.1386·WARP − 0.084·pers + 0.16·HMM
     = 0.84 × exp222_safe(PF .22 / CB .495 / CNN .22 / WARP .165 / pers −.10) + HMM 0.16
(then projection)
```

### ★ The ratio-tuning principle: "constrained add (1 DOF)"
- **Don't move the base weights. Only add α for the new arm** (HMM at α = 0.16, geo at α = 0.16–0.22).
- Why (the nested-OOS check in §2): a full re-optimization drops in-sample but always breaks OOS (re-tuning weights is
  anti-transfer). **"Add, but don't move what's already there" is correct.**

### ★ Two paths to make an arm count (additive)
1. **Use it as a CB feature** (`m23add`): a correction that lets CB learn the "shrink amount" of the geometry drift internally.
   - ⚠ **"Replacing" backfires** (exp234: swapping `exp195_d` → M3 worsens by +0.050) because it kills the raw drift amplitude.
   - **"Use both" is correct** (pass both raw `exp195_d` and shrunk `m2_d`/`m3_d` → CV −0.142, P = 0.957).
2. **Mix it as an independent arm**: decorrelation at the blend stage.
- These two **work separately** (exp234's A + B is additive, −0.18 to −0.24).

### The 3-variant scheme (safe / balanced / private)
Same composition, with **3 versions that vary the WARP/HMM/PF exposure**, used per the 2 axes:

| variant | character | representative | honest CV (= private expectation) | public LB |
|---|---|---|---:|---:|
| **balanced** | heavier public exposure | exp226 balanced | 7.4179 | **6.897** (team best at the time) |
| **safe** | most robust | exp226 safe | 7.4325 | 7.115 |
| **private** | least public exposure | exp226 private | **7.3798** | 7.160 |

- ★ **The ordering cleanly inverts between CV and LB** (the exp175 2 axes):
  `honest CV: private < balanced < safe` / `public LB: balanced < safe < private`.
- **Final-selection rule**: **pick the private headliner by honest CV.** Keep a public slot on the winning draw (a 2-slot scheme).

---

## 4. How exp226 / exp234 / exp236 fit together

The 3 experiments are "developments of the same blend skeleton".

### exp226 — add HMM as a 6th arm via constrained add
- Add **HMM at α = 0.16** to exp222's 5 arms (PF/CB/CNN/WARP/pers).
- HMM decorrelates from every arm (residual ρ 0.24–0.51 ≪ 0.74–0.77 within PF/CB/CNN).
- **★ public LB 6.897 (balanced) = team best at the time (first sub-7.0).**

### exp234 — integrate the geometry arm (exp233) via 2 paths
- **OPTION A**: use `m23add` as a CB feature (unconditional win, zero transfer risk).
- **OPTION B**: geo as a 7th independent arm (helps private but a public penalty).
- **★ private headliner = `exp234_balanced` (A + B, honest CV 7.1774)** = **−0.241** vs exp226 balanced.
- Actual LB confirmed the 2 axes: adding the geo arm **improves private / worsens public** (geo's public penalty +1.0 bites).

| candidate | composition | honest CV | actual public LB |
|---|---|---:|---:|
| exp234_balanced | A+B (CB=m23add + geo arm α0.22) | **7.1774** | 7.120 |
| exp234a_safe | A only (weights = exp226) | 7.3578 | 7.006 |
| exp234a_balanced | A only (weights = exp226) | 7.3582 | 7.037 |

### exp236 — a single public-LB specialist
- **Key insight**: public LB is a value on a **fixed 52 wells** → each arm's standalone measured LB is not "luck" but **a fact on that set.**
- So **weight the public-favorable arms (HMM/WARP/PF) heavily, drop CNN, and don't include geo**:

```
pf .2875 / CB .2875 / cnn 0 / warp .2875 / hmm .2875 / pers −0.15
```

- **★ predicted 6.767 ± 0.091 → actual public LB 6.775 (error +0.008 = 0.09σ) = team best public.**
- ⚠ **Never pick this for the private slot** (honest CV 7.5488 is worse than exp234_balanced). This is a design gain toward the public 52 wells.
- Prediction model: `model_rmse(w, observed arm LB, ρ)`. Its optimism bias turned out to be linear in the "diversification
  gain div" (corr +0.77); with the div correction, LOO bias +0.002 / MAE 0.070. **Public can now be designed for, not brute-forced by submissions.**

### Recommended final 2 slots
| slot | submission | rationale |
|---|---|---|
| **private headliner** | `exp234_balanced` (honest CV 7.1774) | judgment metric = honest CV = private expectation |
| **public slot** | keep `exp226 balanced` (actual 6.897) | no reason to throw away a winning draw |

---

# Part II: The massive PF (particle filter) speedup

PF is the pipeline's workhorse arm, but the naive implementation is very slow. Below is how I sped it up by
**an order of magnitude without changing the answer (score distribution) at all**. I take the base to be
**exp160 (CPU numba)** and the fast version to be the **GPU port (exp180/181)**.

## 5. The speedup method

### base = exp160 (numba_grid, CPU)
- **The bottleneck is the per-step GR interpolation** (the binary search in `np.interp`), *not* RNG.
- Replacing it with **O(1) uniform-grid interpolation** was the moment it worked (1.77x → **7.46x**). Seed parallelism via `prange`.
- Effective on Kaggle's 4 CPU cores (numba njit + prange work there).
- ⚠ Pitfall: seeding numba's MT with **sequential seeds correlates** them and errs on divergent wells (+1.44 worse) →
  solved by decorrelating with `SeedSequence`.

### fast version = GPU port (exp180 numba.cuda fused kernel → exp181 submission)
- **The entire time loop runs in a single kernel launch** (eliminating per-step launches = the key to GPU speedup).
- Keep `pos/rate/w` **resident in shared memory**; do systematic resample via Hillis–Steele scan + binary search.
- RNG = **xoroshiro128p** (substreams decorrelated by jump-ahead → the sequential-seed bug is avoided by construction).
- **Multi-well batching** amortizes kernel launches and host round-trips across wells.
- Safety net: a parity gate comparing per-well vs batched at median|Δ| < 30 ft (never emits a bad value).

### Speed proof (773-well honest CV, exp180 bench)
| engine | total for 773 | ms/well | speedup |
|---|---:|---:|---:|
| numba_grid (CPU, exp160) | **9018.6s ≈ 2.5h** | 11667 | 1.00x |
| cuda_f32 per-well (GPU) | 297.1s ≈ 5.0min | 384 | **30.4x** |
| **cuda_f32 batched (GPU)** | **239.7s ≈ 4.0min** | 310 | **37.6x** |

→ **The 773-well honest CV runs in ~4 minutes** (vs 2.5h before). The turnaround of PF CV iterations goes up by an order of magnitude.

## 6. CV/LB change vs base = the speedup doesn't move the score

| | implementation | 773 honest CV | public LB | source |
|---|---|---:|---:|---|
| **base** | exp160 numba_grid (CPU) | 10.7248 | **8.929** | exp160 |
| **fast version** | exp181 cuda_f32 batched 128seed (GPU) | 10.8123 | **9.018** | exp181 measured |
| **diff** | — | **+0.0875** | **+0.089** | — |

- **The CV diff +0.0875 ≈ the LB diff +0.089 match** → the entire difference is **seed-realization variance from a different
  RNG stream (numba MT → xoroshiro128p)** (a ±0.2–0.35 ft band). **The GPU port itself does not affect the score.**
- Supporting evidence (exp181 seed sweep): 128/256/512 seed = 10.81 / 11.05 / 10.84, **non-monotonic**. If more seeds
  systematically shrank variance it would converge monotonically → the wobble is **heavy-tail draw** (which divergent well
  dominates the pool), and **more seeds don't improve CV** (essentially converged at 128).
- LB−CV ≈ −1.8 is the PF family's heavy-tail favorable-draw lineage (the public 52 wells miss the failure tail).
  **The private 148 wells should regress toward ~10.5–11** (don't over-trust).

## 7. Inference time on the 200 test wells (cross-method comparison)

Showing "speed = the compute headroom for team-merge / adding arms" in numbers.

| method | engine | 200-well test inference | note |
|---|---|---:|---|
| **PF standalone (base)** | exp160 CPU numba (4 cores) | **~1h** | LB 8.929 (value in exp160 README / cv_lb) |
| **PF standalone (fast)** | exp181 GPU cuda batched | **~4 min** | LB 9.018 |
| PF blend arm | exp219 CPU numba, 4 PFs | ~3-4h | — |
| PF blend arm (GPU) | exp219 numba.cuda batched | **20 min** | LB 8.143 (±RNG) |
| CB arm | exp218 (train GPU a few min + test-feature PF = CPU, 2 PFs) | 90-135 min | ★ the new bottleneck |
| CB arm (GPU-PF) | exp231 | **whole NB 12 min** | but −0.185 on public |
| HMM arm | exp224 numba.cuda | 8-15 min | — |
| CNN arm | exp176 (U2Net + likpf, 1 PF) | ~60 min | — |
| WARP arm | exp207 CNN (CPU) | ~5 min | — |
| **full blend** | exp226 / exp234 (PF = CPU) | **5h** | PF-bound |
| **full blend, fast version** | exp230 (only the PF arm on GPU) | **~3 hours (measured)** | score equals exp226 |
| public specialist | exp236 (5 arms) | ~4h | — |

**Takeaways**:
- The full blend's (5h) bottleneck is "the CPU PFs buried inside each arm" (CB's 2 PFs ≈ 100 min + CNN's likpf ≈ 60 min).
- **Putting only the PF arm on GPU (exp230) achieves 5h → 3h.** The score is unchanged (variants flip sign = draw noise).
- ⚠ **Do NOT move the CB arm's PF features to GPU** (exp231: −0.185 on public). Keep it as a fallback only when time is tight.

---

## Appendix: reference experiments

| exp | content |
|---|---|
| exp226 | add HMM via constrained add, public LB 6.897 (team best at the time) |
| exp234 | integrate the geometry arm (A: CB feature / B: independent arm), private headliner CV 7.1774 |
| exp236 | public-LB specialist, actual 6.775 (team best public) |
| exp160 | PF numba_grid CPU speedup (base) |
| exp180 | PF on GPU (numba.cuda fused kernel), 773 wells in 4 min = 37.6x |
| exp181 | GPU PF submission & seed sweep (LB 9.018 measured) |
| exp230 | put the full blend's PF arm on GPU (5h → 3h, score unchanged) |
| exp219 / exp218 / exp176 / exp207 / exp224 / exp233 | the arm implementations |
