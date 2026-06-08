The block characterization is definitive. Within each block, members share near-identical typewell signatures (Block1: tw_tvt_max 12987/12976 identical to 2 decimals; Block2: tw_tvt_max 11651.45 identical across all 3) and matching layer thicknesses (52.72, 134.49, 61.02 repeated). These are clearly the same geologic block / shared structural setting — a true spatial+provenance signature. I have everything needed. Let me write the critique.

I have completed the completeness-critic analysis. Here is my critique.

---

# COMPLETENESS CRITIQUE: PF-catastrophe common-factor report

The report is methodologically strong on confound control (length/wander) and correctly separates `cata_abs` vs `cata_harm`. But it has real gaps — one of which overturns a stated conclusion.

## A. The single biggest miss: harm/abs wells DO spatially cluster (a "bad block"), and it survives the isolation control

The report explicitly claims (§4) that extreme wells are *"空間的に散在 … 一つの悪ブロックではない (p=0.95)"*. **This is wrong as stated** — it was tested on an extreme subset with a pairwise-distance statistic that has no power. A proper nearest-neighbor permutation test contradicts it:

- top40 `sse_excess` (harm): neighbor-harm-fraction 0.090 vs 0.048 base, **perm p=0.047**
- top40 `sse_pf` (abs): neighbor-frac 0.105 vs 0.052, **perm p=0.011**
- **Crucially, the abs clustering survives a permutation stratified on `n_within_5k` (p=0.036)** — so it is NOT just the isolation axis the report already credits. It is a genuine localized effect.

Two concrete bad blocks emerge (15 of 40 abs wells have an abs neighbor within 5000 ft):
- **Block 1** ~(3.035M, 1.094M): `1b1eba53, 4c2208f5, 57f05c51, 7850c72e`. NOT isolated (n_within_5k 10–12), high `surf_roughness` 14–24, mostly `gain>0` (PF wins) → an **intrinsically steep/rough geologic block** (`tvt_drift` 45–99). They share near-identical typewell signatures (tw_tvt_max 12987.45/12976.83 to 2 dp; layer_thick_med repeated 52.72, 134.49).
- **Block 2** ~(2.888M, 1.011M): `84c3b497, b3388334, fb03ae90`. Isolated (n_within_5k 5), mostly `gain<0` (PF harms). Shared typewell (tw_tvt_max 11651.45 identical across all three; layer_thick_med 61.02 repeated).

This is exactly the "specific field block / shared-typewell / data-provenance" hypothesis the task asked about and the report dismissed. The report's "孤立は単一軸の一facet, 新レバーではない" framing misses that there is a **second, density-independent geologic-block axis**. It is a real shared cause, leak-free (centroid + surface geometry), and orthogonal to seed_std.

## B. Under-examined modality: the +Z/−Z relationship was never tested as a feature

The report cites memory exp027's "−Z exact cancellation" but never computes a per-well `+Z/−Z` discrepancy. I did: `relief` = std(TVT_eval − (−Z_eval)) = the structural component the PF must actually predict beyond pure elevation. **rho(log_sse) = +0.283** (cata_abs median 55 vs 46), nearly independent of `surf_roughness` (corr 0.06). It is LABEL (uses eval truth), so not a predictor — but it is a distinct, un-named facet of *absolute difficulty* that the report's §1 table omits. A leak-free proxy (known-zone Z-vs-TVT_input residual scale) was never built and should be.

## C. The harm-definition inconsistency understates isolation

The report reports `n_within_5k | cata_harm AUC = 0.548` and concludes isolation is "weak for harm." That AUC is computed on the **gain<0 set (n=187)**. On the **top40 sse_excess** harm set (the report's own stated definition of cata_harm), isolation AUC = **0.641** (bootstrap [0.553, 0.717], CI excludes 0.5). So the report mixes two harm definitions and picks the weaker number for isolation while using the stronger set for seed_std (AUC 0.702). Apples-to-apples on top40: seed_std 0.70, isolation 0.64 — isolation is **not** as weak for harm as claimed.

## D. The two-axis gate is far weaker in practice than implied

The report's headline recommendation is a two-axis gate `high seed_std OR (isolated AND seed>0)`. Implemented, it **fires on 364/773 wells (47% of the dataset), precision 0.08, recall only 0.75**, and still **misses 10 of 40 harm wells** — including the named confident-but-wrong wells `113011eb` and `a4f989c2`. The report sells this gate as the actionable output; its precision (0.08) makes it unusable as a hard gate, which the report does not quantify.

## E. Confirmed gaps the report flagged — and my probes confirm there is no easy fix

- **Confident-but-wrong tail has no leak-free detector.** I tested the obvious dead-reckoning hypothesis (PF extrapolates a strong known-zone trend): known-zone last-third slope, curvature, and recent GR variance ALL show rho≈0 with -gain. The three named wells have nearly **flat** known-zone slopes (abs_sl_last 0.003–0.026) yet 20–25 ft eval drift. So "early commitment to a known-zone drift" is **not** the mechanism — the report's mechanism #2 narrative ("早期のdriftにコミット") is not supported by the known-zone data. The only leak-free separator remains `n_within_5k` (7 vs 12).
- **Leak-free GR-blindness is real but tiny.** Known-zone GR range (leak-free) survives controls weakly on both -gain and log_excess (partial rho ~−0.07, p<0.05), AUC 0.56 — the eval-zone version (rho −0.19) is a LABEL confound that collapses. Worth one line; not a fix.
- **`md_per_tvt` (trajectory flatness)** had raw rho(-gain)=+0.43 — comparable to seed_std — but it fully collapses under rmse_pers control (and uses eval truth = LABEL). Correctly a confound; the report never named it, so it's a good "do not chase" addition.

## F. Not examined at all
- **Typewell sharing within blocks** (provenance): not tested per-block. I find block members share typewell to 2 decimals — strong evidence of shared reference data, which the report's `tw_gr_hash` (752/773 unique) was too strict to catch. The memory's "54–57 unique typewells" dedup was never reconciled with this table.
- **MD-vs-TVT sampling**: I confirmed eval MD-step is a **constant 1 ft everywhere** → no sampling-irregularity provenance quirk. The report asserts `md_step_cv` matters but it's effectively null in eval. Worth stating as ruled-out rather than left open.

## Single highest-value next probe
**Build a leak-free "geologic-block" feature and test whether `cata_abs` clustering is a shared-typewell/shared-structural-block effect distinct from isolation.** Concretely: cluster the 773 wells by (centroid XY within ~5000 ft) AND (typewell tvt-span + layer-thickness signature), then test block-membership against `log_sse` with the isolation axis partialled out (the stratified-permutation p=0.036 already says it will survive). If a handful of blocks (e.g., the (3.035M,1.094M) and (2.888M,1.011M) blocks) carry a disproportionate share of the top-40 SSE, you get a leak-free, transfer-safe third axis the report entirely missed — and a direct route to a block-aware gate that the seed_std/isolation pair cannot provide (it misses the non-isolated Block 1 wells like `1b1eba53`).

Verification artifacts: `/tmp/critic9.py`, `/tmp/critic10.py`, `/tmp/critic11.py` reproduce the clustering, the isolation-controlled permutation, and the block characterization against `/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv` + `well_centroids.csv` + `tw_sig.csv`.