# HANDOFF — Track A vs Track B for GSN Paths (2026-08-02)

**Status:** Experiments complete under the official Geo5 protocol. Best score-push result beats CV6.10 strict D.  
**Audience:** Anyone who needs to reuse Track A / Track B recipes and understand GSN-related CV movement.

---

## 1. Evaluation protocol (hard constraints)

All formal numbers below use:

```text
protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
fold map: /root/rogii/OOF/geo_kmeans_5fold.csv
          SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
canonical: /root/rogii/OOF/sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet
metric: pooled RMSE on the unknown segment only (h_ps onward / Xy eval rows)
```

**Do not** treat soft-oracle, full-OOF weight fits, or void GSN Xy-drift `5.326` as formal CV.

### Official blend baselines

| Name | Formal CV | Notes |
|------|----------:|-------|
| CV6.09 D (legacy / lightly quarantined hygiene) | **6.093588** | Historical reference |
| **CV6.10 strict D** | **6.101265** | Current official 5-arm Winsor+held-fold+odd-cubic blend |

CV6.10 strict D arms (unchanged when we say “freeze CV6.10”):

| Arm | Path |
|-----|------|
| C354 (`fg2_nupf_a2_m2`) | `OOF/cv609_strict_geo5_rebuild_20260729/D_354_strict_v2/c_model/oof/oof.npy` |
| gsn-ensemble | `OOF/gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy` |
| warp | `OOF/cv609_strict_geo5_rebuild_20260729/warp_final_geo5_checkpoint_replay/oof_final_geo5_checkpoint_replay_d.npy` |
| hmm | `OOF/hmm_exp224/oof.npy` |
| m2 | `OOF/cv62_m2_bc_ablation_geo5_20260729/m2_nested/foldout.npy` |

Postprocess: per-row Winsor(κ=1.25) → held-fold non-negative weights summing to 1 → odd cubic.  
Initial weight seed: `[0.4666, 0.4461, 0.0753, 0.0120, 0.0]`.

---

## 2. What Track A and Track B are

### Track A — Select a better candidate (RCR / soft)

**Idea:** Inside a GSN candidate pool, learn a private-safe ranker / calibrator, decode a soft path, then mix with the base arm (usually gsn-ensemble dual).

**Canonical GSN-ensemble RCR recipe**

1. Stage-A style packs (top candidates) with GSN SDF / path-cost features (no hidden target in features).
2. Lambdarank + isotonic RMSE calibration → `rmse_hat` / `rank_score`.
3. Soft decode → `rcr_heldfold_oof.npy`.
4. Held-fold mix with dual → `best_gsn_ensemble_oof.npy` (dual⊕RCR).

| Asset | Path |
|-------|------|
| Script | `cv/gsn_ensemble_rcr_soft_geo5_20260802.py` |
| OUT | `OOF/gsn_ensemble_rcr_soft_geo5_20260802/` |
| RCR OOF | `.../rcr_heldfold_oof.npy` |
| Dual⊕RCR best | `.../best_gsn_ensemble_oof.npy` |

**Standalone GSN numbers (Track A)**

| Variant | RMSE | Δ vs dual |
|---------|-----:|----------:|
| gsn-ensemble dual | 7.447397 | 0 |
| RCR alone | 7.414928 | −0.032 |
| **dual⊕RCR held-fold** | **7.236930** | **−0.210** |
| Soft-oracle (diagnostic only) | ~4.88 | — |

Soft-oracle shows pool headroom; selector quality is the bottleneck, not an empty pool.

**Critical Track A rule:** Do **not** share one P\* / one RCR across full249 / warp / hmm / gsn. Shared soft collapses diversity and hurts blend CV.

### Track B — Direct continuous path synthesis

**Idea:** No candidate ranking. Predict the hidden path with a fold-honest linear model on the arm plus relative observable path corrections.

```text
X = [arm,
     pf_ancc_d  - arm,
     beam_mean_d - arm,
     cal_proj_d  - arm,
     noc_proj_d  - arm]
model = StandardScaler + Ridge(alpha=100)   # per held fold
```

Path columns live on the canonical frame and are constructible at inference (private-safe).

| Asset | Path |
|-------|------|
| Original GSN-direct script | `cv/gsn_direct_path_synthesis_geo5_20260802.py` |
| OUT (single GSN) | `OOF/gsn_direct_path_synthesis_geo5_20260802/` |
| Best OOF | `.../best_oof.npy` (`relative_core`) |
| Handoff | `HANDOFF_20260802_GSN_DIRECT_PATH_SYNTHESIS.md` |

**Standalone GSN numbers (Track B)**

| Variant | RMSE | Δ |
|---------|-----:|--:|
| GSN single (`gsn_d`) | 8.012345 | 0 |
| **relative_core(gsn_d)** | **7.364981** | **−0.647** |
| gsn-ensemble dual | 7.447397 | 0 |
| **relative_core(gsn-ensemble)** | **7.000695** | **−0.447** |

Well-level continuous coefficient models (level/slope/curvature) were weak (~7.91 best) and are not the main line.

---

## 3. GSN-related CV change map

### 3.1 Standalone GSN ladder

```text
soft-oracle ~4.88          (diagnostic ceiling; not formal)
        ↑
relative_core(gsn-e) 7.001
dual⊕RCR             7.237
relative_core(gsn_d) 7.365
RCR alone            7.415
gsn-ensemble dual    7.447
gsn_d                8.012
```

### 3.2 Wrong uses (diversity collapse)

Applying the **same** Track A or Track B correction to many blend arms improves weak standalones but raises residual correlation and worsens formal blend CV.

| Experiment | What changed | Formal CV | vs baseline |
|------------|--------------|----------:|------------:|
| Shared GSN-RCR on full249/warp/hmm + gsn dual⊕RCR | Track A shared | **6.733** | +0.639 vs CV6.09 D |
| relative_core on all four arms then blend | Track B shared | **6.865** | +0.771 vs CV6.09 D |
| Raw four arms, same postprocess (control) | none | ~6.473 | — |

Evidence: mean residual correlation raw≈0.44 → shared RCR / shared relative_core ≈0.77; blend weights collapse onto one arm.

Retraining C354 with Track-B paths for warp/hmm/stride + Track-B gsn in M2:

| Item | RMSE |
|------|-----:|
| Official / cv62-style C354 | ~6.956 |
| Track-B-path C354 | **7.046** (+0.089) |
| Then blend c354+warp+hmm+gsne | **6.422** (still far from CV6.10) |

OUT: `OOF/c354_trackb_relative_core_geo5_20260802/`  
Script: `cv/c354_trackb_relative_core_geo5_20260802.py`

### 3.3 Correct uses on CV6.10 (single-slot edits)

Freeze C354 / warp / hmm / m2. Change only one GSN-family slot, then re-run the CV6.10 D postprocess.

| Experiment | GSN / C354 change | Standalone | Formal CV | Δ vs 6.101265 |
|------------|-------------------|------------|----------:|--------------:|
| Sanity reproduce | none | dual 7.447 | 6.101274 | ~+1e-5 |
| Track B on **C354 only** | C354 6.971→6.986 | — | **6.106980** | **+0.0057** |
| Track B on **gsn-ensemble only** | dual 7.447→7.001 | better alone | **6.210196** | **+0.1089** |
| **Private Track A β-mix (best)** | `gsn* = 0.75·dual + 0.25·RCR` | 7.263 | **6.083359** | **−0.0179** |

Interpretation:

- Track B helps **weak GSN standalones**, but replacing the dual slot with full relative_core **hurts complementarity** with C354 (formal +0.11).
- Track B on already-strong C354 is near-noise / slightly worse.
- Light private Track A mix (**β≈0.25**) improves the GSN slot **without** destroying diversity → **beats CV6.10**.

OUT (score push): `OOF/cv610_gsne_private_rcr_beta_blend_geo5_20260802/`  
Script: `cv/cv610_gsne_private_rcr_beta_blend_geo5_20260802.py`  
Best postprocessed OOF: `.../preds/rcr_beta0.25.npy`

### 3.4 Score-push β grid (CV6.10, GSN slot only)

`gsn* = (1−β)·dual + β·source`, other arms frozen.

| Config | Formal CV | Δ vs CV6.10 |
|--------|----------:|------------:|
| **rcr β=0.25** | **6.083359** | **−0.017906** |
| best_dual_rcr β=0.5 | 6.088782 | −0.012483 |
| best_dual_rcr β=0.25 | 6.090263 | −0.011002 |
| trackb(rcr) β=0.25 | 6.092723 | −0.008542 |
| trackb(best) β=0.25 | 6.097216 | −0.004049 |
| dual β=0 (control) | 6.101274 | +0.000009 |
| rcr β=1.0 | 6.228256 | +0.126991 |
| trackb(rcr) β=1.0 | 6.337372 | +0.236107 |

**7** grid configs beat CV6.10. Held-fold adaptive β did **not** beat fixed β=0.25 (`adapt_rcr` = 6.107).

Residual corr vs C354: dual 0.556 → best point 0.574 (small rise; acceptable).

---

## 4. How to use them correctly (operating rules)

1. **Freeze the CV6.10 five-arm skeleton** for score pushes. Accept only formal outer CV vs **6.101265**.
2. **One shared signal → at most one final blend slot.** Never paint full249/warp/hmm/gsn with the same P\* or RCR.
3. **Track A = private GSN-family upgrade** (RCR inside gsn-ensemble), then light mix with dual (`β≈0.25`).
4. **Track B = continuous synthesis for arms that lack path info** (GSN side). Do not apply to C354/full249 as a blend replacement; optional use is rebuilding **M2 path features**, not swapping the dual blend arm wholesale.
5. **Accept on five-arm formal CV**, not on GSN standalone RMSE. Standalone wins at β=1 often lose the blend.
6. If combining A and B: cascade **inside** the GSN pipeline only  
   `dual → RCR soft → (optional light Track B) → β-mix with dual → replace gsn slot`.  
   External blend still sees **one** GSN arm.

---

## 5. Recommended recipe (current best)

```text
gsn* = 0.75 * gsn_v31_v351_map_dual_d
     + 0.25 * rcr_heldfold_oof

blend = Winsor + held-fold convex + odd cubic on
        [C354_strict, gsn*, warp_strict, hmm, m2]

formal CV = 6.083359   (Δ = −0.0179 vs CV6.10)
```

Reproduce:

```bash
python -u /root/rogii/cv/cv610_gsne_private_rcr_beta_blend_geo5_20260802.py
# best prediction already at:
#   OOF/cv610_gsne_private_rcr_beta_blend_geo5_20260802/preds/rcr_beta0.25.npy
#   OOF/cv610_gsne_private_rcr_beta_blend_geo5_20260802/SUMMARY.json
```

Track B-only GSN synthesis (standalone asset, not the blend winner):

```bash
python /root/rogii/cv/gsn_direct_path_synthesis_geo5_20260802.py
# best: OOF/gsn_direct_path_synthesis_geo5_20260802/best_oof.npy  (7.364981 on gsn_d)
```

Track A RCR rebuild:

```bash
python /root/rogii/cv/gsn_ensemble_rcr_soft_geo5_20260802.py
```

---

## 6. Artifact index

| Topic | Path |
|-------|------|
| Track A RCR (GSN-ensemble) | `OOF/gsn_ensemble_rcr_soft_geo5_20260802/` |
| Shared-RCR multi-arm (negative control) | `OOF/arm_dual_rcr_blend_geo5_20260802/` |
| Track B GSN direct | `OOF/gsn_direct_path_synthesis_geo5_20260802/` |
| Track B four-arm blend (negative control) | `OOF/arm_relative_core_direct_blend_geo5_20260802/` |
| C354 retrained with Track-B A2/M2 paths | `OOF/c354_trackb_relative_core_geo5_20260802/` |
| CV6.10 + Track B on C354 | `OOF/cv610_c354_trackb_relative_core_blend_geo5_20260802/` |
| CV6.10 + Track B on gsn-ensemble | `OOF/cv610_gsne_trackb_relative_core_blend_geo5_20260802/` |
| **CV6.10 + private RCR β (best)** | `OOF/cv610_gsne_private_rcr_beta_blend_geo5_20260802/` |
| Cursor memory rule | `.cursor/rules/gsn-path-two-tracks-20260802.mdc` |

---

## 7. One-sentence summary

**Track B builds a stronger continuous GSN path; Track A privately selects/calibrates GSN candidates; only a light private mix of dual⊕RCR in the single gsn-ensemble slot of CV6.10 improves formal CV (6.083 vs 6.101)—sharing either track across arms raises correlation and loses the blend.**
