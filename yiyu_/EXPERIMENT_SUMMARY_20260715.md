# ROGII Experiment Summary

## 0. Source Audit For This Update

This revision was built after scanning the local handoff/documentation/assets
state in `/root/rogii`, not from memory alone.

Coverage:

- root handoff files scanned: 109 files matching `*HANDOFF*.md` or
  `*HANDOFF*.txt`, including `CLAUDE_HANDOFF.md`;
- documentation package read: `/root/rogii/rogii_documentation_package_20260714.zip`
  and the extracted `/root/rogii/documentation_package_20260714`;
- dataset-upload asset metadata scanned under `/root/rogii/datasets_upload`;
- full249 source, feature metadata, manifests, final summaries, kernel logs, and
  sg/member online libraries were inspected directly.

Most important source files for this update:

| object | path |
|---|---|
| full249 feature builder bundled in asset | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/public_xgb_train19_source.py` |
| full249 training wrapper | `/root/rogii/cv/public_train19_lgb5fold_repro.py` |
| full249 asset manifest | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/manifest.json` |
| full249 feature columns | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/feature_columns.json` |
| full249 anchor + sg/member retraining script | `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py` |
| online sg/member asset root | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` |
| live candidate generator | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/live_v2_candidate_generator.py` |
| sg/member online runtime library | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/member_path_online_lib.py` |
| sg_path online library | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/sg_path_online_lib.py` |
| final full249-anchor sg/member asset | `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` |

## 1. Validation And Scoring Protocol

- Task: predict hidden horizontal-well `TVT` after `TVT_input` becomes missing.
- Submission type: Kaggle code competition. Kernels are rerun by Kaggle; this is
  not a normal `submission.csv` upload competition.
- Main local metric: pooled row-wise RMSE over wells.
- Standard local split: 5-fold well-group CV unless explicitly marked otherwise.
  Most recent full-train OOF matrices use 773 train wells and 3,783,989 rows.
- Always decompose error into:

```text
RMSE^2 = level_resid^2 + swing_resid^2
level = per-well hidden mean error
swing = within-well demeaned shape error
```

Important caveat: some historical numbers are diagnostics, replay scores,
fold1-only probes, public-only probes, or runtime smoke tests. Those are not
equivalent to honest 5-fold OOF.

## 2. Current Best Lines By Category

### 2.1 Historical Best LB Anchor: 6.903-Style Pipeline

The historical best locked submission is still the original 6.903-style route.
It is not reproducible as a deterministic score.

Core flow:

```text
GBDT/ridge basis
-> Engine E level-consensus PF sources
-> Engine A posterior PF + Engine C/D path features
-> poly5 hinge shape model
-> level + demeaned shape final TVT
```

Representative local CV:

| object | RMSE | level | swing |
|---|---:|---:|---:|
| strict 6.903 OOF anchor | 8.0364 | 6.2125 | 5.0979 |
| 6.903 GPU replay | 8.0290 | 6.2125 | 5.0862 |
| stable softGR2 overlay | 7.9689 | 6.1347 | 5.0862 |

LB/runtime observations:

| run | LB |
|---|---:|
| original locked submission | 6.903 |
| identical rerun #1 | 7.093 |
| identical rerun #2 | 7.309 |
| parallel Engine-A PF rerun | 7.318 |
| GPU Engine-A PF T4 rerun | 7.332 |

Conclusion: 6.903 was a lucky low-variance draw from a noisy PF-style pipeline.
It remains a valuable final-pick anchor, but rerunning it should not be expected
to reproduce 6.903.

Detailed 6.903 flow:

```text
official test files
-> old GBDT/ridge base from rogii-ridge-blend-assets
-> Engine E level-consensus PF
-> Engine A posterior-bank PF
-> Engine C prefix-replay path source
-> Engine D motion selector
-> poly5 hinge shape corrector
-> LEVEL + demeaned SHAPE
-> final TVT
```

Old GBDT/ridge base:

- asset root: `/root/rogii/datasets_upload/rogii-ridge-blend-assets`;
- main files: `ridge_meta.json`, `ridge_lib_kaggle.py`, `rogii_ridge_infer.py`,
  `pf_kernel.py`, `struct_calib.py`, `lgb0.txt`, `lgb1.txt`, `cb0.cbm`;
- evidence included PF path sources, beam sources, NCC/scale-consensus sources,
  formation/F-space features, dense/spatial imputation, trend/geometry/progress,
  local GR features, and GR offset grids;
- standalone row-wise GBDT quality was not the reason the route scored 6.903.
  Its role was to provide a broad but noisy `ridge` / `pred` basis that the PF
  level consensus and hinge shape stack could correct.

Engine E level-consensus PF:

```text
p0chord =
  chord shrink w=0.10(
    F-rect frac=0.18(
      0.40 * ridge + 0.60 * P0_PF
    )
  )

P0_PF = mean(
  struct_hybrid_revert pf_scale_3,
  struct_hybrid_softobs055 pf_scale_3
)

rate075 =
  0.40 * ridge + 0.60 * rate075 PF source

rate075_starttight =
  rate075 family + tighter start behavior
```

Final 6.903 low-frequency level:

```text
LEVEL =
  mean(
    pwmean(p0chord),
    pwmean(rate075),
    pwmean(rate075_starttight)
  )
```

This was the most important part of the historical route: raw PF paths were not
strong alone, but the processed per-well mean consensus reduced level error.
Judging Engine E by raw PF RMSE is misleading.

Engine A posterior-bank PF:

- original setting: `n_particles=500`, `n_seeds=128`;
- it generated `pf_scale5`, `gate_base`, `blend_base`, and `gate_bigru`;
- its outputs mostly fed the hinge shape lane, not the final level lane;
- reducing Engine-A seeds to 64 looked nearly free locally but worsened public
  LB, so seed cuts are runtime levers, not trusted score-preserving changes.

Engine C / Engine D:

- Engine C produced prefix-replay/path features such as `path_best_*`;
- Engine D produced the motion selector `moff_selector`;
- these were additional shape/path evidence for the hinge.

Poly5 hinge shape corrector:

```text
inputs =
  gate_bigru
  gate_base
  blend_base
  ridge_pp_sg
  pf_scale5
  moff_selector
  path_best_blend
  path_best_struct

SHAPE =
  demean(0.5 * p0chord + 0.5 * hinge)

TVT =
  LEVEL + SHAPE
```

Why 6.903 worked despite a weaker GBDT base:

- level was largely determined by Engine E, not by raw GBDT;
- shape was protected by demeaning and hinge blending, so local path errors did
  not freely become whole-well datum shifts;
- multiple PF/ridge/hinge sources created a useful posterior-like average;
- the original 6.903 public score was likely a favorable draw from a noisy
  inference stack, because later byte-close reruns scored materially worse.

Core 6.903 assets:

| asset root | role |
|---|---|
| `/root/rogii/datasets_upload/rogii-ridge-blend-assets` | old GBDT/ridge base, PF/beam/NCC feature library, BiGRU side assets, structural calibration, Kaggle inference helpers |
| `/root/rogii/datasets_upload/rogii-level-shape-hinge-assets` | frozen poly5 hinge shape meta model for level-consensus + hinge route |
| `/root/rogii/datasets_upload/rogii-level-shape-hinge-dropblendpath-assets` | reduced hinge asset removing `blend_base` and `path_best_blend` |
| `/root/rogii/datasets_upload/rogii-level-shape-nomoff-basis-assets` | no-`moff_selector` basis shape source |
| `/root/rogii/datasets_upload/rogii-candidate-2dcnn-assets` | candidate-space 2D-CNN used in later GPU/softGR2 descendants |
| `/root/rogii/datasets_upload/rogii-seggate7158-assets-v001` | conservative segment gate used with rawPFmean/softGR2 branch |

Important 6.903-family code directories:

```text
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-par-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-s64-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-gpu-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-gpu-softgr2-stable-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-gpu-softgr2-rawpfmean-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-gpu-softgr2-rawpfmean-diversevp-v001
/root/rogii/code/kaggle_kernel_rogii-full249-into-6903-wscan-v001
```

Important 6.903-family local artifacts:

```text
/root/rogii/cv/artifacts/runtime_saving_ablation_20260617
/root/rogii/cv/artifacts/gpu_engineA_oof_score
/root/rogii/cv/artifacts/level_shape_hinge_infer_assets
/root/rogii/cv/artifacts/engine_e_rawpf_fusion_experiment_20260706
/root/rogii/cv/artifacts/engine_e_rawpf_ltr_experiment_20260706
/root/rogii/cv/artifacts/rawpfmean_current_hinge_softgr2_base_20260707
/root/rogii/cv/artifacts/full249_replace_6903_ridgebase_scan_20260712
/root/rogii/cv/artifacts/full249_engineA_seed64_scan_20260712
```

Selected 6.903-family LB rows:

| submitted description | local CV / note | public LB |
|---|---:|---:|
| original locked submission | historical anchor | 6.903 |
| `Original 6.903 resubmit` | resubmit of historical route | 7.309 |
| `Parallel engine-A PF` | byte-close speed test | 7.318 |
| `GPU shell with engine-A CPU-exact NumPy seed bank` | reproduction check | 7.315 |
| `gpu stable softGR2 v001 localCV 7.96894` | 7.96894 | 7.170 |
| `gpu softGR2 stable + fixed rawPF mean level source; rawPF 0.70 ridge 0.30` | rawPFmean route | 7.039 |
| `gpu softGR2 rawPFmean 0.70 ridge0.30 + diverse private-safe VP posterior top60` | CV 7.616985 lineage | 7.090 |
| `seggate7158 strict conservative gate deployable reduced features cv7.158222 ref` | 7.158222 | 7.024 |
| `full249 raw replaces 6.903 GBDT ridgebase wscan CV 7.497052 private-safe` | 7.497052 | 6.860 |

Practical interpretation: keep 6.903 as a historically important final-pick
reference and a source of design ideas, especially level/shape decomposition and
Engine-E consensus. Do not treat exact reruns, seed cuts, or GPU rewrites as
score-preserving unless the LB confirms them.

### 2.2 Latest Deployable Local-CV Winner: Full249 Anchor + sg/member

This is the latest route submitted before this summary.

Core flow:

```text
full249 features
-> full249 5fold LGB base drift
-> sg_path candidate pool anchored on full249 base
-> online-common member selector
-> segmented member posterior paths
-> 17 sg_path features + 29 member path features
-> final 5fold LGB
```

Private-safe policy:

- train anchor uses OOF full249 base drift;
- test anchor uses 5-fold mean full249 prediction;
- pseudo-test generation strips hidden target-only columns;
- no strongbase generator is used;
- no hidden truth is used online.

Local 5-fold CV:

| model | features | RMSE | level | swing |
|---|---:|---:|---:|---:|
| full249 anchor + sg/member | 295 | 7.0167675 | 4.9636874 | 4.9595213 |

Fold breakdown:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 6.216091 | 4.289410 | 4.498971 |
| 2 | 7.010138 | 4.942271 | 4.971519 |
| 3 | 6.648219 | 4.912992 | 4.478988 |
| 4 | 7.218589 | 4.479136 | 5.660861 |
| 5 | 7.880627 | 6.015260 | 5.091261 |

Kaggle runtime on the current 3-well test mount:

| stage | time |
|---|---:|
| public/full249 feature build and filter | 389.40s |
| base full249 LGB predict | 25.66s |
| candidate pool | 15.45s |
| cluster selector | 2.97s |
| member selector | 0.09s |
| member paths | 1.98s |
| sg/member path features total | 20.88s |
| final LGB predict/write | 8.60s |
| total kernel elapsed | 447.33s |

Kaggle submission:

- Kernel: `yiyu0716/rogii-full249-anchor-sgmember-submission-v001`
- Version: `1`
- Message: `full249 anchor sg/member no strongbase CV7.016768 runtime 447s private-safe`
- Status at last check: `PENDING`
- LB score: not recorded yet in this document.

Interpretation: this is currently the best deployable local-CV route that avoids
the old strongbase timeout. It is materially weaker than the old local
strongbase/member CV, but it has a realistic inference-time profile.

### 2.3 Stronger Local CV But Runtime-Blocked: Strongbase + sg/member

The member posterior path idea is strongest when anchored by the old strongbase
semantics, but that route is too heavy for Kaggle scoring.

Relevant local CV:

| route | RMSE | level | swing | deployability |
|---|---:|---:|---:|---|
| full249 + sg_path | 6.770537 | 4.919156 | 4.652104 | old sgpath semantics |
| old member path sidecar | 6.666485 | 4.818296 | 4.607173 | local sidecar, not directly online |
| online-common member path | 6.699169 | 4.860646 | 4.610096 | semantically deployable but strongbase runtime-blocked |

Runtime diagnosis on P100/current visible 3-well mount:

| stage | time |
|---|---:|
| full249 feature build | 291.18s |
| strong_base_visible | 451.19s |
| sg/member path features | 16.37s |
| final 5fold LGB | 9.84s |
| total | 771.97s |

Key point: member-path generation is not the bottleneck. The bottleneck is
recomputing the old full rawPFmean/hinge/level-consensus strongbase merely to
provide an anchor. Also, Engine-A GPU PF fell back to numpy on Kaggle P100, so
`enable_gpu=true` did not save this route.

### 2.4 Full249 Family Baselines

`full249` became the main deployable tabular baseline.

| model | RMSE | level | swing | note |
|---|---:|---:|---:|---|
| full249 raw 5fold LGB | 7.876972 | 5.834091 | 5.292451 | frozen full249 reproduced feature set |
| full249 LOWO | 7.984612 | 5.957153 | 5.316613 | leave-one-well-out, n_estimators=150 |
| full249 positive ridge stack | 7.866584 | 5.824493 | 5.287573 | small but real gain |
| publicPF strongbase-lite | 7.842862 | 5.798813 | 5.280553 | weak correction from already-built publicPF columns |
| full249 + U-space deg4 projection blend0.50 | 7.808350 | not recorded here | not recorded here | LB 7.044 |
| heatmap-gated HMM + U-space deg4 | 7.762549 | 5.799807 | 5.159399 | pending LB at last check |
| full249 + UPF-level features | 7.574874 | 5.483799 | 5.225578 | +10 PF-level features |
| full249 + UPF-level + sg_path | 7.497241 | 5.408573 | 5.191916 | 249+10+17 features |
| full249 replacing 6.903 GBDT/ridgebase scan | 7.497052 | 5.610368 | 4.972882 | best scanned blend |
| Engine-A s64 hinge variant with full249 base | 7.474946 | 5.608610 | 4.941489 | local scan, LB risk not resolved |
| full249 anchor + sg/member | 7.016768 | 4.963687 | 4.959521 | latest deployable local-CV winner |

Recent completed LB snapshot from Kaggle submissions:

| submission message | status | LB |
|---|---|---:|
| `full249_stack + U-space deg4 projection blend0.50 CV7.808350 private-safe` | COMPLETE | 7.044 |
| `scheme2 full249 conservative gate CV7.570920 private-safe` | COMPLETE | 6.858 |
| `scheme1 full249 posterior anchor top4 all_soft CV7.248696 private-safe` | COMPLETE | 6.990 |
| `private-safe UPF-anchor UPF candidates top4 all_soft CV7.17337` | COMPLETE | 7.255 |
| `private-safe full249-anchor UPF candidates top4 all_soft CV7.21697` | COMPLETE | 7.373 |
| `full249 baseline_d_v1 single residual CV 7.910803` | COMPLETE | 7.011 |

This confirms a recurring pattern: local CV improvements aimed at hard wells do
not always move the public LB, and public LB can reward paths that are not the
best local OOF.

### 2.5 Full249 Implementation Details

`full249` is the current deployable tabular baseline. It is not a single
hand-written feature list in the notebook; it is a packaged feature-generation
pipeline plus five LightGBM boosters.

Asset:

```text
/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets
```

Kaggle dataset id:

```text
yiyu0716/rogii-public-train19-lgb5fold-assets
```

Core code paths:

| part | path / function |
|---|---|
| source feature builder | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/public_xgb_train19_source.py` |
| train wrapper | `/root/rogii/cv/public_train19_lgb5fold_repro.py` |
| per-well feature build | `build_well()` around line 631 |
| surface/spatial features | `SurfaceImputer`, `build_surface_feats()` around lines 852-990 |
| trajectory metadata | `build_feats_meta()` around line 1011 |
| dip-field features | `DipField`, `build_feats_dip()` around lines 1131-1278 |
| likelihood/physics PF | `genphys_one()` around line 1679 |
| mode-confidence features | `_add_modeconf_features()` around line 1962 |
| final feature assembly | `add_phys_feats()`, `_build_full()` around lines 2059 and 2119 |
| inference/postprocess hook | `_apply_pp()` around line 2143 |

Training target:

```text
target drift = true hidden TVT - last known TVT
prediction TVT = last_tvt + mean(five fold drift predictions)
```

Input semantics:

- Per target well, the builder reads `horizontal_well.csv` and `typewell.csv`.
- Rows with `TVT_input` present are the known heel / visible prefix.
- Rows where `TVT_input` is missing are prediction rows.
- Hidden-row `GR`, trajectory columns such as `MD/X/Y/Z`, and available
  formation/contact columns are treated as online inputs because they are
  present in the code-competition test files.
- Hidden true `TVT` is never an online input; in training it is used only to
  define the drift target and OOF validation metrics.
- Typewell `TVT/GR/Geology` are used as the reference curve/sequence for GR
  matching, mode generation, and formation-order diagnostics.

The five folds are grouped by well. The local matrix has 3,783,989 rows across
773 train wells. The model is trained as row-wise drift regression, but many
features are per-well constants repeated onto each hidden row, so the model sees
both local row state and whole-well context.

LightGBM parameters from the asset manifest:

```text
learning_rate=0.02
n_estimators=8000
num_leaves=127
min_child_samples=80
subsample=0.8
colsample_bytree=0.6
reg_alpha=1.0
reg_lambda=10.0
max_bin=256
random_state=43
n_jobs=-1
```

Feature-generation flags recorded in the manifest:

```text
LIKPF_MSEED=8
PMF=1
MODESK=1
NMODES=3
MODECONF=1
PNS=48
PNP=400

MULTISCALE=0
POSTERIOR=0
DIPFUSE=0
TRAJ=0
LINMDZ=0
GRFEATS2=0
RATEFEAT=0
SELFCORR=0
```

This matters because "full249" is a specific frozen recipe. Later experiments
should not assume that all optional physics/trajectory modules in
`public_xgb_train19_source.py` were enabled.

Feature build sequence:

1. `build_well()` creates the row-wise hidden matrix for one well: last known
   TVT anchor, MD/Z/XY progress, drilled trend slopes, linear extrapolations,
   raw/smoothed GR, GR-vs-typewell residuals, PF-ANCC/PF-Z, beam paths, NCC/self
   correlation, and fixed TVT-offset GR scans.
2. `SurfaceImputer` and `build_surface_feats()` add dense spatial and formation
   surface features using train-well spatial neighbors and target-well visible
   calibration.
3. `build_feats_meta()` adds trajectory metadata such as inclination proxy,
   azimuth sine/cosine, tortuosity, total MD, and known-interval slope.
4. `DipField` and `build_feats_dip()` add regional/local dip-field estimates and
   their alignment with the target trajectory.
5. `genphys_one()` adds the enabled lightweight likelihood-PF/physical features:
   calibrated/non-calibrated projections, seed dispersion, effective sample
   size, log-likelihood, and roughness.
6. `_add_modeconf_features()` compresses multi-mode candidates into the `mk3_*`
   block: top three paths/weights, gaps, spread, GR margins, and nearest-source
   disagreement against PMF, PF, beam, hybrid, calibrated PF, and uncalibrated
   PF.
7. `_build_full()` merges all blocks, filters the 249 frozen feature columns,
   and writes/uses the cached train or test matrix.

The 249 features break down as follows:

| family | count | examples | evidence role |
|---|---:|---|---|
| anchor/trend/context | 16 | `last_tvt`, `md_since`, `dz`, `dxy`, `frac`, `slp_*`, `ext_*`, `known_len`, `eval_len` | drilled-trend and row-position baseline context |
| GR basic | 5 | `gr`, `gr_m21`, `gr_vs_tw_last`, `gr_na_frac`, `tw_gr_mean` | raw gamma-ray state and typewell amplitude context |
| PF ANCC/Z | 25 | `pf_ancc_d`, `pf_z_d`, `pf_vs_z`, `tdpf*`, `tdpf_gr_*` | particle-filter style TVT proposal and offset-window GR evidence |
| beam candidates | 29 | `beam_*_d`, `beam_mean_d`, `beam_med_d`, `tdbc*`, `tdbc_gr_*` | beam-search GR/path proposals and their GR-score windows |
| NCC/self-correlation | 29 | `sc8_d`, `sc15_d`, `sc25_d`, `sc_ens_d`, `tdsc*`, `tdsc_gr_*` | multi-window typewell/self GR alignment |
| anchor-offset GR scan | 11 | `tda-80` to `tda80` | GR residual under fixed TVT offset hypotheses |
| formation columns | 27 | `tvtF_*_d`, `tvtFw_*_d`, `tvtF50_*_d`, `frm_rmse_*`, `form_*` | direct formation/contact-derived TVT candidates and spread |
| dense/spatial | 8 | `spatial_knn_dist`, `dense_std`, `tvt_dense_d`, `dense_rmse`, `spatial_vs_dense` | train-well spatial imputation and quality |
| PMF | 1 | `pmf_fwd_d` | forward physical/PMF path source |
| surface prior | 14 | `srf_self_d`, `srf_nbrcal_d`, `srf_slope_x`, `srf_slope_y`, `srf_bias` | surface/contact prior and neighborhood calibration |
| trajectory meta | 13 | `m_incl`, `m_az_*`, `m_tort100`, `m_updip_proj`, `m_slope_tvt` | wellbore geometry and trajectory context |
| dip field | 9 | `dipint_d`, `dipcal_d`, `dip_along`, `dip_mag`, `dip_align` | regional dip/field interpolation |
| likelihood PF / physical | 10 | `cal_proj_d`, `noc_proj_d`, `cal_raw_d`, `noc_raw_d`, `seed_std`, `eff`, `loglik`, `rough` | light PF likelihood and calibrated/non-calibrated projections |
| mode candidates | 52 | `mk3_0_d/w`, `mk3_1_d/w`, `mk3_2_d/w`, `mk3_gap*`, `mk3_*_nearest_abs` | top-3 mode hypotheses, weights, margins, and disagreement with other sources |

Full249 should therefore be understood as a broad evidence table:

```text
known-heel anchor / drilled trend
+ GR amplitude and typewell matching
+ PF/beam/NCC proposal paths
+ formation/contact and spatial surface hints
+ trajectory/dip context
+ light likelihood-PF and top-mode uncertainty
-> 5fold LGB predicts hidden drift
```

Its main strength is deployability and feature diversity. Its main weakness is
architecture: final prediction is still point-wise GBDT drift regression. The
GBDT can consume level/shape hints, but it does not enforce a state-space path,
does not remember the previous predicted row, and does not hard-mask physically
bad candidate transitions.

Important full249 CV:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 7.086541 | 5.066018 | 4.955252 |
| 2 | 7.906613 | 5.781657 | 5.393235 |
| 3 | 7.616045 | 5.686316 | 5.066552 |
| 4 | 8.328461 | 5.963891 | 5.813370 |
| 5 | 8.375435 | 6.571147 | 5.193066 |
| OOF | 7.876982 | 5.833680 | 5.292918 |

The full249 raw drift submission scored about `7.093` on public
LB in the alignment audit. Replacing the old 6.903 GBDT/ridgebase with full249
inside the 6.903-style flow scored `6.860` public LB, which is the strongest
evidence that full249 is a better anchor than the old GBDT base even when its
standalone CV is not gold-level.

### 2.6 Full249 Anchor + sg/member Implementation Details

This route was created to keep the useful candidate/member posterior idea while
removing the old strongbase runtime bottleneck.

Training script:

```text
/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py
```

Final asset:

```text
/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001
```

Kaggle dataset id:

```text
yiyu0716/rogii-full249-anchor-sgmember-assets-v001
```

High-level flow:

```text
full249 features
-> full249 5fold LGB base drift
-> use base drift as anchor TVT path
-> generate sg_path candidate pool around anchor
-> cluster candidates by datum/mode
-> score clusters with online sg selector
-> score candidate members with online-common member LGB
-> segmented posterior over top candidate paths
-> create sg_path and member_path sidecar features
-> train final 5fold LGB on 249 + 17 + 29 = 295 features
```

Code map:

| stage | file / function |
|---|---|
| load full249 matrix and OOF anchor | `public_train19_sgpath_member_full249_anchor.py::load_matrix()` |
| build/load sidecars | `public_train19_sgpath_member_full249_anchor.py::build_or_load_sidecars()` |
| candidate pool per well | `sg_path_online_lib.py::build_candidate_pool()` |
| candidate family construction | `live_v2_candidate_generator.py::candidate_records_for_well()` |
| piecewise U candidates | `live_v2_candidate_generator.py::_piecewise_candidates()` |
| level-grid candidates | `live_v2_candidate_generator.py::_level_grid_candidates()` |
| prefix U-rate candidates | `live_v2_candidate_generator.py::_prefix_u_rate_candidates()` |
| formation-contact candidates | `live_v2_candidate_generator.py::_formation_contact_candidates()` |
| self-GR candidates | `live_v2_candidate_generator.py::_selfgr_candidates()` |
| cluster table and selector | `sg_path_online_lib.py::build_cluster_table()`, `score_clusters_with_selector()` |
| segmented posterior | `sg_path_online_lib.py::segmented_posterior_path()` |
| member selector and paths | `member_path_online_lib.py::score_member_candidates()`, `_member_paths_from_scored()` |
| final LGB training | `public_train19_lgb5fold_repro.py::train_lgb_5fold()` |

The route deliberately does not call the old `strong_base_d` generator. In
training, `public_lgb_base_d` is the OOF full249 drift from:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_lgb5fold/oof.npy
```

At test time, the same column is the mean prediction of the five full249 fold
models. This OOF/train vs 5fold-mean/test distinction is the core private-safe
anchor rule.

The script builds a pseudo-test root for training via `ensure_pseudo_root()`.
That lets the online candidate generator read each training well through the
same file layout as Kaggle test, while stripping hidden target-only fields. The
policy recorded in metadata is:

```text
Pseudo-test strips hidden target-only columns; anchor is OOF for train and
must be 5fold-mean full249 prediction for test.
```

Candidate families generated around the full249 anchor:

| family | implementation | what it adds beyond full249 |
|---|---|---|
| `anchor` | exact full249 anchor path in U/TVT context | no-move baseline candidate |
| `piecewise_u` | `U = TVT + Z`, up to 12 sparse knots, endpoint offsets `-24..24`, slope offsets `-0.012/0/0.012`, curvature `-10/0/10` | low-order physical path perturbations rather than row-wise noise |
| `level_grid` | constant and ramp offsets `±6/12/18/24/36 ft` from anchor | explicit datum/mode alternatives |
| `prefix_u_rate` | extrapolate known-heel `U` rate from windows 32/64/128/256/512/all, with rate offsets and optional anchor-shape blend | persistence prior from the visible drilled interval |
| `formation_contact` | use formation top/contact columns or train-space surface prior; calibrate with known heel contact constant/typewell geology; also make anchor-shape variants | stratigraphic-surface candidate path |
| `selfgr` | match hidden GR windows to known GR motifs within nearby TVT bands; direct and anchor-level versions | within-well motif transfer independent of global typewell MAP |

For each candidate path, the generator fits a known-heel GR affine transform:

```text
observed_GR ~= slope * typewell_GR(candidate_TVT) + intercept
```

Then it evaluates hidden GR Huber loss and correlation. It also adds
candidate-specific prefix/path evidence:

- TVT start-gap, rate-gap, and kink costs at windows 16/32/64;
- `F = TVT + Z` start-gap, rate-gap, and kink costs at windows 16/32/64;
- formation/core code jump from the last known point;
- early candidate formation-change and step-down diagnostics;
- candidate distance to formation boundaries;
- relative percentile and robust-z versions of these costs;
- map-difference and anchor-difference versions for candidate comparison.

The candidate set is then trimmed to a diverse top-60: head candidates by GR
score, per-family quota, and level-delta bins. This prevents the candidate pool
from being entirely one GR/PF mode.

Cluster selector:

```text
candidates
-> cluster by mean_level_delta using about 8 ft gap
-> aggregate cluster/family/prefix features
-> score with sg_selector joblib/LGB ensemble
-> tab_score per cluster
```

Important implementation detail: online cluster aggregation tries to avoid
reusing the same evidence under many names. In `sg_path_online_lib.py`, aggregate
columns are filtered to avoid `target/truth/oracle`, same-evidence names such as
`gr`, `pf`, `ncc`, `score`, `rmse`, and direct `formation_contact` labels. The
selector is therefore closer to an online-common/private-safe selector than the
older local experiments that overfit richer candidate tables.

Member selector:

```text
clustered candidates
+ cluster tab_score
+ prefix continuity costs
+ family indicators
+ cluster rank / n_clusters
-> member_selector_online_common_lgb.txt
-> member_tab_score
```

The member selector asset uses 118 features. The feature list includes candidate
rank/posterior/mean-level-delta, prefix TVT/F continuity, relative/z-scored
prefix costs, mapdiff/anchordiff costs, family flags, `tab_score`,
`cluster_rank_by_tab`, and `n_clusters`.

Segmented posterior:

For each well, the route keeps the top 24 candidates and runs a
forward-backward posterior over 64-row segments:

```text
emission = 0.15 * robust_z(candidate_score) - 0.4 * geology_order_cost
transition = continuity penalty + 0.35 * segment-mean jump penalty
transition_sigma = 2.0
jump_sigma = 18.0
temperature = 1.0
```

The posterior returns a weighted mean path rather than hard MAP. That is
intentional: many wells have alias modes where top-1 hard selection is worse
than hedging.

The path is not allowed to replace the anchor freely. It is converted into a
bounded ramped move:

```text
final_proposal = base + 0.64 * clip(posterior_path - base, -12, +12) * ramp
```

The ramp is small near the heel and grows down-well, preserving continuity with
the known interval.

The route creates 17 `sg_*` features:

```text
sg_base_d
sg_prop_d
sg_move_d
sg_abs_move_d
sg_move_x_frac
sg_abs_move_x_frac
sg_abs_move_x_mdsqrt
sg_prop_minus_ext50 / ext200 / extall
sg_prop_minus_pf_ancc / beam_mean / sc_ens / cal_proj / noc_proj
sg_candidate_disagree_std
sg_candidate_disagree_range
```

It also creates 29 `memb_*` features:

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
memb_best_minus_ext50 / ext200 / pf_ancc / beam_mean / sc_ens / cal_proj / noc_proj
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

The `mtw*` paths are segmented posterior paths with different weights on
`member_tab_score`: `0`, `0.25`, `0.5`, `1`, `2`, and `4`. `memb_prop_best_d`
uses the most member-weighted path (`mtw4`), while `memb_prop_mean_d/std/range`
summarize disagreement across all six member-weight settings.

Final ModelB:

```text
249 full249 features
+ 17 sg_path features
+ 29 member_path features
= 295 features
-> final 5fold LGB drift model
-> TVT = last_tvt + predicted drift
```

The final LGB consumes the posterior paths as evidence. The posterior path is
not the final submission by itself. This is important: the route avoids the
catastrophic behavior seen when candidate selectors directly overwrite the path.

Full249-anchor sg/member local CV:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 6.216091 | 4.289410 | 4.498971 |
| 2 | 7.010138 | 4.942271 | 4.971519 |
| 3 | 6.648219 | 4.912992 | 4.478988 |
| 4 | 7.218589 | 4.479136 | 5.660861 |
| 5 | 7.880627 | 6.015260 | 5.091261 |
| OOF | 7.016768 | 4.963687 | 4.959521 |

Training metadata:

```text
elapsed_seconds = 2885.10
lgb_jobs = 96
sg_workers = 64
```

Kaggle visible 3-well runtime:

```text
full249_feature_build_and_filter = 389.40s
base_full249_lgb_predict        = 25.66s
candidate_pool                  = 15.45s
cluster_selector                = 2.97s
member_selector                 = 0.09s
sg/member path features          = 20.88s
final_lgb_predict_and_write      = 8.60s
total                            = 447.33s
```

Runtime interpretation: full249 feature generation is now the bottleneck.
Candidate/member path generation is lightweight once the anchor and full249
features exist.

### 2.7 Important Asset Index

The following assets are the ones that matter most for continuing from the
current state:

| asset root | feature count | local CV / role |
|---|---:|---|
| `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` | 295 | CV `7.016768`; full249 anchor + sg/member, no strongbase |
| `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets` | 249 | CV `7.876982`; frozen full249 raw drift LGB 5fold |
| `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` | 295 | CV `6.699169`; old strongbase semantics + online-common member path asset |
| `/root/rogii/datasets_upload/rogii-public-train19-sgpath-lgb5fold-assets` | 266 | CV `6.770537`; full249 + online sg_path, strong local but poor LB |
| `/root/rogii/datasets_upload/rogii-public-train19-sgpath-cheapbase-v002-assets` | 266 | CV `7.670771`; cheaper anchor -> sg_path -> ModelB |
| `/root/rogii/datasets_upload/rogii-upflevel-sgpath-modelb-assets-v001` | 276 | CV `7.497241`; full249 + UPF-level + sg_path |
| `/root/rogii/datasets_upload/rogii-full249-upflevel-lgb5fold-assets-v001` | 259 | full249 + 10 UPF-level sidecar |
| `/root/rogii/datasets_upload/rogii-full249-ridgestack-v001-assets` | 249 | CV `7.866584`; positive component ridge stack |
| `/root/rogii/datasets_upload/rogii-full249-baseline-residual-single-v001-assets` | 278 | CV `7.910803`; residual-baseline experiment |

### 2.8 LB Submission: Scheme2 Full249 Conservative Gate

Submission identity:

| item | value |
|---|---|
| message | `scheme2 full249 conservative gate CV7.570920 private-safe` |
| Kaggle ref | `54670586` |
| submission time UTC | `2026-07-14 03:24:49.500` |
| local semantic CV | `7.570920` |
| public LB | `6.858` |
| status | `COMPLETE` |
| kernel path | `/root/rogii/code/kaggle_kernel_rogii-full249-conservative-gate-v001` |
| summary file | `/root/rogii/code/kaggle_kernel_rogii-full249-conservative-gate-v001/submission_summary.json` |

This is the best recorded full249-lineage public LB row in the July 14 audit,
slightly ahead of `full249 raw replaces 6.903 GBDT ridgebase wscan CV7.497052`
at public LB `6.860`.

High-level flow:

```text
official test files
-> build full249 249 features online
-> full249 5fold LGB predicts base drift
-> online UPF-level sidecar: 10 features from four U-space PF families
-> full249+UPF 5fold LGB predicts an UPF-level candidate
-> sg_path proposal anchored on full249_upf_base_d
-> UPF+sg_path ModelB predicts another candidate
-> conservative candidate gate compares 4 candidate paths
-> output full249 anchor unless another candidate wins strongly
```

The four candidate paths are:

| candidate | source | role |
|---|---|---|
| `full249` | raw full249 5fold LGB base drift | conservative anchor and fallback |
| `upf_level` | full249 + 10 UPF-level LGB output | PF-level-informed tabular path |
| `sg_prop` | sg_path proposal using `full249_upf_base_d` as anchor | candidate-path/proposal branch |
| `upf_sg_modelb` | full249 + UPF-level + sg_path ModelB | stronger candidate consumer branch |

UPF-level sidecar:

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

UPF families used online:

| family | particles | seeds | prior | tau | obs power | note |
|---|---:|---:|---:|---:|---:|---|
| `struct` | 120 | 16 | 1/6 | 3.0 | 1.00 | structural PF |
| `softobs` | 300 | 32 | 1/6 | 3.0 | 0.55 | softer GR observation |
| `rate075` | 120 | 16 | 1/3 | 8.0 | 0.60 | reduced rate-noise family |
| `starttight` | 120 | 16 | 1/3 | 8.0 | 0.60 | tighter early segment / start prior |

The UPF sidecar is level-oriented. It compresses many PF seed paths into a path,
a level, conflict-vs-full249/PF-ANCC terms, mode spread/range/entropy, top-mode
probability, and a near-tie detector for 10-25 ft separated modes.

Conservative gate scoring:

For each well and each candidate, the kernel computes three private-safe costs:

```text
traj_cost:
  segment-level path-rate persistence and consistency with drilled dz/md

gr_cost:
  hidden GR mismatch after known-heel affine calibration of typewell GR

support_cost:
  distance to candidates from other evidence families
```

The costs are robust-z normalized and combined as:

```text
score = 0.5 * traj_cost_z + 1.0 * gr_cost_z + 0.2 * support_cost_z
```

Lower score is better. The gate starts from the `full249` anchor. It only
deviates from full249 if all conservative conditions pass:

```text
top_candidate != full249
margin_vs_full249 >= 0.75
top_gap >= 0.05
wins_against_full249 >= 1 among traj/gr/support costs
```

If the gate fires:

```text
move = 0.70 * clip(chosen_candidate - full249, -6 ft, +6 ft)
final_drift = full249 + move
```

If the gate does not fire:

```text
final_drift = full249
```

Private-safe statement recorded in the kernel:

```text
Online uses only official test horizontal/typewell visible columns, hidden GR,
known TVT_input heel calibration, pretrained OOF-trained model assets, and no
hidden target.
```

Why scheme2 mattered:

- It did not hard-overwrite the anchor with a candidate MAP.
- It treated full249 as the default and required a candidate to prove itself.
- It used three evidence types at the gate: trajectory physics, known-heel GR
  calibration, and cross-candidate support.
- It was public-LB aligned: local CV `7.570920` was not the best local CV, but
  public LB `6.858` was one of the best full249-lineage submissions.

Known limitation:

The gate is still mostly a conservative overlay. It does not solve the full
candidate-selection problem; it prevents many bad candidate moves and only
allows small capped improvements. That is why its local CV is not as low as
full249-anchor sg/member, but its public LB was better aligned.

### 2.9 Full249 Candidate Correlation Audit

Source document:

```text
/root/rogii/documentation_package_20260714/FULL249_CANDIDATE_CORRELATION_20260714.md
```

Source artifact roots:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/semantic_candidate_posterior_v1/full249_candidate_spearman_20260714
/root/rogii/cv/artifacts/stride_full249_correlation_audit
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/candidate_space_cnn_v1/corr_1d_raw_posterior_vs_full249_20260714
```

The main conclusion is that many "different" candidates are still highly
correlated with full249. They may improve local CV by moving hard wells, but
they are not independent enough to be treated as truly new evidence.

Full249 vs semantic candidate paths, row level:

| candidate | family | row Spearman vs full249 | row Pearson vs full249 | mean abs delta ft |
|---|---|---:|---:|---:|
| `full249` | GBDT | 1.000000 | 1.000000 | 0.000000 |
| `sg_prop` | sg_path | 0.916881 | 0.940783 | 3.463015 |
| `upf_sg_modelb` | GBDT + PF + sg_path | 0.952915 | 0.963111 | 2.479911 |
| `upf_level` | PF-level | 0.975935 | 0.981263 | 1.676927 |

Full249 vs semantic candidate paths, well-mean level:

| candidate | well-mean Spearman vs full249 | well-mean Pearson vs full249 | well-mean abs delta ft |
|---|---:|---:|---:|
| `full249` | 1.000000 | 1.000000 | 0.000000 |
| `sg_prop` | 0.920575 | 0.946163 | 2.919407 |
| `upf_sg_modelb` | 0.958758 | 0.970845 | 1.907748 |
| `upf_level` | 0.981704 | 0.986841 | 1.188665 |

Pairwise row Spearman among semantic candidates:

| pair | Spearman |
|---|---:|
| `full249` vs `sg_prop` | 0.916881 |
| `full249` vs `upf_sg_modelb` | 0.952915 |
| `full249` vs `upf_level` | 0.975935 |
| `sg_prop` vs `upf_sg_modelb` | 0.974074 |
| `sg_prop` vs `upf_level` | 0.936268 |
| `upf_sg_modelb` vs `upf_level` | 0.973595 |

Broader alternative-method correlation snapshot:

| method | pred Spearman vs full249 | RMSE | level | swing | interpretation |
|---|---:|---:|---:|---:|---|
| `sgpath_member_posterior` | 0.918741 | 6.699169 | 4.860646 | 4.610096 | strongest local alternative, still moderately correlated |
| `full249_upf_sg_path` | 0.952915 | 7.497243 | 5.408573 | 5.191916 | useful but close to full249 |
| `full249_into6903_raw` | 0.975409 | 7.497052 | 5.610368 | 4.972882 | very correlated; works through 6.903 structure |
| `full249_upf_level10` | 0.975935 | 7.574491 | 5.483704 | 5.225122 | level gain but very close to full249 |
| `sgpath_cheapbase_v002` | 0.964762 | 7.670774 | 5.633151 | 5.206571 | cheaper but not independent enough |
| `full249_ridgestack` | 0.999426 | 7.866584 | 5.824493 | 5.287573 | nearly identical to full249 |
| `level_shape_hybrid_top200` | 0.999522 | 7.870237 | 5.834091 | 5.282424 | almost no new prediction space |
| `1D-CNN raw posterior` | 0.941750 row Spearman | 7.880435 | not listed | not listed | weakly different, not stronger than full249 |

Interpretation:

- `sg_prop` and `sgpath_member_posterior` are the most meaningfully different
  among the useful full249-adjacent branches.
- `upf_level`, `full249_into6903_raw`, and ridge-stack variants are useful
  engineering branches but are very close to full249 in prediction space.
- A new route should not be judged only by CV. It should also be checked for
  prediction correlation and error correlation against full249; otherwise it may
  be another full249-shaped correction that only repairs local hard wells.
- This supports the current project principle: look for harder and more
  independent candidate-specific evidence, not another GR/PF/GBDT echo of the
  same path.

## 3. Methods That Helped

### Engine E Level-Consensus PF

Raw PF sources look mediocre alone, but their processed per-well level consensus
is useful.

Raw Engine-E source diagnostics:

| source | RMSE | level | swing |
|---|---:|---:|---:|
| P0PF `struct_hybrid_revert:pf_scale_3` | 10.5696 | 7.9327 | 6.9848 |
| softobs055 `pf_scale_3` | 10.1981 | 7.5162 | 6.8927 |
| rate075 `pf_scale_8` | 9.5701 | 7.0894 | 6.4287 |
| rate075_starttight `pf_scale_8` | 9.0998 | 6.5759 | 6.2899 |

Processed facts:

| object | RMSE | level | swing |
|---|---:|---:|---:|
| Engine E `p0_chord` single source | 8.2638 | 6.3659 | 5.2693 |
| Engine E `LEVEL + p0 demean shape` | 8.1462 | 6.2125 | 5.2693 |
| strict 6.903 OOF anchor | 8.0364 | 6.2125 | 5.0979 |

Takeaway: do not judge Engine E by raw PF RMSE. Its value comes from source
diversity, ridge blending, F-rect/chord processing, and per-well mean consensus.

### UPF/PF-Level As Tabular Sidecar

The cached UPF-level experiment compressed four PF families into 10 level-side
features:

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

Result:

```text
full249 5fold:              7.876972 / level 5.834091 / swing 5.292451
full249 + UPF-level gap6:   7.574874 / level 5.483799 / swing 5.225578
delta:                     -0.302097 / level -0.350292 / swing -0.066873
```

This is one of the clearest full249-side gains. It works mainly as level/conflict
evidence, not as a shape model.

### sg_path As Feature Generator

`sg_path` is useful when treated as a proposal/evidence feature block, not as a
hard final overwrite.

Candidate families include:

```text
anchor
piecewise_u
prefix_u_rate
level_grid
selfgr
formation_contact
```

The best deploy-safe `full249 + UPF-level + sg_path` result:

```text
full249 + UPF-level:            7.574492 / level 5.483703 / swing 5.225122
full249 + UPF-level + sg_path:  7.497241 / level 5.408573 / swing 5.191916
delta:                         -0.077251 / level -0.075130 / swing -0.033206
```

### Member Posterior Path Features

Member posterior is useful after candidate generation, but it should be consumed
as row-wise path features by LGB rather than directly replacing the path.

Best old local sidecar:

```text
full249 + sg_path:                         6.770537
+ member_lgb posterior path features:      6.666485
```

Online-common version:

```text
online-common member selector path:        6.699169
```

Important observation: the old 137-feature member selector could be compressed
to 118 online-common features with almost no selector-quality loss. This solved
a deployability blocker, but the old strongbase anchor still blocked runtime.

### U-Space Deg4 Projection And Bounded HMM

U-space means:

```text
F = TVT + Z
TVT = F - Z
```

The useful physical wrapper is to fit a smooth low-order path in `F(MD)` and
blend it back with the model path.

Best HMM/U-space sidecar:

| method | RMSE | level | swing |
|---|---:|---:|---:|
| full249 base | 7.876971 | 5.834091 | 5.292452 |
| raw HMM | 16.521524 | 13.498792 | 9.525931 |
| HMM fixed blend only | 7.814067 | 5.786214 | 5.251606 |
| fixed HMM + U-space | 7.780127 | 5.809403 | 5.175056 |
| heatmap-gated HMM + U-space | 7.762549 | 5.799807 | 5.159399 |

Takeaway: raw HMM is not a path selector. It is useful only as a bounded
correction direction, with U-space projection doing much of the shape cleanup.

### Candidate Pool Diversity

Candidate-bank oracle results show that the candidate space is not the main
bottleneck:

| oracle/diagnostic | CV |
|---|---:|
| candidate bank oracle | 4.026106 |
| per-segment oracle | 1.974152 |

This is important: many experiments fail because the selector cannot identify
the right candidate, not because no good candidate exists.

## 4. Methods That Did Not Land

### Hard Candidate Selection, LTR Top-1, And MAP

Repeated experiments showed the same pattern:

```text
candidate pool contains good paths
-> oracle CV is strong
-> truth-free selector cannot reliably pick them
```

Failure modes:

- GR/typewell residual evidence is too correlated with existing PF/GR evidence.
- Eagle Ford rhythmic carbonate/marl motifs create alias modes that match GR
  similarly but sit at different datum levels.
- Top-1/MAP selection catastrophically chooses wrong datum modes.
- Posterior/soft blending is safer than hard selection, but the gains are small
  unless the evidence is truly independent.

Segment replay Fold1 was especially diagnostic:

| path | RMSE |
|---|---:|
| segment oracle | 1.974152 |
| full249 Fold1 anchor | 7.086583 |
| segment posterior/MAP variants | 19+ |

Top3 hit was only about 0.12, with catastrophic rate about 0.36. This proves the
selection evidence, not the candidate cache, was the failure.

### Visible-Prefix Candidate Overlay

The visible-prefix overlay design was private-safe and structurally reasonable,
but in practice too weak.

| anchor | anchor CV | best overlay CV | gain | mean abs move |
|---|---:|---:|---:|---:|
| full249 | 7.876972 | 7.866869 | -0.010103 | 0.023 ft |
| upf_sg ModelB | 7.497241 | 7.489011 | -0.008230 | 0.025 ft |
| sg_prop | 7.453639 | 7.443384 | -0.010255 | 0.030 ft |

Conclusion: visible-prefix replay as implemented produced a tiny safe nudge, not
a real mode selector.

### Strongbase Runtime Stack

The faithful strongbase stack is too slow for robust deployment:

```text
full249/public feature build
+ rawPFmean_current_hinge_softGR2 strongbase
+ sg_path/member features
+ final LGB
```

The strongbase component recomputes Engine-A posterior PF, motion PF selector,
level-consensus PF, smoothers, hinge/softGR2, etc. This duplicated much of the
heavy inference just to provide an anchor.

Also, the Kaggle P100 torch PF path fell back to numpy due to:

```text
CUDA error: no kernel image is available for execution on the device
```

So GPU was not a reliable rescue for that route.

### Single-PF Collapse

Collapsing Engine-E level PF diversity into one true PF was not near-lossless.

| variant | RMSE | level | swing |
|---|---:|---:|---:|
| cached strongbase reference | 7.962373 | 6.116412 | 5.097931 |
| reconstructed no-soft current | 7.969254 | 6.125366 | 5.097931 |
| best 3-source diagnostic | 7.947114 | 6.110476 | 5.081211 |
| best true single-PF | 8.097975 | 6.291923 | 5.097931 |

The loss is mostly level, so preserving source diversity matters.

### PF Seed Cuts

Engine-A seed reductions often looked cheap locally but were not reliable on LB.
The old 6.903 line also showed large run-to-run LB variance. Reducing seeds is
therefore a runtime lever, not a trusted score-preserving improvement.

### Residual Target Architecture

Residual training around a conservative physical baseline was implemented, but
did not improve full249.

| model | CV | level | swing | note |
|---|---:|---:|---:|---|
| full249 reference | 7.87697 | 5.83409 | 5.29245 | baseline |
| single residual | 7.91080 | 5.86569 | 5.30797 | worse pooled CV |
| level+shape split | 10.79926 | 8.25657 | 6.96083 | level head failed |
| baseline_d alone | 15.670 | not listed | not listed | too weak |

The architecture is useful infrastructure, but it needs a stronger physical
baseline or a true state-space wrapper.

### Deep Models On Full249 Feature Canvas

Direct neural models on full249-style feature canvases did not beat GBDT:

| model | RMSE | level | swing |
|---|---:|---:|---:|
| well CNN | 12.6528 | 10.0849 | 7.6412 |
| ImageNet ResNet18 frozen | 10.0031 | 7.7377 | 6.3396 |
| ImageNet feature-canvas ResNet18 | 9.5189 | 7.2211 | 6.2020 |
| residual-calibrated feature canvas | 9.2086 | 6.9974 | 5.9861 |

Candidate-space CNN was better as a weak posterior source:

| model | CV |
|---|---:|
| 1D-CNN monitor-best blend | 7.679450 |
| 2D-CNN monitor-best blend | 7.740075 |
| 1D-CNN fixed alpha=0.10 | 7.788549 |
| raw/MAP CNN posteriors | often worse, up to 9-10+ |

Conclusion: neural nets are not currently a replacement for tabular/physics
evidence. They can be weak posterior features if bounded conservatively.

### Formation-Contact As Raw XY KNN

Formation/contact evidence is conceptually important but not solved.

Diagnostic:

| mode | base RMSE | best formation-contact RMSE | gain | positive wells |
|---|---:|---:|---:|---:|
| self surface allowed | 6.061007 | 0.409747 | +5.651260 | 99.74% |
| exclude-self/deploy proxy | 6.061007 | 11.352860 | -5.291852 | 34.41% |

Interpretation:

- same-well formation surfaces are near-oracle;
- deploy-style train-space XY KNN surface transfer is too noisy;
- scalar known-heel contact offset cannot fix local dip/slope mismatch.

The right framing is a deployable stratigraphic surface posterior:

```text
train-space surface prior
+ target-prefix residual calibration
+ smooth U-space physical constraint
+ visible-prefix replay likelihood
```

Not a naive "which formation name is this?" selector.

## 5. Public Code And Public-Only Lessons

Public LB 7.2-ish rebuilds and later public kernels often use:

```text
SP45/Ravaghi-style PF projection
+ pretrained LGB / lik-PF branch
+ public blend
+ guarded contact override
+ gold or visible-prefix public calibration overlay
```

These ideas explain public-LB gains, but several are not clean private-safe:

- guarded contact override can fire on visible public wells in ways that do not
  have honest OOF analogues;
- Gold/visible-public calibration is public-test-specific;
- some public pretrained replay numbers are in-sample or replay-optimistic.

Public rebuild local facts:

| public object | RMSE | level | swing | trust note |
|---|---:|---:|---:|---|
| SP45 projection deg4 blend0.75 | 9.3166 | 7.3393 | 5.7388 | honest-ish branch A |
| fleongg pretrained asset replay | 5.1582 | 3.6743 | 3.6203 | optimistic replay |
| public blend with pretrained replay | 7.2309 | 5.5619 | 4.6206 | replay number |
| fleongg honest 3LGB 5fold OOF | 9.2382 | 7.1252 | 5.8802 | more trustworthy |
| public blend with honest OOF | 9.1440 | 7.1676 | 5.6779 | honest generalization reference |

Conclusion: borrow private-safe structural ideas, such as U-space projection,
bounded posterior mixture, heatmap/HMM sidecars, and candidate evidence design.
Do not treat public-specific overrides as private-safe score proof.

## 6. Important Observations And Failure Modes

### 6.1 Level Remains The Main Bottleneck

Shape/swing tweaks can move CV by 0.01-0.10, but leaderboard jumps toward 5.x
require solving level/mode selection. The best improvements from full249+UPF
and sg/member mostly reduce level.

### 6.2 Candidate Selection Is The Hard Problem

The system repeatedly finds good oracle paths, especially with segment-level
candidates. It cannot reliably identify them without truth.

This means future work should not be "more candidate paths" unless those paths
come with genuinely new falsification evidence.

### 6.3 GR/PF Evidence Is Saturated

Many failed selectors are just different expressions of the same evidence layer:
hidden GR residual, PF likelihood, typewell correlation, beam/NCC score, or
small geometry smoothness terms.

Because rhythmic Eagle Ford motifs can alias across datum bundles, GR-like
evidence alone cannot reliably decide between near-tied modes.

### 6.4 Public LB And Local CV Often Disagree

Recent examples:

- full249/UPF/sg_path can improve local CV materially but not necessarily LB.
- Some conservative gates help hard CV wells but do not move public LB much.
- Public-only contact/Gold/visible-prefix behavior can improve LB while lacking
  honest OOF support.

Likely reason: public visible/scored wells are not the same distribution as the
hard OOF wells; local CV gains often come from hard-well repair, while public LB
may mostly contain easier or different failure modes.

### 6.5 Runtime Is A First-Class Constraint

The expensive stages are:

- full249/public feature build, especially phys/lik-PF;
- old strongbase PF/hinge/level-consensus recomputation;
- not member selector or final LGB inference.

The latest full249-anchor sg/member route is viable because it removes the old
strongbase. The route still spends most time in full249 feature generation.

### 6.6 Full249 Is Deployable, But Its Training Lineage Needs Care

Runtime exactness for full249 was checked under a native pseudo-root harness and
passed in deny mode, but the full outerfold training lineage is not yet certified
as fully honest. Static scans found no critical opaque ancestor, but many
features require outerfold rebuild/inner-OOF treatment for a strict honesty
certificate.

This does not invalidate the deployable full249 models for submission work, but
it matters if using full249 as the foundation for a rigorous new research line.

## 7. Recommended Next Direction

The next useful work should not be small PF seed/gate/constant tuning. It should
add evidence that is:

- harder: can exclude a wrong candidate by a verifiable fact;
- more independent: not another GR/PF residual in disguise;
- candidate-specific: distinguishes candidate A/B/C, not just "well is hard";
- private-safe: computable on real private test without hidden truth, with OOF
  training semantics.

Most promising directions:

1. Build a deployable formation/U-surface posterior:
   train-space surface prior + target-prefix residual slope correction + smooth
   U-space path + visible-prefix replay likelihood.
2. Treat candidate choice as posterior mixture, not hard MAP. If two 10-25 ft
   modes are near-tied, output posterior mean/hedge instead of forcing a winner.
3. Use state-space/path wrappers only after emissions are candidate-specific
   enough. A Viterbi/HMM wrapper cannot fix bad emissions.
4. Keep `full249 anchor + sg/member` as the current deployable research base,
   because it is fast enough and already captures much of the member posterior
   benefit without strongbase.
5. Preserve the old 6.903 locked score as a final-pick reference; do not expect
   exact reruns to recover it.

## 8. Key Files And Artifacts

Core handoffs:

- `/root/rogii/HANDOFF_CURRENT_SIMPLIFY_20260706.md`
- `/root/rogii/HANDOFF_GPU_LEVEL_20260628.md`
- `/root/rogii/HANDOFF_20260710_PUBLIC_TRAIN19_SGPATH_MEMBER_POSTERIOR_FEATURES.md`
- `/root/rogii/HANDOFF_20260712_ONLINE_COMMON_MEMBER_POSTERIOR.md`
- `/root/rogii/HANDOFF_20260712_FULL249_UPF_LEVEL_V1.md`
- `/root/rogii/HANDOFF_20260712_FULL249_UPFLEVEL_SGPATH_V1.md`
- `/root/rogii/HANDOFF_20260712_FORMATION_CONTACT_ANALYSIS.md`
- `/root/rogii/HANDOFF_20260715_FULL249_HMM_USPACE_HEATMAP_SIDECAR.md`
- `/root/rogii/HANDOFF_20260715_V34_FULL249_HONEST_ANCHOR_PACKAGE.md`

Latest full249-anchor sg/member assets:

- training script: `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py`
- asset folder: `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001`
- final summary: `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001/final_summary.csv`
- Kaggle kernel: `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgmember-submission-v001`
- Kaggle output log: `/root/rogii/kaggle_outputs/full249_anchor_sgmember_submission_v001/rogii-full249-anchor-sgmember-submission-v001.log`

Useful experiment artifacts:

- UPF-level: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/upf_level_fold1_v1`
- UPF sg_path: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/upflevel_sgpath_v1`
- member posterior features: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/sgpath_member_posterior_features_v1`
- HMM/U-space: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full249_hmm_sidecar_v1`
- candidate-space CNN: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/candidate_space_cnn_v1`
- formation diagnostics: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/formation_contact_diag_v1`
