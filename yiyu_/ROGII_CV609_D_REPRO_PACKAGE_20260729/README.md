# ROGII CV6.093588 D: Reproduction and Deployment Guide

## 1. Scope

This package documents and reproduces the exact model submitted as:

```text
Kaggle kernel: yiyu0716/rogii-cv609-d-geo5-v001
Kernel version: 1
Submission reference: 55069756
Recipe: D_fg2m2_gsne_warp_hmm_m2_winsor_cubic_noU
Previously declared formal OOF CV: 6.093587739803292 ft
```

> **Audit status (2026-07-29): QUARANTINED as strict Geo5 OOF.** The deployed
> Kernel is Private-safe, but the UPF donor cloud is not held-fold-honest and
> the standalone WARP / GSN-v3.1 OOF assets do not match the deployed learned
> assets. Read `docs/HANDOFF_20260729_CV609_D_LEAKAGE_AUDIT.md` before using the
> reported CV or retraining this chain.

The package supports two different reproduction goals:

1. **Final-CV reproduction from the frozen historical OOF arms.** This is the fastest
   numerical audit. It reruns the final held-fold fitting and must reproduce
   `6.093587739803292` exactly within floating-point tolerance.
2. **End-to-end model reconstruction and inference.** This rebuilds the M2
   nested sidecar, trains the enhanced 354-feature LightGBM arm, regenerates
   the other four arms, and runs the exact Kaggle inference script.

Do not confuse the formal outer-crossfit CV with the deployment diagnostic:

```text
Formal held-fold joint-weight+cubic OOF: 6.093587739803292
Full-fit deployment-parameter diagnostic: 6.013569611958070
```

`6.093587739803292` reproduces the previously declared crossfit result, but the
2026-07-29 audit found that its input arms do not satisfy strict Geo5/deployment
identity. The lower number fits the final weights and cubic coefficients on all
OOF rows and is used only to choose the fixed inference parameters; neither
number should currently be promoted as an unbiased strict-Geo5 estimate.

## 2. Canonical validation protocol

The intended validation protocol uses the fixed five-fold map:

```text
geo_kmeans_5fold.csv
SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
773 wells
3,783,989 unknown-tail rows
```

The split unit is the well. Rows from one well never appear in both the train
and validation sides of a fold. Learned path sidecars used by a downstream
model are generated with outer/inner exclusions described in Section 6.

The row order is canonical and must never be inferred from directory listing
order. Every arm must align to the same sequence of competition IDs. The
compact frozen file stores the target, fold, and integer well code in this
order.

## 3. Final architecture

The prediction is made in drift space. For an unknown row `i` in well `w`:

```text
anchor(w) = last finite TVT_input in the horizontal well
drift_i   = TVT_i - anchor(w)
TVT_hat_i = anchor(w) + final_drift_i
```

Five drift arms are produced:

| Arm | Meaning | Full-fit weight |
|---|---|---:|
| `FG2-M2` | 354-feature FG2-NUPF-A2 LightGBM with M2 evidence | 0.3662904769734717 |
| `GSN-ensemble` | Five v3.1 and five v3.51 GeoSteerNet models | 0.43484296933348904 |
| `WARP` | Five-fold WARP path ensemble | 0.06569213900623577 |
| `HMM` | Typewell-conditioned forward-backward path posterior | 0.020894951902337238 |
| `M2-direct` | GR-free local-linear geological drift field | 0.11227946278446634 |

The five weights are non-negative and sum to one.

### 3.1 Row-wise robust arm clipping

For each row, let `a_i` be the five arm values. Compute:

```text
median_i = median(a_i)
spread_i = standard_deviation(a_i)
lower_i  = median_i - 1.25 * spread_i
upper_i  = median_i + 1.25 * spread_i
clipped_arm_ji = clip(arm_ji, lower_i, upper_i)
```

This is cross-arm, row-local Winsorization. It does not use target values.

### 3.2 Convex blend and odd cubic calibration

```text
v_i = sum_j weight_j * clipped_arm_ji

final_drift_i = c1 * v_i + c2 * v_i * abs(v_i) + c3 * v_i^3
```

The deployed full-fit coefficients are:

```text
c1 =  1.08009625957934
c2 = -0.002042191246955748
c3 =  0.00009854689227802756
```

There is no U projection and no target-dependent router in this version.

## 4. Arm details

### 4.1 Enhanced FG2-NUPF-A2-M2 arm

This is a five-fold LightGBM regressor with 354 input columns:

```text
249 full249 base features
 26 FG2 formation-marker and surface-consistency features
 10 nested UPF posterior features
 49 nested A2 path/consensus features
 20 strict nested M2 path/disagreement features
---
354 total
```

LightGBM parameters:

```text
objective          regression
metric             rmse
learning_rate      0.02
n_estimators       8000 maximum, early stopping 200
num_leaves         127
min_child_samples  80
subsample          0.8, frequency 1
colsample_bytree   0.6
reg_alpha          1.0
reg_lambda         10.0
max_bin            256
random_state       43 + fold
```

The 26 FG2 features contain six ordered formation marker offsets and five
thicknesses, followed by six surface gaps, four gap statistics, and five
thickness residuals. Marker estimates come from an ordered typewell marker
decoder. Surface estimates come from train-derived local planes in XY.

The 10 UPF features expose the posterior path, posterior level, differences
against the full249/PF anchors, mode spread/range, entropy, top probability,
top-two separation, and a near-tie indicator.

The 49 A2 features describe full249, WARP, HMM and STRIDE paths, their
consensus and disagreement. They are generated under the same outer-fold
semantics as the downstream LightGBM.

The 20 M2 features are:

```text
m2_path_d
m2_minus_{full249,warp,hmm,stride,upf_path,cons_whs_mean,cons_all_mean}
abs_m2_minus_{same seven sources}
blend035_full249_m2
blend035_minus_full249
blend035_minus_cons_whs_mean
src_stack_m2_std
src_stack_m2_range
```

The fixed auxiliary blend is `0.65 * full249 + 0.35 * M2`. This blend is an
input feature only; it is not the final prediction formula.

The direct OOF RMSE of this 354-feature arm is `6.956319808959961`.

### 4.2 GSN ensemble

The GSN arm combines ten convolutional cost-map models:

```text
GeoSteerNet v3.1:  five folds
GeoSteerNet v3.51: five folds
```

The network outputs are averaged in cost-map/SDF space before decoding. The
kernel uses a dual decode made from a low-penalty Viterbi path and an argmin/SG
path. The anchor is the last visible `TVT_input`, never hidden TVT. Missing
decoded rows fall back to persistence (`drift=0`).

On a Kaggle P100 with a PyTorch wheel that does not contain sm_60 kernels, GSN
runs on CPU. This changes runtime but not the feature semantics.

### 4.3 WARP

WARP is loaded from `warp_raw_bundle.pt` and averages five fold models. It
uses horizontal-well trajectory/GR and typewell evidence to predict a drift
path. The bundle is a fixed train-derived asset; test inference does not fit
against hidden TVT.

### 4.4 HMM

The HMM builds a typewell-conditioned hidden path lattice for every test well.
State dimensions describe position/rate alternatives. Emission terms compare
the visible horizontal-well evidence with the typewell, while OU-like
transitions regularize rate changes. A forward-backward pass produces the
posterior mean TVT path. The submitted kernel uses a Numba CUDA implementation
when available and a memory-bucketed execution plan.

### 4.5 M2 direct

M2 is deliberately GR-free. It learns a local geological drift field from the
773 training wells:

```text
TVT(row) = anchor + cumulative_sum(kappa * (-dZ + c_hat_segment))
```

`c_hat_segment` is obtained by local-linear ridge interpolation over nearby
donor-well segment fields. A directional projection, distance bins, lateral
position attenuation and a local formation-surface committee determine the
effective correction. At test time all training wells are donors. For honest
OOF, the validation fold is excluded from donor fields, formation surfaces,
and kappa fitting.

M2 is valuable despite a weaker standalone score because it is generated from
geometry rather than GR matching and therefore contributes lower-correlated
errors.

## 5. Fast exact reproduction of CV6.093588

Create an environment and run:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-lock.txt
python verify_package.py
python reproduce_final_oof.py
```

Expected terminal metrics:

```text
fold 0  6.580027430733
fold 1  5.762210932791
fold 2  5.198284430625
fold 3  6.479082140659
fold 4  6.351896262443
overall 6.093587739803292
```

The script writes:

```text
reproduced_d_outer_oof.npy
reproduced_cv_report.json
```

It fails if the CV differs by more than `1e-8` or if the reconstructed OOF
differs from the frozen expected OOF by more than `1e-5` on any row.

## 6. Historical OOF reconstruction (audit-quarantined)

The commands below assume the project is rooted at `/root/rogii`. Either use
that path or update the `ROOT` constants in the copied research scripts.

### 6.1 Required raw data

Place the accepted competition data at:

```text
/root/rogii/datasets/rogii-wellbore-geology-prediction/
```

It must contain train horizontal wells, train typewells, test files, and
`sample_submission.csv`.

### 6.2 Required upstream row-aligned blocks

Before training D, construct these existing project assets:

```text
cv/artifacts/public_train19_lgb5fold_20260709/
OOF/upf10_nested_geo5_20260726/
OOF/full249_whs_a2_nested_geo5_20260724/
OOF/full249_fg2_geo5_20260726/
OOF/full249_fg1_fold0_geo5_20260726/
OOF/full249_fg234_fold0_geo5_20260726/
```

The code needed by the final trainer is included under `code/cv/`. The
deploy-ready archive also contains the trained inference assets. Large
intermediate training matrices are intentionally not duplicated in this
source package; regenerate them from competition data or transfer the above
directories from the project asset store.

### 6.3 Build strict nested M2

```bash
cd /root/rogii
python cv/build_m2_nested_geo5_20260729.py --workers 6
```

This creates one fold-out path and ten pair-exclusion paths. For an outer fold
`k` and inner fold `j`, training rows in inner fold `j` use an M2 fit excluding
both `k` and `j`. Validation rows of outer fold `k` use the ordinary fold-out
fit excluding `k`. The global ANCC fallback is refit after each exclusion.

Expected output:

```text
OOF/cv62_m2_bc_ablation_geo5_20260729/m2_nested/
  foldout.npy
  pair_0_1.npy ... pair_3_4.npy
  m2_nested_by_outer.npy   # shape [5, 3,783,989]
  SUMMARY.json
```

### 6.4 Train the five enhanced LightGBM folds

Run folds in parallel only if memory permits. A conservative command is:

```bash
for fold in 0 1 2 3 4; do
  python cv/train_fg2_nupf_a2_m2_onefold_20260729.py \
    --fold "$fold" --threads 25
done
```

Expected fold RMSE values are approximately:

```text
fold0 7.232179
fold1 6.680113
fold2 6.276944
fold3 7.146014
fold4 7.397824
pooled 6.956320
```

### 6.5 Generate the other four OOF arms

Use the bundled source scripts:

```text
code/cv/gsn_v31_honest_oof_20260726.py
code/cv/gsn_v351_honest_oof_geo5_20260728.py
code/cv/gsn_v31_v351_map_ensemble_oof_geo5_20260728.py
code/cv/oof_exp265_blend_geo_kmeans_20260723.py
```

The required final row-aligned files and reference SHA256 values are recorded
in `results/SUMMARY.json`. A different SHA256 means the arm is not the one used
to report CV6.093588, even if its standalone CV is similar.

### 6.6 Fit the final held-fold layer

```bash
python cv/cv62_m2_bc_postprocess_geo5_20260729.py --variant d
```

For each held fold, the script:

1. computes row-wise five-arm Winsor limits without targets;
2. fits non-negative weights summing to one on the other four folds;
3. profiles the odd cubic coefficients on those same training folds;
4. applies both to the untouched held fold.

The concatenation of the five held-fold predictions is the formal D OOF.

## 7. Local deployment reproduction

The deploy-ready archive mirrors all six Kaggle datasets used by Version 1:

```text
rogii-full249-a2-geo5-deploy-assets-v001
rogii-fg2-nupf-geo5-deploy-assets-v001
rogii-physical5fold-warp-arm-v001
rogii-physical5fold-cnn-sdf-v31
rogii-gsn-v351-infer-v001
rogii-cv609-d-geo5-deploy-assets-v001
```

Extract the bundle anywhere, place competition data in the path from Section
6.1, then create the exact local asset layout expected by the submitted code:

```bash
bash install_local_layout.sh /root/rogii
```

The installer only creates missing symbolic links. It refuses to overwrite an
existing path that points to different assets. Run inference from a clean
working directory:

```bash
export ROGII_N_JOBS=4
export ROGII_LGB_PRED_THREADS=4
python /path/to/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/kernel/rogii-cv609-d-geo5-v001.py
```

Expected outputs:

```text
submission.csv
submission_summary.json
```

The Version 1 visible-test run used 3 wells and 14,151 rows. Core script time
was 464 seconds and the full Kernel completed in about 9 minutes. The archived
Kaggle log is under `runtime_logs/`.

The exact online output can differ slightly across CPU/GPU builds. In the
verified local-versus-Kaggle visible test, prediction differences were:

```text
mean delta       -0.001361 ft
MAE delta         0.015276 ft
RMSE delta        0.025840 ft
99th percentile   0.092561 ft
maximum           0.115503 ft
```

These differences came from runtime/numerical implementation details, not a
change in model weights or feature schema.

## 8. Private-safety statement

The deployment uses only:

- test-visible horizontal-well inputs;
- test typewell files;
- priors and model weights derived from competition training data;
- the last visible `TVT_input` as the per-well anchor.

No hidden test TVT, hidden formation labels, Public-LB overlap overrides, or
target-derived test routing are used. This makes the online recipe Private-safe.
It does not make the frozen local CV strict Geo5 OOF: the audit found a
held-fold UPF donor-cloud violation and WARP/GSN-v3.1 OOF-to-deploy mismatches.
M2 donor fields themselves are refit with the appropriate fold exclusions.

## 9. Common reproduction failures

### Wrong fold map

Do not substitute the old full249 split, per-well random folds, or the 54-group
physical split. Check the fold CSV SHA256 before training.

### LOO M2 used as a downstream training feature

LOO M2 is useful as a standalone diagnostic but is not strict enough for the
354-feature downstream model. Use `m2_nested_by_outer.npy` constructed by the
outer×inner protocol.

### Historical CV reported as fully honest after the audit

`6.0135696` is a full-fit diagnostic. `6.0935877` is the reproducible historical
crossfit result, but is quarantined as strict Geo5 OOF for the reasons recorded
in the leakage audit.

### GSN decoded after averaging TVT paths

The submitted ensemble averages model fields/cost evidence before decoding.
Changing the order changes the arm.

### Incorrect anchor

All arms return drift relative to the last finite test-visible `TVT_input`.
Never anchor with hidden TVT or a zero-filled placeholder.

### Feature-order drift

The enhanced LightGBM models expect exactly 354 columns in the documented
order. The deployment code performs schema and shape assertions; do not remove
them.

## 10. Package map

```text
README.md                         this document
docs/HANDOFF_20260729_CV609_D_LEAKAGE_AUDIT.md
                                  leakage and deploy-identity audit
requirements-lock.txt             tested Python package versions
geo_kmeans_5fold.csv               canonical split
verify_package.py                  checksum and model-schema verification
reproduce_final_oof.py             portable exact CV reproduction
frozen_oof/                        six arms + compact canonical target data
code/cv/                           training and OOF source scripts
code/deploy/                       enhanced arm and M2 inference source
deployment/kernel/                 exact submitted Kernel Version 1 source
deployment/assets/                 present in the deploy-ready archive
results/                            formal summaries and fold parameters
runtime_logs/                       Kaggle Version 1 log and output metadata
SHA256SUMS                          package file checksums
```
