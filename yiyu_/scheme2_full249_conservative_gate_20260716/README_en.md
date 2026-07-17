# ROGII Scheme2 Full249 Conservative Gate Package

Package date: 2026-07-16  
Main submission: `scheme2 full249 conservative gate CV7.570920 private-safe`  
Kaggle submission ref: `54670586`  
Public LB: `6.858`  
Semantic local CV: `7.570920`

## What This Package Contains

This package preserves the code, model assets, submission output, and local CV/cache diagnostics for the Scheme2 full249 conservative gate route.

Directory layout:

```text
scheme2_full249_conservative_gate_20260716/
  README_en.md
  MANIFEST.tsv
  code/
    kaggle_kernel_rogii-full249-conservative-gate-v001/
  assets/
    rogii-public-train19-lgb5fold-assets/
    rogii-full249-upflevel-lgb5fold-assets-v001/
    rogii-public-train19-sgpath-lgb5fold-assets/
    rogii-upflevel-sgpath-modelb-assets-v001/
  outputs/
    full249_conservative_gate_v001/
  cv_cache/
    lowo_bucket_compare_sg_scheme2_v1/
    pair_gate_comparison_20260716/
    warp35_pair_gate_20260716/
  docs/
    EXPERIMENT_SUMMARY_20260715.md
```

`__pycache__` files were intentionally excluded. Model weights, feature-column files, manifests, OOF arrays, diagnostic CSVs, and submission outputs were retained.

## Core Recipe

Scheme2 is a full249-centered conservative candidate gate. It should not be confused with a single-candidate `sg_prop` gate.

High-level flow:

```text
official test horizontal/typewell files
-> online full249 feature generation
-> full249 5-fold LGB predicts base drift
-> online UPF-level sidecar from four U-space PF families
-> full249+UPF 5-fold LGB predicts an UPF-level candidate
-> sg_path proposal anchored on full249_upf_base_d
-> UPF+sg_path ModelB predicts another candidate
-> conservative four-way candidate gate
-> final output defaults to full249 unless a candidate wins strongly
```

The four candidate paths are:

| Candidate | Source | Role |
|---|---|---|
| `full249` | raw full249 5-fold LGB base drift | conservative anchor and fallback |
| `upf_level` | full249 + 10 UPF-level LGB output | PF-level-informed tabular path |
| `sg_prop` | sg_path proposal using `full249_upf_base_d` as anchor | candidate-path proposal |
| `upf_sg_modelb` | full249 + UPF-level + sg_path ModelB | stronger candidate consumer branch |

## Conservative Gate

For each well and each candidate, the kernel computes three private-safe costs:

```text
traj_cost:
  segment-level path-rate persistence and consistency with drilled dz/md

gr_cost:
  hidden GR mismatch after known-heel affine calibration of typewell GR

support_cost:
  distance/support relative to other candidate families
```

Costs are robust-z normalized and combined as:

```text
score = 0.5 * traj_cost_z + 1.0 * gr_cost_z + 0.2 * support_cost_z
```

The gate starts from the `full249` anchor and only allows a non-anchor candidate when all conditions pass:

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

Otherwise:

```text
final_drift = full249
```

## UPF-Level Sidecar

The online UPF sidecar compresses four U-space particle-filter families into 10 level-oriented features:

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

UPF families:

| Family | Seeds | Particles | Prior | Tau | Obs Power | Notes |
|---|---:|---:|---:|---:|---:|---|
| `struct` | 16 | 120 | 1/6 | 3.0 | 1.00 | structural PF |
| `softobs` | 32 | 300 | 1/6 | 3.0 | 0.55 | softer GR observation |
| `rate075` | 16 | 120 | 1/3 | 8.0 | 0.60 | reduced rate-noise PF |
| `starttight` | 16 | 120 | 1/3 | 8.0 | 0.60 | tighter early segment/start prior |

## Private-Safe Statement

The submitted kernel uses only:

- official test horizontal/typewell visible columns,
- hidden GR available in the test files,
- known `TVT_input` heel calibration,
- pretrained model assets trained OOF on train data,
- no hidden target values.

The gate decisions are made from trajectory consistency, known-heel calibrated typewell-GR evidence, and candidate support. Targets are used only in local CV/cache diagnostics.

## Main Files

Kernel:

```text
code/kaggle_kernel_rogii-full249-conservative-gate-v001/
  rogii-full249-conservative-gate-v001.py
  kernel-metadata.json
  submission_summary.json
  full249_gate_diag.csv
  submission.csv
```

Kaggle output copy:

```text
outputs/full249_conservative_gate_v001/
  rogii-full249-conservative-gate-v001.log
  submission_summary.json
  full249_gate_diag.csv
  submission.csv
```

Asset roots:

```text
assets/rogii-public-train19-lgb5fold-assets/
assets/rogii-full249-upflevel-lgb5fold-assets-v001/
assets/rogii-public-train19-sgpath-lgb5fold-assets/
assets/rogii-upflevel-sgpath-modelb-assets-v001/
```

These correspond to the Kaggle dataset sources in `kernel-metadata.json`:

```text
yiyu0716/rogii-public-train19-lgb5fold-assets
yiyu0716/rogii-full249-upflevel-lgb5fold-assets-v001
yiyu0716/rogii-public-train19-sgpath-lgb5fold-assets
yiyu0716/rogii-upflevel-sgpath-modelb-assets-v001
```

## Local CV / Diagnostics

Recorded primary result:

| Route | CV | Public LB | Notes |
|---|---:|---:|---|
| Scheme2 full249 conservative gate | `7.570920` | `6.858` | four-way gate, private-safe |

LOWO/bucket comparison cache:

```text
cv_cache/lowo_bucket_compare_sg_scheme2_v1/
```

Important files:

```text
final_fourway/bucket_quantile.csv
final_fourway/per_well.csv
final_fourway/preds.npz
scheme2_lowo_anchor/summary.json
scheme2_lowo_anchor/diag.csv
scheme2_lowo_anchor/costs.parquet
```

Known LOWO diagnostic from `scheme2_lowo_anchor/summary.json`:

```text
RMSE:        7.601248
level_resid: 5.597377
swing_resid: 5.142795
chosen candidates:
  full249:       463 wells
  sg_prop:       160 wells
  upf_level:     124 wells
  upf_sg_modelb:  26 wells
applied fraction: 0.4010
```

Additional pair-gate comparison caches from 2026-07-16 are included for context:

```text
cv_cache/pair_gate_comparison_20260716/
cv_cache/warp35_pair_gate_20260716/
```

These are not the submitted Scheme2 route. They show why Scheme2 should be understood as a four-way gate rather than a single-candidate overlay:

| Candidate Route | Direct CV | Best Pair-Gate CV | Strict Scheme2-Exact Pair-Gate CV |
|---|---:|---:|---:|
| `sg_prop_d` only | `7.584644` | `7.598549` | `7.760071` |
| `ModelB-v2` only | `6.414542` | `7.203170` | `7.752415` |
| `full249 + 35% WARP` only | `7.362776` | `7.382632` | `7.818074` |

## How To Run The Kernel

In Kaggle, the kernel metadata is:

```text
code/kaggle_kernel_rogii-full249-conservative-gate-v001/kernel-metadata.json
```

The kernel expects the official ROGII competition input and the four asset datasets listed above. It writes:

```text
submission.csv
submission_summary.json
full249_gate_diag.csv
```

For local smoke tests, the script supports `ROGII_MAX_TEST_WELLS` to limit the number of test wells. The submitted run recorded one visible local/smoke well in `submission_summary.json`; the semantic local CV value is carried from the corresponding offline OOF evaluation.

## Interpretation

Scheme2 worked because it was conservative in the right place:

- `full249` remains the default anchor.
- Candidate paths must prove themselves using private-safe evidence.
- Even when the gate fires, the correction is capped to a small move.
- It avoids the public-LB failure mode seen in aggressive `sg_path` and ModelB routes, where local CV improves mostly by fixing hard train wells while public good wells can be moved in the wrong direction.

The method is still an overlay, not a complete solution to candidate selection. Its value is public/private-safe risk control rather than maximal local CV.
