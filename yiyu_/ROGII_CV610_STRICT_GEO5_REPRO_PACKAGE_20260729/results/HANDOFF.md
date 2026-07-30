# Handoff 2026-07-29: CV6.10 strict Geo5 rebuild

## Outcome

The former `6.093588` D chain was rebuilt under the canonical Geo5 boundary:

```text
/root/rogii/OOF/geo_kmeans_5fold.csv
SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
```

Final formal outer-crossfit CV:

```text
old quarantined D:  6.093587740
new strict D:       6.101265172
delta:             +0.007677433 ft
```

The strict correction costs only 0.008 ft. Most of the original gain survives.
The full-OOF fit is `6.020895960` and remains a deployment diagnostic, not CV.

## Strict chain

```text
strict D 354 OOF
existing GSN v3.1+v3.51 map-average dual OOF
final Geo5 WARP checkpoint replay OOF
HMM fold-independent OOF
strict M2 foldout OOF
  -> row Winsor median +/- 1.25 population std
  -> held-fold simplex weights + odd cubic fitted on other four folds
  -> formal OOF 6.101265172
```

All new assets are under:

```text
/root/rogii/OOF/cv609_strict_geo5_rebuild_20260729/
```

No existing model asset was overwritten.

## UPF9/UPF10 correction

Script:

```text
/root/rogii/cv/build_upf10_strict_geo5_20260729.py
```

For outer fold `k`, the complete fold is removed before constructing the
formation structural cloud. Every outer metadata file asserts:

```text
held_donor_overlap = 0
```

Output:

```text
OOF/cv609_strict_geo5_rebuild_20260729/upf10_outer_excluded/
```

Outer0 comparison against the former cached UPF:

```text
all 3,783,989 rows changed in at least one dimension
10-feature RMS difference:       2.0095
mode_range RMS difference:       3.8050 ft
top2_gap RMS difference:         3.7831 ft
maximum absolute difference:    38.5069
```

This was the material strictness correction.

## WARP correction

The OOF scan found that the final canonical Geo5 WARP checkpoints already
exist under:

```text
OOF/warp_exp207/warp_raw_fold{0..4}.pt
```

They were trained for 100 epochs using the canonical Geo5 cache. They were
replayed checkpoint-by-checkpoint with train-fold normalization, rather than
copying an OOF array.

Script and output:

```text
cv/replay_final_warp_geo5_checkpoints_20260729.py
OOF/cv609_strict_geo5_rebuild_20260729/warp_final_geo5_checkpoint_replay/
```

Result:

```text
overall CV: 10.824097581
fold CV:    11.068968 / 10.586392 / 10.194746 / 11.316930 / 10.919095
```

Replay is exactly identical to training-time OOF on four folds. Fold3 differs
by at most `0.0009766 ft` from GPU floating-point replay. The exact same five
states and normalizers are packed into:

```text
warp_final_geo5_bundle.pt
SHA256 a1831ea7869c6c522eeee3675246bfb65e450b0da71b19f79bbfaa398731b58c
```

A fresh 30-epoch WARP run scored `13.401725`; it does not reproduce the final
100-epoch schedule and is retained only as a rejected comparator under
`warp_raw_geo5/`.

## A2 WARP semantics

Script:

```text
cv/assemble_a2_warp_paths_strict_geo5_20260729.py
```

The existing outer5xinner4 double-held WARP training blocks were preserved.
Each outer validation block was replaced with the final checkpoint replay OOF.
The rebuilt 49-feature A2 sidecars are:

```text
OOF/cv609_strict_geo5_rebuild_20260729/a2_sidecar_strict_warp_geo5_v2/
```

Old versus rebuilt sidecars are identical for outer0/1/2/4. Outer3 has only
`8.06e-6` feature RMS difference. Therefore A2-WARP was already numerically
consistent; the rebuild mainly adds explicit provenance.

## Existing GSN assets

Per user correction, no GSN model was retrained. The existing v3.51 OOF is:

```text
OOF/gsn_v351_honest_oof_geo5_20260728/
dual CV 7.865915706
```

The existing v3.1+v3.51 map-average dual arm is:

```text
OOF/gsn_v31_v351_map_ensemble_oof_geo5_20260728/
dual CV 7.447391892
SHA256 3725f3b1d9eb1bbb1519a90f96770193d430b4e72a8fe30fc6b839b124e1fdd1
```

Both have canonical fold membership verified for every OOF row. Provenance:

```text
OOF/cv609_strict_geo5_rebuild_20260729/gsn_v351_existing_provenance/
```

The v3.51 source RAR contains code, best checkpoints, README, and manifest,
but no training logs. Other local GeoSteerNet logs have non-matching checkpoint
hashes and were not attributed. `PROVENANCE.json` records:

```text
training_logs.status = NOT_SUPPLIED_BY_SOURCE_ARCHIVE
fabricated_or_inferred = false
```

The interrupted duplicate retraining directory is not used:

```text
OOF/cv609_strict_geo5_rebuild_20260729/gsn_v351_geo5_retrain/
```

## Strict 354-dimensional D

Training script:

```text
cv/train_fg2_nupf_a2_m2_onefold_20260729.py
```

Inputs are explicit CLI paths. Each fold summary stores UPF, A2, and M2 hashes.

```text
249 full249
 26 FG2
 10 strict outer-excluded UPF10
 49 corrected nested A2
 20 strict nested M2 path/cross
354 total
```

Direct OOF:

| Fold | Old direct | Strict direct | Delta |
|---:|---:|---:|---:|
| 0 | 7.232180 | 7.282399 | +0.050219 |
| 1 | 6.680098 | 6.617106 | -0.062992 |
| 2 | 6.276939 | 6.251048 | -0.025891 |
| 3 | 7.146008 | 7.182419 | +0.036411 |
| 4 | 7.397796 | 7.462652 | +0.064856 |
| pooled | 6.956308 | 6.971474 | +0.015166 |

Output:

```text
OOF/cv609_strict_geo5_rebuild_20260729/D_354_strict_v2/
```

## Final five-arm result

| Metric | Old D | Strict D | Delta |
|---|---:|---:|---:|
| Overall | 6.093588 | 6.101265 | +0.007677 |
| Fold0 | 6.580027 | 6.600098 | +0.020071 |
| Fold1 | 5.762211 | 5.786202 | +0.023991 |
| Fold2 | 5.198284 | 5.186450 | -0.011834 |
| Fold3 | 6.479082 | 6.480480 | +0.001398 |
| Fold4 | 6.351896 | 6.355660 | +0.003764 |

Strict fullfit deployment parameters:

```text
D       0.35798565297971185
GSN     0.43485449930185543
WARP    0.06620431900277728
HMM     0.024765765087449307
M2      0.11618976362820620

cubic = [
  1.0801892081380233,
 -0.001947516977184056,
  0.00010013663482112436
]
```

## Kernel staging

New local Kernel:

```text
OOF/kaggle_kernels/rogii-cv610-strict-d-geo5-v002/
```

It now uses:

```text
WARP: final Geo5 checkpoint replay bundle
GSN-v3.1: local checkpoints used by the OOF ensemble
GSN-v3.51: existing dataset whose hashes match local OOF
D: five strict 354-feature models
weights/cubic: strict fullfit values from the same postprocess run
```

Local datasets are staged under:

```text
OOF/cv609_strict_geo5_rebuild_20260729/deployment_datasets/
```

Status:

```text
Kaggle datasets: NOT UPLOADED
Kernel:          NOT PUSHED
LB submission:   NONE
```

Dataset upload is externally visible and requires explicit confirmation.

## Final verification

Run:

```bash
/root/.venv/bin/python cv/verify_cv610_strict_rebuild_20260729.py
```

Result:

```text
PASS
strict formal CV:       6.101265172
fullfit diagnostic CV:  6.020895960
private-safe:           true
```

Verification artifact:

```text
OOF/cv609_strict_geo5_rebuild_20260729/FINAL_VERIFICATION.json
```

## Private-safe assessment

No hidden test target, hidden formation truth, public-only override, or LB label
is used. Learned arms are canonical Geo5 OOF or fold-independent. UPF structural
donors exclude the complete outer fold in CV. Test inference may use all training
structural priors and test-visible typewell/horizontal inputs, which is allowed.

`rogii-exp.md` was not modified because no explicit approval was given for this
new strict result.
