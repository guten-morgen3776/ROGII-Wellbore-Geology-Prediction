# CV609-D Training and Inference Leakage Audit (2026-07-29)

## Scope

Audited chain:

```text
full249 + FG2 + nested-UPF10 + nested-A2 + nested-M2
  -> D LightGBM arm

D arm + GSN(v3.1/v3.51) + WARP + HMM + M2-direct
  -> row-wise Winsor(kappa=1.25)
  -> convex weights
  -> odd cubic
  -> Kaggle kernel yiyu0716/rogii-cv609-d-geo5-v001 v1
```

Canonical split:

```text
/root/rogii/OOF/geo_kmeans_5fold.csv
SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
773 unique wells; fold sizes 154/155/155/155/154
```

## Executive conclusion

No hidden-test-TVT access, Public-only override, or Kaggle-rule violation was
found in the deployed kernel. The submission is Private-safe in the competition
sense.

However, the reported `6.093587740` must not currently be described as strict,
fully honest Geo5 OOF. Two independently confirmed defects invalidate that
claim:

1. Nine reused UPF columns use a structural donor cloud built from all 773
   training wells and exclude only the current well, not the complete held Geo5
   fold.
2. The standalone WARP OOF arm was generated with an older non-Geo5 split, and
   the WARP and GSN-v3.1 weights used online are not the weights used to generate
   the final OOF arms.

The first issue can make CV optimistic. The second group produces a CV/deploy
semantic mismatch, so the local blend weights do not describe the submitted
recipe faithfully.

## Findings

### P1 - UPF9 is not fold-honest under Geo5

`cv/build_nested_upf10_geo5.py:45-69` loads the old ten-column global cache,
copies all ten columns, and rebuilds only `upf_level_vs_full249_base`. Therefore
the other nine columns are not rebuilt per outer fold.

The physical implementation creates its structural cloud by reading formation
surfaces from every training well:

```text
OOF/kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001/
pf_torch_motion_prior_exact.py:748-782
```

At prediction it removes only `self_well`:

```text
pf_torch_motion_prior_exact.py:785-810
```

Consequently, a validation well can consume true formation surfaces from other
wells in the same held Geo5 fold. This is legal at real test inference (all 773
training wells are legal priors), but it is not held-fold OOF.

The fallback at `pf_torch_motion_prior_exact.py:800-802` also drops the
self-exclusion guarantee when fewer than three filtered donors remain. This is
probably rare with 773 wells, but the implementation should still preserve the
exclusion mask.

The issue is material enough to repair before promotion: UPF features account
for about 6.92% of mean D-model LightGBM gain, with `upf_path_d` alone about
5.69%.

Misleading metadata that must not be relied on:

```text
cv/build_nested_upf10_geo5.py:83-100
cv/train_full249_fg2_nestedupf_a2_onefold.py:72-79
```

Both label the result target-OOF/private-safe without recording the fold-cloud
violation.

### P1 - Standalone WARP is neither strict Geo5 OOF nor deployment-identical

The final blend reads WARP from:

```text
cv/cv62_m2_bc_postprocess_geo5_20260729.py:24
/root/rogii/OOF/OOF_exp265/warp_d.npy
  -> /root/rogii/OOF/warp_exp207/oof_drift.npy
```

That asset was generated with the old split:

```text
cv/generate_exp207_honest_warp_oof_20260718.py:16-20
```

The old split differs from canonical Geo5 for 599 of 773 wells. Each well is
self-held-out, but its prediction can be produced by a model trained on other
wells from the same held Geo5 fold. It is therefore self-OOF, not strict Geo5
fold-OOF.

The kernel instead loads:

```text
OOF/kaggle_kernels/rogii-cv609-d-geo5-v001/
rogii-cv609-d-geo5-v001.py:131-135,353-367
/root/rogii/datasets_upload/rogii-physical5fold-warp-arm-v001/
warp_raw_bundle.pt
```

Tensor comparison against the five OOF-source WARP checkpoints found maximum
state-tensor deltas of:

```text
fold0 230.93
fold1 2002
fold2 924
fold3 1540
fold4 385
```

Thus the 6.57% WARP arm in the deployed blend is a different learned model from
the WARP arm used to fit and evaluate the blend.

This finding affects the standalone final WARP arm. The WARP path inside A2 was
rebuilt outer5 x inner4 and has a separate, sound nested construction.

### P1 - Deployed GSN-v3.1 weights differ from OOF GSN-v3.1 weights

The final OOF GSN ensemble loads v3.1 from:

```text
cv/gsn_v31_v351_map_ensemble_oof_geo5_20260728.py:24-26,54-60
/root/rogii/teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/weights/
```

The kernel loads v3.1 from:

```text
OOF/kaggle_kernels/rogii-cv609-d-geo5-v001/
rogii-cv609-d-geo5-v001.py:137-175,417-427
/root/rogii/datasets_upload/rogii-physical5fold-cnn-sdf-v31/
```

All five checkpoint hashes differ. State-dict comparison gives maximum tensor
deltas of 5031, 8127, 4257, 3096, and 3870 for folds 0-4. These are genuinely
different models, not different serialization of the same state.

This is especially important because GSN has 43.48% deployment weight, the
largest final arm. The local `6.093588` does not evaluate the actual deployed
GSN-v3.1 component.

The v3.51 checkpoint hashes do match exactly between the local source bundle and
the deployment dataset.

### P2 - Outer validation labels select LightGBM iteration count

Both full249 and the enhanced D LightGBMs use their held outer fold as the
early-stopping evaluation set and report predictions from the selected best
iteration:

```text
cv/rebuild_full249_geo_kmeans_fold_oof.py:517-532
cv/train_full249_fg2_nestedupf_a2_onefold.py:39-60
```

This is conventional competition CV and is not feature/target leakage into tree
splits. It is nevertheless a mild evaluation leak because the same held labels
select training duration and score the model. A maximally honest outer estimate
must select iterations inside outer-train and evaluate outer validation once.

### P2 - STRIDE nested asset is not fully source-reproducible

The current `stride_nested_by_outer.npy` is not the old "nested weights only"
artifact: array-level reconstruction differs by roughly 4.4-6.5 ft RMSE on the
inner blocks, and its metadata describes twenty double-held U-conditioned LGB
heads. This supports that a later strict rebuild actually occurred.

However, the only checked-in builder at
`cv/build_full249_a2_nested_stride_weights_geo5_20260724.py:1-12,83-127`
explicitly says that it nests only fusion weights and leaves the physical base
stacked. No source file implementing the later protocol string
`nested_outer5_inner4_stride_u_conditioned_lgb_head` was found.

Treat this as a provenance/reproducibility gap, not as proven leakage. The outer
validation part exactly equals the existing held-fold projected OOF, so no
outer-label leak was found in the validation rows themselves.

### P2 - GSN-v3.51 checkpoint fold provenance is incomplete

The packaged v3.51 config declares `fixed_csv` and references
`data/splits/geo_kmeans_5fold.csv`, but that CSV and original fold training logs
are absent from the inference bundle. The OOF runner verifies the validation
file list against the local canonical map, but that only verifies inference
membership; it cannot independently prove which wells each supplied checkpoint
was trained on.

The local reproduced score (`7.447392`) is extremely close to the teammate's
reported score (`7.4504`), so the checkpoints are likely canonical. Keep this as
an audit gap rather than alleging leakage.

### P3 - Repeated selection on the same Geo5 OOF adds experiment optimism

GSN decode profiles, arm sets, Winsor settings, weights, cubic transforms, and
many predecessor recipes were selected after repeated evaluation on the same
five folds. The final weight/cubic code is formally cross-fitted
(`cv/cv62_m2_bc_postprocess_geo5_20260729.py:143-152`), but this does not account
for human-level selection across all prior experiments.

This is not direct leakage. It means the difference between `6.09` and nearby
recipes should not be treated as an unbiased expected improvement.

## Component verdicts

| Component | Hidden-test safe | Strict Geo5 OOF | Deploy match | Verdict |
|---|---:|---:|---:|---|
| full249 249-feature base | yes | yes | yes | sound; outer early-stop caveat |
| FG2 marker + consistency | yes | yes | yes | sound |
| nested UPF10 | yes | **no** | structurally yes | rebuild required |
| nested A2 full249 path | yes | yes | yes | outer-train imputer approximation only |
| nested A2 WARP path | yes | yes | online ensemble semantics differ normally | sound nested asset |
| nested A2 HMM path | yes | fold-independent | yes | sound |
| nested A2 STRIDE path | yes | likely yes | deploy models present | source provenance gap |
| nested M2 path/features | yes | yes | yes | sound |
| D 354-column LGB | yes | conditional on inputs | exact model hashes match | inherits UPF issue |
| GSN v3.1/v3.51 arm | yes | v3.1 yes; v3.51 unproven | **v3.1 no**, v3.51 yes | deployment mismatch |
| standalone WARP arm | yes | **no** | **no** | rebuild and replace |
| HMM exp224 arm | yes | non-learned | same algorithm/config | sound |
| M2-direct arm | yes | yes (fold-out) | same source; all-train donors online | sound/conservative CV |
| Winsor | yes | target-free | yes | sound |
| weights + odd cubic | yes | cross-fitted | full-train fit online | sound conditional on arms |

## Additional verified facts

- The 354-column schema is exactly `249 + 11 + 15 + 10 + 49 + 20`, with 354
  unique names and identical order in all five deployed D models.
- No D feature name contains `target`, `truth`, `future_tvt`, or `hidden_tvt`.
- All five D LightGBM model hashes match their deployment copies exactly.
- M2 training and deployment source hashes match exactly.
- HMM uses same-well visible prefix, hidden-segment GR/trajectory, and the test
  typewell. It is non-learned and does not consume hidden TVT at inference.
- GSN local decoding explicitly anchors with the last visible `TVT_input` at
  `cv/gsn_v351_honest_oof_geo5_20260728.py:170-187`; it does not use `orig_tvt`
  as the prediction anchor.
- The kernel contains no Public-overlap overwrite or hidden-test truth path.

## Required repair sequence

1. Rebuild all UPF physical/posterior columns per outer fold with donor clouds
   excluding the complete outer fold. For D-model training rows, use outer+inner
   exclusion or an explicitly target-free cloud whose values do not come from
   held labels.
2. Generate strict canonical Geo5 WARP OOF from the exact five WARP checkpoints
   that will be deployed. Do not reuse `warp_exp207/oof_drift.npy`.
3. Regenerate GSN v3.1 OOF from the exact deployment checkpoint hashes, or
   replace the deployment v3.1 dataset with the exact OOF-source weights.
4. Restore the source and hashes for the later nested STRIDE build. Include its
   fold membership, model checkpoint hashes, and command line.
5. Add the v3.51 fixed fold CSV and training logs/checkpoint manifest to close
   checkpoint provenance.
6. Select LightGBM iteration counts inside outer-train, refit outer-train with a
   fixed count, then evaluate outer validation once.
7. Refit D, regenerate every final arm, and rerun Winsor/weight/cubic crossfit.

Until steps 1-3 are complete, report the current result as:

```text
CV 6.093588: Private-safe deployment recipe; quarantined as strict Geo5 OOF
because UPF is not fold-cloud-honest and WARP/GSN-v3.1 OOF assets do not match
the deployed learned assets.
```
