# Handoff: STRIDE non-PF U-centered backbone and under-10 Geo5 CV

Date: 2026-07-24

## Outcome

The strict non-PF experiment found a load-bearing physics correction in the
local STRIDE reproduction.

```text
old pure STRIDE composite:                 13.721006
new U-centered beam alone:                 12.014705
old STRIDE + new U-beam, crossfit:         10.515651
nested physical head + new U-beam:          9.752183
```

The final `9.752183` result is a 5-fold outer-fold-honest scalar combination of:

```text
physical = experiments/physical_lgb_v8_nested_l47/oof_direct.npy
u_beam   = experiments/beam_u_v5/
           run_20260724_071224_e3_u_firstprior_w105_full773/oof_best.npz
```

No particle filter, hidden TVT inference input, public-LB overwrite, or
leaderboard-selected coefficient is used.

## What the write-up actually specifies

The STRIDE backbone is a joint posterior over the whole sequence of actions:

```text
(h_len_1, delta_TVT_1), ..., (h_len_n, delta_TVT_n)
```

Its load-bearing pieces are:

1. a separate log-normal segment-length prior;
2. persistence of segment rate;
3. a whole-sequence, heavy-tailed Cauchy GR likelihood;
4. typewell GR recalibration using the known section only;
5. persistence centered on the actually drilled trend;
6. lattice/beam survival so later evidence can repair an early alias.

Reported ablations in the write-up:

```text
remove persistence:       +2.30 ft
remove typewell reference:+1.26 ft
drilled-trend centering:  -0.93 ft on the stated 30-well check
backbone alone:             9.99 ft pooled
```

The learned likelihood experiments did not beat the closed-form Cauchy
likelihood. The write-up's conclusion is that repeated-bed ambiguity, not neural
model capacity, is the bottleneck.

Original write-up:

```text
https://www.kaggle.com/writeups/shreygandhi/stride-a-joint-posterior-over-depth-and-distance
```

## Local reproduction error found

The closest local variable-length beam used:

```text
rate = delta_TVT / delta_MD
```

and never used `Z` in the segment transition. That is not a faithful
representation of the drilled geological trend. The physical state that should
persist is:

```text
U = TVT + Z
rate_U = delta_U / delta_MD
```

For a candidate action:

```text
TVT_end = TVT_start
          + rate_U * (MD_end - MD_start)
          - (Z_end - Z_start)
```

Persistence is then applied to adjacent `rate_U` values. The visible heel
initializes `rate_U` from the known section only.

The old decoder also lacked a genuine first-action prior. The new decoder adds:

```text
Cauchy(rate_U_first - visible_heel_rate_U; sigma=0.04)
weight = 1.05
```

This matches the write-up's explicit `p(h_len_1, delta_TVT_1)` factor instead of
letting the first action bypass persistence.

## Code changes

Modified:

```text
cv/stride_backbone_beam_v4.py
```

New flags:

```text
--use-drilled-u
--first-rate-weight
--first-rate-sigma
```

The default leaves the old behavior unchanged. A 2-well parity test with
`--use-drilled-u` disabled reproduced the old prediction and RMSE.

Added:

```text
cv/analyze_nonpf_stride_u_blend.py
```

This script estimates blend weights only on the other four geographic folds and
applies them to the held fold. It also applies the existing fold-safe low-order
`dU` projection.

## Locked U-beam configuration

```text
h_grid          = 70,110,160,230,330,500 ft
rate_U grid     = -0.20 ... +0.20, step 0.01
beam_width      = 128
GR likelihood   = summed Cauchy, sigma 22, stride 12
length prior    = lognormal(median=230, sigma=0.66), weight 0.8
persistence     = Cauchy sigma 0.04, weight 3.0
first-rate prior= Cauchy sigma 0.04, weight 1.05
posterior temp  = 8
typewell offset calibration = on
```

Run asset:

```text
experiments/beam_u_v5/
run_20260724_071224_e3_u_firstprior_w105_full773/
```

## Results

### U-centered beam

```text
raw pooled RMSE:        12.014705
projected pooled RMSE:  11.848810
level / swing:           9.370351 / 7.251953
folds projected:
12.748031 / 10.973680 / 11.977086 / 11.804617 / 11.679847
```

The explicit first-action prior improved the U-centered beam by about
`0.190 RMSE`.

### Strict pure non-PF STRIDE combination

```text
old STRIDE + U-beam projected RMSE: 10.515651
level / swing:                       8.264947 / 6.501504
folds:
11.693550 / 9.953768 / 9.933403 / 10.982104 / 9.913637
Q95 per-well RMSE:                  21.109403
```

Old STRIDE and U-beam residual correlation is only:

```text
0.384754
```

Adding the older Route-A lattice did not improve pooled CV:

```text
old + U + Route-A: 10.517925
```

### Nested physical head + U-beam

Best strict non-PF result:

```text
raw pooled RMSE:         9.863163
projected pooled RMSE:   9.752183
level / swing:           7.605116 / 6.104694
mean/median well RMSE:   7.749089 / 6.077456
Q90/Q95 well RMSE:      14.794278 / 18.681196
folds:
11.063675 / 9.196969 / 9.099016 / 10.209789 / 9.059676
```

The physical-head/U-beam residual correlation is:

```text
0.335606
```

Outer-fold weights were stable:

```text
physical: 0.511 ... 0.563
U-beam:   0.486 ... 0.530
```

Adding the old STRIDE result or Route-A makes pooled CV slightly worse. The
simpler two-arm combination is preferred.

Outputs:

```text
experiments/nonpf_stride_u_firstprior_blend_20260724/
experiments/nonpf_physical_stride_u_firstprior_blend_20260724/
```

Best OOF:

```text
experiments/nonpf_physical_stride_u_firstprior_blend_20260724/
oof_physical_u_projected.npy
```

Integrity:

```text
rows: 3,783,989
NaN: 0
Inf: 0
SHA256:
d08a4b4d08ada2670a7253f5e2c3c746bbd136b067a9e9bb764cfe2b192d28d0
```

## Interpretation

This is not evidence that the write-up's exact `9.99` artifact has been
reconstructed byte for byte. It is evidence that the largest local mismatch was
physical-state semantics:

```text
persisting delta_TVT/delta_MD
```

instead of:

```text
persisting delta(TVT + Z)/delta_MD
```

The new path is useful because it is both stronger and much less correlated
with the rowwise/nested physical estimator. This is exactly the kind of
candidate that can add value beside a full249-style model.

## Caveats

1. `9.752183` uses the existing `physical_lgb_v8_nested_l47` OOF head. It is not
   the user's separate full249 artifact and should be described precisely as a
   nested physical/full249-style head.
2. The combination is OOF-valid, but a Kaggle submission still requires native
   test generation for both arms and full-OOF fit coefficients.
3. Fold 0 remains substantially harder (`11.06`) than folds 1-4.
4. U-beam alone has a weak Q95 tail. The physical blend controls it, but the
   test pipeline should retain bounded physical checks.
5. No extensive hyperparameter sweep was used. This reduces selection bias but
   leaves controlled tuning headroom.

## Recommended next experiments

Priority order:

1. Add the U-beam path and its posterior diagnostics as fold-safe candidate
   features inside a newly nested physical/full249 model:
   `delta_vs_anchor`, posterior entropy, MAP-posterior distance, terminal
   `U-rate`, alias margin, and path disagreement.
2. Perform three one-factor ablations across all five folds:
   first-rate weight `{0.6, 1.05, 1.5}`, persistence sigma
   `{0.03, 0.04, 0.055}`, and length median `{180, 230, 300}`.
3. Diagnose Fold 0 by alias distance, typewell support, terminal U-rate, and
   posterior entropy. Do not add a fold-specific rule.
4. Implement native test inference/export and fit deploy coefficients on the
   complete OOF only after the configuration is locked.
5. Compare this U-beam candidate against the actual full249 OOF. Promote only
   if the 5-fold gain, geographic tail, and native test parity survive.

