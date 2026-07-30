# STRIDE Private-Safe Nested Geo5 Result

Date: 2026-07-24

## Certified Result

Fixed fold map:

```text
OOF/geo_kmeans_5fold.csv
SHA256 ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da
773 wells / 3,783,989 hidden rows
```

Final fixed blend:

```text
0.92 * nested STRIDE physical LGB (47 leaves)
+ 0.08 * Route-A posterior
```

Metrics:

```text
pooled RMSE: 11.980590
level:        9.422207
swing:        7.399768

fold0: 13.069752
fold1: 12.033363
fold2: 10.607427
fold3: 12.835228
fold4: 11.210609
```

Output:

```text
experiments/stride_private_nested_route_blend/oof.npy
experiments/stride_private_nested_route_blend/summary.json
```

## What Actually Improved STRIDE

The useful stack is:

```text
locked STRIDE path
-> current-well observable geometry / GR / typewell features
-> U = candidate TVT + Z and known-heel U behavior
-> outer-fold spatial reconstruction of formation surfaces
-> rowwise residual calibration around STRIDE
-> small low-correlation Route-A posterior blend
```

The physical LGB does not predict from an arbitrary feature table. Its target is
the correction to the locked STRIDE path. The strongest valid evidence is the
interaction between:

```text
STRIDE candidate geometry
candidate U
Z-to-predicted-surface distances
known heel TVT/U rates
typewell support and candidate position
```

## Outer-Fold-Nested Surface Protocol

The organizer-provided train columns:

```text
ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA
```

are absent from the official test horizontal-well schema. Direct use is
quarantined.

For outer held fold `f`:

```text
validation fold f surface prediction:
  fit only on folds != f

outer-training row from fold g:
  fit only on folds != f and != g
```

Thus the outer held fold is removed from every fitted surface asset, including
the inner-OOF features used to train the physical head.

Nested surface packs:

```text
experiments/surface_nested_k96_d2/outer0.npz
...
experiments/surface_nested_k96_d2/outer4.npz
```

Nested physical models:

```text
experiments/physical_lgb_v8_nested_l47/outer0/fold0.txt
...
experiments/physical_lgb_v8_nested_l47/outer4/fold4.txt
```

Nested physical-head metrics before Route-A blend:

```text
pooled RMSE: 12.063659
level:        9.461010
swing:        7.484731

fold0: 13.166946
fold1: 11.970701
fold2: 10.588811
fold3: 13.063806
fold4: 11.356404
```

## Important Quarantined Results

### Raw train-only formation columns

Using the true train formation columns produced:

```text
RMSE 6.681463
```

This is **not deployable** because those fields are absent from test. It is only
an oracle-style diagnostic proving that accurate physical surfaces are highly
valuable.

### Non-nested surface OOF

The first surface OOF implementation produced about:

```text
RMSE 11.98 to 12.09, depending on capacity/blend
```

It is not the certified result. Although a held well's own surface prediction
excluded its fold, the physical head's training features could use surface
fits containing the outer held fold. The fully nested rerun exposed the
optimism and replaced it.

## Negative Results That Should Not Be Repeated

```text
hard typewell support:
  13.8996 -> 13.8864 only

exact residual-rate FB smoke:
  worse than support-only smoke

wide action-support beam smoke:
  12.9258 on 40 wells, worse than HMM smoke

29-feature within-well physical calibration:
  13.1667

datum offset grid:
  oracle 8.2765
  single GR-Cauchy selector 36.3799
  first candidate ranker 28.5530

direct spatial U surface:
  best tested 42.4950
```

The datum-grid oracle confirms candidate headroom, but GR residual alone has
almost no signed datum identifiability.

## Main Scripts

```text
cv/stride_backbone_hmm1d_v1.py
cv/stride_physical_lgb_geo5.py
cv/stride_physical_lgb_continue.py
cv/formation_surface_oof_knn.py
cv/ensemble_surface_predictions.py
cv/stride_datum_costcurve_ranker_v1.py
cv/u_surface_oof_knn.py
```

## Submission Readiness

The CV result is certified, but no submission was made.

Before producing a submission:

1. Reproduce the locked STRIDE test path with the same arm semantics as the
   `stride_oof.npy` training candidate.
2. For physical model `fold f`, build test surface features using only training
   folds `!= f`.
3. Run the corresponding `outerf/foldf.txt` physical model.
4. Average the five physical predictions.
5. Generate the Route-A posterior test path with its train-only prior assets.
6. Apply the fixed final blend:

```text
0.92 physical + 0.08 Route-A posterior
```

7. Run the same schema, sentinel, row-order, and boundary-continuity audits
   before writing a Kaggle submission.

Do not substitute true train formation columns, OOF surface arrays, hidden TVT,
or cached train paths in the test runner.
