# LOWO / difficulty-bucket comparison: full249 vs sg_prop vs scheme2 vs ModelB-v2

## Key result files
- `final_fourway/bucket_quantile.csv` — pooled RMSE by full249-LOWO difficulty buckets
- `final_fourway/per_well.csv` — per-well RMSE for all methods
- `final_fourway/preds.npz` — prediction vectors
- `scheme2_lowo_anchor/` — scheme2 gate with LOWO full249 as anchor
- `interim_oof_buckets/` — first-pass OOF analysis
- `sg_prop_lowo_relmove/` — cheap LOWO proxy (transplant relative move onto LOWO anchor)

## Protocol notes
- `full249` / `modelb_v2`: true LGB leave-one-well-out (ne=150).
- `sg_prop_direct`: submitted route's private-safe OOF (5fold OOF full249 anchor). Not LGB-retrained.
- `scheme2_cv`: exact LB-winning gate on 5fold OOF candidates (CV 7.57092 / LB 6.858).
- `scheme2_lowo`: same gate params with LOWO full249 replacing the full249 candidate.
- Full sg_path regeneration with LOWO anchors was started (192 thread workers) but aborted as GIL-bound; relative-move proxy confirms the same easy-well harm pattern.
