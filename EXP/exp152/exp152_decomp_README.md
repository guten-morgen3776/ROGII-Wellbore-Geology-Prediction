# exp152 — DECOMPOSITION detour family (problem-simplification reframings)

Goal: reframe TVT prediction into easier sub-problems (explicit between/within split, target
transforms, residual cascade) and ask whether decomposition beats the joint headline blend
(0.65·stack ⊕ 0.35·U2Net, honest CV **7.977**). All numbers honest 773-well pooled TVT-RMSE,
leak-free group-fold for any fitted model. persistence sanity = 15.9099 (harness verified).

## Error anatomy (exp152_decomp_diag.py)
| pred | pooled | between(level) | within(shape) | frac_between |
|---|---|---|---|---|
| persistence | 15.910 | 13.095 | 9.035 | 67.8% |
| stack(proj_aug) | 8.151 | 6.372 | 5.083 | 61.1% |
| u2net_ks | 8.579 | 6.447 | 5.660 | 56.5% |
| **blend.65** | **7.977** | **6.190** | 5.031 | 60.2% |

Oracle per-well level correction floor of the blend = **5.031** (within-only). 60% of remaining
error is per-well LEVEL offset — the established irreducible wall (exp105/106/141/151).

## Detour sweep (exp152_decomp_main.py / exp152_decomp_supp.py)
| ID | detour | result | verdict |
|---|---|---|---|
| E1 | explicit leak-free GBDT level model on blend residual | level OOS **R²=−0.127**; all shrink worse (8.04–8.29) | NOGO |
| E2 | residual cascade (pointwise leak-free GBDT on blend resid) | resid OOS **R²=−0.202**; all worse (8.05–8.74) | NOGO |
| E3 | target transform (Huber / signed-sqrt) for weight-fit | fits SAME w → 7.978/7.981/7.979 ≈ rmse 7.978 | NEUTRAL |
| E4 | group-median-relative reframe (pull level→LOO group anchor) | monotone worse (8.14→8.87); anchor carries no level info | NOGO |
| S1 | robust committed level (median / trim10 vs mean) | median worse; trim10 −0.009 (noise) | NEUTRAL |
| S2 | per-well arm-LEVEL selection | ORACLE ceiling **7.346**; realizable picks all WORSE than fixed blend (8.12/8.18) | NOGO (oracle unreachable) |
| S3 | 2-stage: leak-free predicted TRUE level + blend shape | predicted level OOS **R²=0.703 < blend-level R²=0.771** | **NOGO (decisive)** |

## Conclusion: DECOMPOSITION cannot beat the joint blend — and S3 says exactly why.

The decisive result is **S3**: a dedicated leak-free GBDT predicting the true per-well level reaches
OOS R²=0.703, but **the joint blend's own per-well mean is already a R²=0.771 level estimate**. The
emergent level inside the joint prediction is STRICTLY BETTER than any level a separate model can
build from leak-free features. Therefore splitting level-from-shape and modelling level explicitly
is structurally incapable of beating the joint blend — every E1/E2/S3 variant injects a worse level
and regresses toward 8.0–8.7, and the gain (when any) is thin-tail (excl50 positive = localized to
few wells, the exp124/132/133 trap).

S2 confirms an oracle *exists* (7.346, −0.63 if arm-level were perfectly selectable) but it is
unreachable leak-free (every realizable selection is worse than the fixed 0.65/0.35 split), exactly
mirroring exp128's selection ceiling. Target transforms (E3) are neutral — pooled-RMSE's optimal
blend weight is invariant to Huber/signed-sqrt because the error is already near-symmetric/smooth
(exp148: within is smooth scatter, lag-1 autocorr 0.99997; not heavy-tailed at the weight-fit scale).

**Net: no decomposition detour improves on the headline 7.977 blend.** This positively re-confirms
the wall (per-well level irreducible) from a new direction and validates that the joint
diversity-blend is already the right operating point — keep the deployed plan (submit the 7.977 /
clean-~8.0 blend). The transferable lever remains model-class diversity, not problem-splitting.
