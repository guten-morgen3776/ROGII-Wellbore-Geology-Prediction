# exp152 detour family: approx-formula (closed-form / simple approximation)

Goal: find a cheap closed-form approximation that (a) recovers predictable signal the heavy
models miss, OR (b) cheaply reproduces most of their gain. Tested on honest 773 OOF via harness.

Baselines: persistence 15.9099 / UK 10.62 / HGB 10.41 / U2Net-ks 8.579 /
deployed stack proj_aug 8.1512 / headline blend (proj_aug+u2net_ks) ~7.94-7.98.

## Seed (1): global robust formula for per-well LEVEL OFFSET — NO-GO confirmed
`exp152_approx_level_offset.py`. Target = per-well MEAN residual of deployed stack (proj_aug);
spread std = 6.24ft (the dominant irreducible error). Leak-free covariates only (geometry,
PS-dist, lat_len, pre-PS dip, azimuth, group size, GR stats, tw stats — dropped LEAK
b_full/dip_deg/a_full). Group-fold CV.
- Huber linear OOS R² = **-0.009** (corr 0.094); HGB depth3 OOS R² = **-0.149**.
- Applied as per-well constant: huber x0.5 gives 8.1512→8.1287 but this is a damp-toward-zero
  artifact (corr 0.09, gain within noise), and HGB version HURTS (8.50). The level offset is
  essentially **unpredictable** from a global formula → matches exp105/106/141 irreducibility.

## Seed (2): curvature/2nd-order dip term — NO-GO
`exp152_weighted_anchor.py`. Extended exp116 `dTVT=dEGFDL-dz` with quadratic pre-PS EGFDL fit
(+0.5*b2*N²). dip_quad shrunk RMSE 15.93 > dip_lin 15.87 (curvature makes it WORSE), and in
every NNLS blend the curvature arm gets weight 0. Lever-arm amplification of the 2nd-order
coefficient error dominates.

## Seed (3): closed-form globally-fitted weighted anchor {persist, dip-extrap, UK} — NO-GO
`exp152_weighted_anchor.py`.
- dip-extrapolation arm (leak-free, global shrink): best c≈0.023 → RMSE 15.87 (shrinks to
  persistence; can't even reach exp116's neighbor-method 12.15 which needs per-well neighbor b).
- NNLS {dip, uk}: picks uk alone (dip w≈0.001). {dip, uk, hgb} → 9.45, dip w=0.
- **Blend addition to headline (7.9411)**: adding dip_lin / dip_quad / uk each gets weight
  EXACTLY 0.000 — NNLS rejects all three. Headline unchanged. UK residual corr 0.765 with
  headline residual and 58% already inside headline subspace = orthogonality ceiling
  (exp093/exp124). The cheap formulas live entirely within the span of proj_aug+u2net_ks.

## Conclusion
The approx-formula family is a dead end for THIS problem state. The per-well level offset
(the only thing a cheap correction could fix) is irreducible from leak-free global covariates
(OOS R²≈0), and every closed-form anchor (persistence/dip/UK) is already implicitly contained
in the deployed stack + U2Net blend (weight 0 in NNLS). Curvature hurts. No transferable gain.
Headline blend 7.94-7.98 stands; the recommended ship remains the U2Net-ks ⊕ stack blend.
