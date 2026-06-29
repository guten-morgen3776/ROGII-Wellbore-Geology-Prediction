# exp152 — geometric-postprocessing detour (extends exp094 projection)

Family: geometric post-processing. Baselines: headline blend convex(proj_aug, u2net_ks)=**7.977**
(NNLS 7.941), deployed stack proj_aug=8.151. All honest 773 OOF / 3,783,989 pts. persistence sanity 15.9099.

## Findings (honest CV)

| move | result | vs baseline | diffuse? |
|---|---|---|---|
| **(1a) project U2Net arm (deg4, raw_w0.35)** | u2net_ks 8.579 → **8.413** | **−0.166** | **DIFFUSE** (median −0.175, 611/773, excl5/20/50 −0.17/−0.18/−0.20) |
| **(1b/B) → then convex blend w/ proj_aug** | **7.959** | −0.018 vs 7.977 | DIFFUSE-ish (median −0.017, excl50 −0.012) |
| **(B) NNLS{proj_aug, u2net_proj}** | 7.905 in-sample / **nested 7.927** | **−0.015 vs nested 7.941** | clean (nested confirms, no overfit) |
| **(1c/C) project final headline blend (deg5, raw_w0.55)** | **7.958** | −0.019 | **DIFFUSE** (median −0.021, excl5/20/50 all −0.020) |
| (2) piecewise(3-seg) projection on final blend | 7.956 | −0.021 | marginal vs global proj (−0.001) |
| (2b) deg2/4-avg curvature shrink | 7.978 | ~0 | NEUTRAL |
| (3) SavGol on u2net_ks (win201) | 8.557 | −0.022 | weak; on blend only −0.003 |
| (3b) projection THEN SavGol | no add'l gain | ~0 | NEUTRAL |
| (4) projection in PURE delta space | always worse than phys (tvt+z) | +0.06..+0.08 | confirms exp094 physical-space choice |
| add hgb_likpf to NNLS | in-sample 7.903 but **nested 7.953** | OVERFIT | THIN — drop it |
| stack both proj moves (proj-U2Net→NNLS, then proj final) | 7.909 | +0.004 | THIN (double-extrapolation overshoot) |

## Conclusion

The genuinely new, transferable win is **applying exp094's robust dU=(tvt+z) projection to the U2Net
arm** (which exp094 never did — exp094 only projected the GBDT stack blend). U2Net is a CNN with
per-point jitter; projection cleans it for a large, fully-diffuse −0.166 ft, and that propagates to the
final blend. Best honest pipeline:
**project u2net_ks (deg4, raw_w0.35) → convex/NNLS blend with proj_aug = nested-CV 7.927** (−0.015 vs
the 7.941 headline-NNLS), diffuse and overfit-free.

Alternatively, **projecting the final convex blend (deg5, raw_w0.55) = 7.958** is the single cleanest,
most-diffuse standalone move (median per-well −0.021, excl-K stable). The two projection moves do NOT
stack (double-extrapolation overshoots → thin/worse). hgb_likpf in NNLS overfits (nested-CV catches it).

Pure-delta-space projection and SavGol are confirmed NO-GO/negligible (exp094-consistent).

Files: exp152_geomproj.py, exp152_piecewise_savgol.py, exp152_combine_best.py, exp152_geomproj.png.
