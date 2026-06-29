# exp152 — robust-output / output-shaping detour family

Goal: shape the headline blend's predictions to reduce pooled (tail-dominated) RMSE.
Baselines: headline 2-arm blend (stack proj_aug 0.65 / u2net_ks 0.35) = **7.9768**; deployed stack proj_aug = 8.151.
All measured on honest 773 OOF via `harness.py`, nested-CV where a weight/threshold is fit, screened with `diffuse_screen`.

Script: `exp152_robust_output.py`. Persistence sanity 15.9099 OK.

## Results

| Seed | Idea | Best honest CV | vs 7.9768 | Verdict |
|---|---|---|---|---|
| S1 | Huber/MAE-optimal blend weight | 7.978-7.980 | +0.001 worse | **NO-GO** (RMSE-opt dominates by def) |
| S1b | nested-CV fit weight by robust loss, eval RMSE | 7.982-7.984 | ~tie/worse | **NO-GO** (no generalization benefit) |
| S2 | per-well adaptive w (lean U2Net on uncertain wells) | 7.984-8.006 | worse | **NO-GO** (in-sample best slope=0, OOS overfit) |
| S3 | symmetric clip extreme delta | nested picks C=∞ | 0 (no-op) | **NO-GO** (clipping monotonically hurts) |
| S3c | within-well winsorize toward per-well median | 8.030 (q0.99) | +0.05 worse | **NO-GO** |
| S4 | control: tail behavior of RMSE-opt blend | n/a | n/a | already near-optimal |

## Why every seed fails (well-calibrated blend)
- **S1**: minimizing a robust loss only *moves the weight* (0.65→0.68-0.70); pooled RMSE is the metric, and `w_rmse=0.65` minimizes it by construction, so any robust weight is ≥. Confirmed.
- **S2**: the adaptive-slope DOF has **in-sample optimum slope=0.000** (best = const w=0.65) → zero signal in-sample, pure overfit OOS. All 3 leak-free uncertainty proxies (disagreement, max|stack| drift, eval length) lose vs const in nested-CV. diffuse_screen = NEUTRAL. This is the exp124 thin-tail wall.
- **S3**: large |delta| preds are real geologic offsets / fault steps (data-tvt-fault-steps), not overshoot; the RMSE-opt blend already places them. Clip/winsor fight real signal — monotonic loss.
- **S4**: on worst-50 stack wells, blend (20.71) already sits between stack (21.55) and u2 (19.77) — a calibrated convex blend, nothing to re-shape.

## Conclusion
Robust-output / output-shaping is a **family-wide NO-GO** on this blend. The blend is genuinely
well-calibrated (matching the disagreement-shrinkage finding from the brief). The only surviving
ensemble gain is orthogonal-blend, not output-shaping: **D6 all-arm NNLS = 7.9411** (proj_aug 0.72 /
u2net_ks 0.36, diffuse), already established this session and outside this family.
