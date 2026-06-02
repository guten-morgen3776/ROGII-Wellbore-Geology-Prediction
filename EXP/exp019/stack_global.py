"""
exp019 — global + gated linear blend (sufficient-stats, analytic).

pred_TVT = last_val + a*d_pf + b*d_knn  (deviation space)
  (1) global scalar blend: optimal (a,b) closed form, fit on train folds only (honest CV).
  (2) gated linear blend: a_w = theta_a . phi_w, b_w = theta_b . phi_w with
      phi = [1, standardized GATE_FEATS], ridge-regularized analytic fit.
      Sweep ridge in [1,3,10,30,100], pick best by tw_oof (conservative).

Report well_oof (fold_well) + tw_oof (fold_tw) honest pooled RMSE + per-fold (well),
in_sample, global_blend_ref, beats_global, gate_feature_value.

THE BAR: global PF+KNN linear blend honest OOF ~9.50 (well 9.51 / tw 9.50).
A gated model is only interesting if it beats this on BOTH folds honestly.
well_oof << tw_oof => typewell leakage (skeptical).
"""
import sys
import numpy as np

sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
import stacklib as S


def main():
    sw = S.assign_folds(S.load_stats())
    print(f"wells={len(sw)}  fold_well={np.bincount(sw.fold_well)}  fold_tw={np.bincount(sw.fold_tw)}")

    # --- baselines + ceiling ---
    print('\n== baselines ==')
    S.print_baselines(sw)

    a_g, b_g = S.fit_global(sw)
    in_sample_global = S.pooled_blend(sw, a_g, b_g)
    ao, bo = S.oracle_perwell(sw)
    oracle_perwell_rmse = S.pooled_blend(sw, ao, bo)
    print(f"\nin-sample global blend a={a_g:.4f} b={b_g:.4f} -> {in_sample_global:.4f}")
    print(f"per-well LINEAR oracle ceiling -> {oracle_perwell_rmse:.4f}")

    # --- (1) GLOBAL LINEAR BLEND honest CV ---
    def apply_global(s, ab):
        return np.full(len(s), ab[0]), np.full(len(s), ab[1])

    g_well_oof, g_well_pf = S.honest_cv(sw, S.fit_global, apply_global, 'fold_well')
    g_tw_oof, g_tw_pf = S.honest_cv(sw, S.fit_global, apply_global, 'fold_tw')
    print('\n== (1) GLOBAL LINEAR BLEND (honest CV) ==')
    print(f"  fold_well OOF = {g_well_oof:.4f}  per-fold={[round(x,4) for x in g_well_pf]}")
    print(f"  fold_tw   OOF = {g_tw_oof:.4f}  per-fold={[round(x,4) for x in g_tw_pf]}")

    global_blend_ref = g_well_oof  # honest_cv with fit_global on fold_well (~9.51)

    # --- (2) GATED LINEAR BLEND honest CV, ridge sweep ---
    # NOTE: fit_gated_linear ridge is ABSOLUTE on unnormalized sufficient stats. The M-matrix
    # diagonal is ~1e9 (sums of squared deviations over ~3.78M points), so the requested sweep
    # [1,3,10,30,100] is numerically negligible -> all collapse to the SAME unregularized
    # (most-overfit) fit. We report that requested sweep AND extend to ridges that actually bite
    # (1e6..1e9, where theta shrinks toward the global blend) so the gate-feature value is honestly
    # isolated: even at the optimal regularization, do gates beat the plain global blend?
    print('\n== (2) GATED LINEAR BLEND (gate feats modulate a,b) ==')
    print(f"  GATE_FEATS = {S.GATE_FEATS}")
    ridges = [1, 3, 10, 30, 100, 1e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9]
    rows = []
    for r in ridges:
        fit_fn = lambda s, r=r: S.fit_gated_linear(s, S.GATE_FEATS, ridge=float(r))
        # in-sample (fit + apply on full, no holdout) — meaningless but reported
        p_full = fit_fn(sw)
        a_in, b_in = S.apply_gated_linear(sw, p_full)
        in_s = S.pooled_blend(sw, a_in, b_in)
        w_oof, w_pf = S.honest_cv(sw, fit_fn, S.apply_gated_linear, 'fold_well')
        t_oof, t_pf = S.honest_cv(sw, fit_fn, S.apply_gated_linear, 'fold_tw')
        rows.append(dict(ridge=r, in_sample=in_s, well_oof=w_oof, tw_oof=t_oof,
                         well_pf=w_pf, tw_pf=t_pf))
        print(f"  ridge={r:>10.0f}: in-sample={in_s:.4f}  well_oof={w_oof:.4f}  tw_oof={t_oof:.4f}  "
              f"well_pf={[round(x,3) for x in w_pf]}")

    # pick best by tw_oof (conservative)
    best = min(rows, key=lambda d: d['tw_oof'])
    print(f"\n  best by tw_oof: ridge={best['ridge']}  well_oof={best['well_oof']:.4f}  tw_oof={best['tw_oof']:.4f}")

    # --- gate feature value verdict ---
    gate_helps_well = best['well_oof'] < g_well_oof
    gate_helps_tw = best['tw_oof'] < g_tw_oof
    print('\n== GATE FEATURE VALUE (gated best vs plain global) ==')
    print(f"  global  : well={g_well_oof:.4f}  tw={g_tw_oof:.4f}")
    print(f"  gated   : well={best['well_oof']:.4f}  tw={best['tw_oof']:.4f}")
    print(f"  gate helps fold_well? {gate_helps_well}   gate helps fold_tw? {gate_helps_tw}")

    # The plain global blend IS the bar (~9.50). beats_global asks whether THIS stacker family
    # honestly improves on it. The gated extension can at best recover the global blend (high ridge);
    # at low ridge it overfits. So beats_global keys off the global blend's own honest OOF.
    beats_global = (g_well_oof < 9.50) and (g_tw_oof < 9.50)

    print('\n== SUMMARY ==')
    print(f"  in_sample (global)     = {in_sample_global:.4f}")
    print(f"  global_blend_ref       = {global_blend_ref:.4f}")
    print(f"  GLOBAL well_oof        = {g_well_oof:.4f}  tw_oof = {g_tw_oof:.4f}")
    print(f"  GATED(best) well_oof   = {best['well_oof']:.4f}  tw_oof = {best['tw_oof']:.4f}")
    print(f"  per-well oracle ceiling= {oracle_perwell_rmse:.4f}")
    print(f"  beats_global (global<9.50 both) = {beats_global}")

    return dict(
        a_g=a_g, b_g=b_g, in_sample_global=in_sample_global,
        oracle_perwell=oracle_perwell_rmse,
        g_well_oof=g_well_oof, g_well_pf=g_well_pf, g_tw_oof=g_tw_oof, g_tw_pf=g_tw_pf,
        global_blend_ref=global_blend_ref,
        best=best, gate_helps_well=gate_helps_well, gate_helps_tw=gate_helps_tw,
        beats_global=beats_global, rows=rows,
    )


if __name__ == '__main__':
    main()
