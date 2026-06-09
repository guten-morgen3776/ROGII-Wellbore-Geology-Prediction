"""
exp041 — soft GATED COMBINER with the exp031-CONFIRMED harm axes + exp028
extrapolation geometry as gate features. The "strongest honest version" of the
learned-router idea (design memory: only combiner config not cleanly resolved).

Architecture (exp019/exp034 proven, the one that did NOT collapse):
  per-well oracle weights (a*,b*) minimizing the well's SSE  ->  GBDT regresses
  (a*,b*) from LEAK-FREE gate features  ->  shrink predicted weights toward the
  per-fold global (a,b) by lambda  ->  pred = last + a_w*sel_delta + b_w*uk_delta.

Everything runs on per-well SUFFICIENT STATISTICS (Sss,Suu,Ssu,Sst,Sut,Stt,n) so
the pooled SSE of ANY per-well (a_w,b_w) is exact and cheap:
  SSE_w(a,b) = a^2 Sss + b^2 Suu + 2ab Ssu - 2a Sst - 2b Sut + Stt

Honest CV: well 5-fold (primary, optimistic) AND typewell-group 5-fold (54 groups,
conservative, leak-free). well==tw  =>  no typewell memorization. 2000x group
bootstrap of (gated - lin2) SSE for P(gain). Baseline = global lin2 (refit/fold),
must reproduce ~8.62. ADVANCE TO LB only if tw-fold beats 8.618 robustly AND gap small.

LEAK DISCIPLINE: gate features use ONLY test-computable signals (geometry/GR/Z/
typewell/offset-cloud) + the two PREDICTIONS (sel,uk) and their consistency +
PF seed_std. ALL truth-derived columns (rmse_*/sse_*/gain/sse_excess/tvt_*/quad/
toxic, and exp028 err_*/rawuk_rmse/true_drift) are EXCLUDED.

  EXP/exp008/.venv/bin/python EXP/exp041/combiner.py
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NPZ = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
WFEAT = os.path.join(ROOT, "EXP", "exp031", "well_features.csv")
E28 = os.path.join(ROOT, "EXP", "exp028", "exp028_decompose.csv")
GRP = os.path.join(ROOT, "EXP", "exp019", "cache_well_stats.csv")

# ---- LEAK-FREE gate features from well_features.csv (exp031 confirmed axes + geometry) ----
WF_LEAKFREE = [
    # PF self-consistency (axis 1, exp031 top)
    "seed_std_mean", "eff_seeds", "post_std_max", "avg_loglik",
    # spatial isolation (axis 2)
    "cx", "cy", "nn1_dist", "nn5_dist", "n_within_5k", "field_dist",
    # typewell (axis 4)
    "tw_len", "tw_tvt_span", "tw_gr_range", "tw_n_geol", "tw_covers_band",
    "tw_margin_lo", "tw_margin_hi", "tw_grad_band", "tw_gr_std_band",
    # surface/geology (axis 5)
    "n_surf", "layer_thick_min", "layer_thick_med", "surf_prox_med", "surf_prox_min",
    "n_surf_crossed_eval", "surf_dip", "surf_roughness",
    # trajectory / extrapolation geometry (leak-free: MD/X/Y/Z only)
    "md_total", "md_eval_span", "frac_eval", "xy_len", "xy_path", "tortuosity",
    "heading_turn", "zdip_eval", "zdip_known", "zdip_change", "z_range_eval", "z_curv_eval",
    # GR / likelihood (input GR, leak-free)
    "gs", "alias_modes", "alias_frac", "tw_gr_autocorr", "gr_shift_known_eval",
    "gr_std_eval", "gr_nan_frac", "md_step_cv", "last_tvt",
]
# exp028 extrapolation-support geometry (leak-free; UK dip-overshoot detector)
E28_LEAKFREE = ["cloud_onesided_R", "bbox_out_frac", "cloud_min_dist", "n_cloud"]
# EXCLUDED leaky: rmse_pf rmse_pers sse_pf sse_pers gain sse_excess quad toxic
#                 tvt_drift tvt_disp tvt_abs_disp_final tvt_abrupt_jump tvt_dip_eval tvt_reversal
#                 (exp028) rawuk_rmse flat_rmse true_drift err_* frac_curv

K = 5
LAMBDAS = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]   # 0=global, 1=pure GBDT
GLOBAL_A, GLOBAL_B = 0.627, 0.707          # deployed fixed lin2 (reference)


def build_stats():
    d = np.load(NPZ, allow_pickle=True)
    s = d["sel_delta"].astype(np.float64); u = d["uk_delta"].astype(np.float64)
    t = d["target"].astype(np.float64); ss_ = d["sel_seed_std"].astype(np.float64)
    well = d["well"].astype(str)
    df = pd.DataFrame({"well": well, "s": s, "u": u, "t": t, "ss": ss_})
    df["s2"] = s * s; df["u2"] = u * u; df["su"] = s * u; df["st"] = s * t
    df["ut"] = u * t; df["t2"] = t * t
    g = df.groupby("well", sort=False)
    st = g.agg(Sss=("s2", "sum"), Suu=("u2", "sum"), Ssu=("su", "sum"),
              Sst=("st", "sum"), Sut=("ut", "sum"), Stt=("t2", "sum"),
              n=("t", "size"), sel_mean=("s", "mean"), uk_mean=("u", "mean"),
              sel_absmean=("s", lambda x: np.mean(np.abs(x))),
              uk_absmean=("u", lambda x: np.mean(np.abs(x))),
              sel_std=("s", "std"), uk_std=("u", "std"),
              seedstd_mean=("ss", "mean"), seedstd_max=("ss", "max"),
              seedstd_p90=("ss", lambda x: np.percentile(x, 90))).reset_index()
    # prediction-consistency features (leak-free)
    st["disagree_rms"] = np.sqrt(np.maximum((st.Sss - 2 * st.Ssu + st.Suu) / st.n, 0))
    cov = st.Ssu / st.n - st.sel_mean * st.uk_mean
    st["sel_uk_corr"] = cov / (st.sel_std * st.uk_std + 1e-9)
    st["sel_minus_uk_mean"] = st.sel_mean - st.uk_mean
    return st


def oracle_ab(row, ridge=1e-3):
    M = np.array([[row.Sss, row.Ssu], [row.Ssu, row.Suu]])
    M = M + ridge * (np.trace(M) / 2 + 1e-9) * np.eye(2)
    rhs = np.array([row.Sst, row.Sut])
    try:
        ab = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        ab = np.array([GLOBAL_A, GLOBAL_B])
    return np.clip(ab, -0.5, 2.0)


def global_ab(sub):
    M = np.array([[sub.Sss.sum(), sub.Ssu.sum()], [sub.Ssu.sum(), sub.Suu.sum()]])
    rhs = np.array([sub.Sst.sum(), sub.Sut.sum()])
    return np.linalg.solve(M, rhs)


def sse_w(row, a, b):
    return (a * a * row.Sss + b * b * row.Suu + 2 * a * b * row.Ssu
            - 2 * a * row.Sst - 2 * b * row.Sut + row.Stt)


def pooled_from_sse(sse_arr, n_arr):
    return float(np.sqrt(np.sum(sse_arr) / np.sum(n_arr)))


def make_folds(st, group_map, kind, seed=0):
    wids = st.well.tolist()
    if kind == "well":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(wids))
        return {wids[perm[i]]: i % K for i in range(len(wids))}
    else:  # typewell-group fold: group-rank modulo (exp034 protocol)
        groups = sorted(set(int(group_map.get(w, -1)) for w in wids))
        gfold = {g: i % K for i, g in enumerate(groups)}
        return {w: gfold[int(group_map.get(w, -1))] for w in wids}


def eval_combiner(st, feats, fold_map, lam, gbdt_kw):
    """OOF: per fold fit GBDT(features->a*,b*) on train, predict+shrink test, pooled SSE."""
    a_star = st["a_star"].values; b_star = st["b_star"].values
    X = st[feats].values; nrow = len(st)
    a_pred = np.zeros(nrow); b_pred = np.zeros(nrow)
    folds = np.array([fold_map[w] for w in st.well])
    for f in range(K):
        tr = folds != f; te = folds == f
        ga, gb = global_ab(st[tr])
        wts = st.n.values[tr]
        ma = HistGradientBoostingRegressor(**gbdt_kw).fit(X[tr], a_star[tr], sample_weight=wts)
        mb = HistGradientBoostingRegressor(**gbdt_kw).fit(X[tr], b_star[tr], sample_weight=wts)
        a_pred[te] = ga + lam * (ma.predict(X[te]) - ga)
        b_pred[te] = gb + lam * (mb.predict(X[te]) - gb)
    sse = np.array([sse_w(st.iloc[i], a_pred[i], b_pred[i]) for i in range(nrow)])
    return pooled_from_sse(sse, st.n.values), sse, (a_pred, b_pred)


def eval_lin2(st, fold_map):
    """OOF global lin2 refit per fold (honest baseline)."""
    folds = np.array([fold_map[w] for w in st.well]); nrow = len(st)
    sse = np.zeros(nrow)
    for f in range(K):
        tr = folds != f; te = folds == f
        ga, gb = global_ab(st[tr])
        sse[te] = np.array([sse_w(st.iloc[i], ga, gb) for i in np.where(te)[0]])
    return pooled_from_sse(sse, st.n.values), sse


def boot_pgain(sse_a, sse_b, n, groups, n_boot=2000, seed=1):
    """group-bootstrap P(pooled_a < pooled_b). resample typewell groups."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    wins = 0; diffs = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in gs])
        ra = np.sqrt(sse_a[idx].sum() / n[idx].sum()); rb = np.sqrt(sse_b[idx].sum() / n[idx].sum())
        diffs.append(ra - rb); wins += (ra < rb)
    return wins / n_boot, np.percentile(diffs, [2.5, 97.5])


def main():
    st = build_stats()
    wf = pd.read_csv(WFEAT)[["wid"] + WF_LEAKFREE]
    e28 = pd.read_csv(E28)[["wid"] + E28_LEAKFREE]
    grp = pd.read_csv(GRP)[["wid", "typewell_group"]]
    st = st.merge(wf, left_on="well", right_on="wid", how="left")
    st = st.merge(e28, left_on="well", right_on="wid", how="left", suffixes=("", "_e28"))
    st = st.merge(grp, left_on="well", right_on="wid", how="left", suffixes=("", "_g"))
    group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))

    CONSIST = ["sel_mean", "uk_mean", "sel_absmean", "uk_absmean", "sel_std", "uk_std",
               "seedstd_mean", "seedstd_max", "seedstd_p90", "disagree_rms",
               "sel_uk_corr", "sel_minus_uk_mean"]
    FEATS = CONSIST + WF_LEAKFREE + E28_LEAKFREE
    for c in FEATS:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st[FEATS] = st[FEATS].fillna(st[FEATS].median())

    # per-well oracle weights (regression target)
    ab = np.array([oracle_ab(st.iloc[i]) for i in range(len(st))])
    st["a_star"] = ab[:, 0]; st["b_star"] = ab[:, 1]

    # sanity: full-data oracle ceilings (reproduce design numbers)
    n = st.n.values
    sse_orc = np.array([sse_w(st.iloc[i], st.a_star[i], st.b_star[i]) for i in range(len(st))])
    ga, gb = global_ab(st)
    sse_glob = np.array([sse_w(st.iloc[i], ga, gb) for i in range(len(st))])
    sse_fixed = np.array([sse_w(st.iloc[i], GLOBAL_A, GLOBAL_B) for i in range(len(st))])
    print(f"[check] N={int(n.sum())} wells={len(st)} groups={len(set(group_map.values()))}")
    print(f"[check] flat(a=b=0)         = {pooled_from_sse(st.Stt.values, n):.4f}  (exp001=15.9099)")
    print(f"[check] fixed lin2 .627/.707= {pooled_from_sse(sse_fixed, n):.4f}  (cache in-sample=8.5676)")
    print(f"[check] global lin2 (full)  = {pooled_from_sse(sse_glob, n):.4f}  a={ga:.3f} b={gb:.3f}")
    print(f"[check] per-well oracle      = {pooled_from_sse(sse_orc, n):.4f}  (per-well linear oracle ~3.99)")

    gbdt_kw = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
                   l2_regularization=1.0, min_samples_leaf=25, random_state=0)

    fmaps = {"well": make_folds(st, group_map, "well"), "tw": make_folds(st, group_map, "tw")}
    groups_arr = np.array([group_map[w] for w in st.well])

    # baselines
    base = {}
    for kind in ("well", "tw"):
        r, sse = eval_lin2(st, fmaps[kind]); base[kind] = (r, sse)
    print(f"\n[baseline] global lin2 OOF: well={base['well'][0]:.4f}  tw={base['tw'][0]:.4f}  "
          f"(deployed honest CV=8.618)")

    print(f"\n{'combiner':>22} | {'well-OOF':>9} {'tw-OOF':>9} {'gap(w-tw)':>9} | "
          f"{'Δvs lin2(tw)':>12} {'P(gain) tw':>10} {'CI95(tw)':>18}")
    results = []
    for lam in LAMBDAS:
        row = {"lam": lam}
        for kind in ("well", "tw"):
            r, sse, _ = eval_combiner(st, FEATS, fmaps[kind], lam, gbdt_kw)
            row[kind] = r; row[kind + "_sse"] = sse
        pg, ci = boot_pgain(row["tw_sse"], base["tw"][1], n, groups_arr)
        gap = row["well"] - row["tw"]
        d_tw = row["tw"] - base["tw"][0]
        print(f"{'gated lam=%.1f' % lam:>22} | {row['well']:>9.4f} {row['tw']:>9.4f} {gap:>+9.4f} | "
              f"{d_tw:>+12.4f} {pg:>10.2f} [{ci[0]:>+6.3f},{ci[1]:>+6.3f}]")
        results.append((lam, row["well"], row["tw"], gap, d_tw, pg))

    # feature importance at the most-shrunk useful lambda (tw-fold, lam=1 reveals what GBDT uses)
    print("\n[importance] permutation importance of a*-regressor (tw-fold-1 train), top 15:")
    fm = fmaps["tw"]; folds = np.array([fm[w] for w in st.well])
    tr = folds != 0
    m = HistGradientBoostingRegressor(**gbdt_kw).fit(st[FEATS].values[tr], st.a_star.values[tr],
                                                     sample_weight=st.n.values[tr])
    pi = permutation_importance(m, st[FEATS].values[~tr], st.a_star.values[~tr],
                                n_repeats=10, random_state=0)
    imp = sorted(zip(FEATS, pi.importances_mean), key=lambda x: -x[1])[:15]
    for f, v in imp:
        print(f"    {f:>22}: {v:.4f}")

    # verdict
    best = min(results, key=lambda r: r[2])  # lowest tw-OOF
    print(f"\n[VERDICT] best tw-OOF = {best[2]:.4f} at lam={best[0]:.1f}  "
          f"(lin2 tw {base['tw'][0]:.4f}, Δ={best[4]:+.4f}, gap well-tw={best[3]:+.4f}, P(gain)={best[5]:.2f})")
    ok = (best[2] < base["tw"][0] - 0.02) and (abs(best[3]) < 0.10) and (best[5] > 0.80)
    print(f"[VERDICT] advance to LB? {'YES' if ok else 'NO'}  "
          f"(need tw beats lin2 by >0.02 AND |gap|<0.10 AND P(gain)>0.80)")

    st_out = st[["well", "typewell_group", "n", "a_star", "b_star"] + FEATS].copy()
    st_out.to_csv(os.path.join(HERE, "combiner_perwell.csv"), index=False)
    pd.DataFrame(results, columns=["lam", "well_oof", "tw_oof", "gap", "d_vs_lin2_tw", "pgain"]
                 ).to_csv(os.path.join(HERE, "combiner_results.csv"), index=False)
    print("\nsaved -> EXP/exp041/{combiner_results.csv, combiner_perwell.csv}")


if __name__ == "__main__":
    main()
