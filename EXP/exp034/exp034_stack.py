"""
exp034 step2 — selector-PF(sp45) ⊥ offset-UK-k4 の最適結合器(combiner)バイクオフ。

依頼: exp019 の PF+KNN stack を、PF→selector-PF(sp45) / KNN→offset-UK-k4 の「洗練版」に
差し替えて統合し、それら + 周辺特徴量をどう結合するのが最適か(線形 / ridge / GBDT)を分析する。

材料(すべて ΔTVT 空間 = pred - last_known_tvt, pooled RMSE が公式773CV と一致):
  - exp034_components.npz: sel_delta(selector-PF sp45), uk_delta(offset-UK-k4), sel_seed_std
  - exp033/method_preds.pkl: cloud_comb_d(offset 第3, exp004平面 12.29), beam_mean_d, pf_ancc_delta(生PF),
      ゲート(md_since, cloud_knn_dist, pfx_rmse, pf_ancc_std, known_len, eval_len, dz, dxy,
      ktvt_std, slp_*, cloud_best_kn, frm_rmse_ANCC ...)
  - exp019/cache_well_stats.csv: wid -> typewell_group(54群, 保守 fold 用)

fold 規律([[rogii-exp019-stack]]):
  主 = well 5-fold、保守 = typewell_group 5-fold(同型井を同 fold に, リーク遮断)。
  well≈tw = 堅牢 / well≪tw = 型井リーク/過学習(per-point GBDT が典型)。両方を必ず併記する。

  python EXP/exp034/exp034_stack.py 2>&1 | tee EXP/exp034/stack.log
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMP = HERE / "exp034_components.npz"
METHOD_PREDS = ROOT / "EXP" / "exp033" / "method_preds.pkl"
WELL_STATS = ROOT / "EXP" / "exp019" / "cache_well_stats.csv"

K = 5
RNG = np.random.default_rng(0)


def rmse(pred, y):
    d = pred.astype(np.float64) - y.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


# =============================================================================
# load
# =============================================================================
def load():
    c = np.load(COMP, allow_pickle=True)
    sel = c["sel_delta"].astype(np.float64)
    ukd = c["uk_delta"].astype(np.float64)
    sstd = c["sel_seed_std"].astype(np.float64)
    y = c["target"].astype(np.float64)
    well = c["well"].astype(str)

    mp = pd.read_pickle(METHOD_PREDS)
    assert len(mp) == len(y) and np.array_equal(mp["well"].to_numpy().astype(str), well), "row order mismatch"
    # sanity: target identical
    assert np.allclose(mp["target"].to_numpy(np.float64), y, atol=1e-2)

    cloud = mp["m__cloud_comb_d"].to_numpy(np.float64)
    beam = mp["m__beam_mean_d"].to_numpy(np.float64)
    rawpf = mp["m__pf_ancc_delta"].to_numpy(np.float64)
    gate_cols = ["md_since", "dz", "dxy", "cloud_knn_dist", "spatial_knn_dist", "dense_dist",
                 "pfx_rmse", "pf_ancc_std", "cloud_best_kn", "frm_rmse_ANCC", "dense_rmse",
                 "known_len", "eval_len", "ktvt_std", "ktvt_range", "slp_all", "slp_50", "slp_z",
                 "sig_std"]
    gate_cols = [g for g in gate_cols if g in mp.columns]
    gates = {g: mp[g].to_numpy(np.float64) for g in gate_cols}
    gates["sel_seed_std"] = sstd

    # typewell groups
    sw = pd.read_csv(WELL_STATS)
    tw_map = dict(zip(sw["wid"].astype(str), sw["typewell_group"].astype("Int64")))

    return dict(sel=sel, uk=ukd, cloud=cloud, beam=beam, rawpf=rawpf, y=y, well=well,
                gates=gates, gate_cols=gate_cols, tw_map=tw_map)


# =============================================================================
# folds
# =============================================================================
def make_point_folds(well, tw_map, k=K):
    uw = list(dict.fromkeys(well.tolist()))
    # well-fold: rank modulo
    well_fold = {w: i % k for i, w in enumerate(sorted(uw))}
    # tw-fold: group-rank modulo, wells inherit group fold
    groups = sorted(set(int(tw_map.get(w, -1)) for w in uw))
    gfold = {g: i % k for i, g in enumerate(groups)}
    tw_fold = {w: gfold[int(tw_map.get(w, -1))] for w in uw}
    wf = np.array([well_fold[w] for w in well], np.int8)
    tf = np.array([tw_fold[w] for w in well], np.int8)
    return wf, tf


# =============================================================================
# combiners (per-point, GroupKFold OOF)
# =============================================================================
def linear_oof(Xcols, y, fold, intercept=False, nonneg=False, ridge=0.0):
    """least-squares (optionally NNLS / ridge) per fold, OOF pred."""
    X = np.column_stack(Xcols)
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    oof = np.empty(len(y))
    coefs = []
    for f in range(K):
        va = fold == f
        tr = ~va
        Xtr, ytr = X[tr], y[tr]
        if nonneg:
            from scipy.optimize import nnls
            w, _ = nnls(Xtr, ytr)
        else:
            A = Xtr.T @ Xtr + ridge * np.eye(X.shape[1])
            w = np.linalg.solve(A, Xtr.T @ ytr)
        oof[va] = X[va] @ w
        coefs.append(w)
    return oof, np.array(coefs)


def ridge_positive_oof(Xcols, y, fold, alpha=1.66):
    """sklearn Ridge(positive=True, fit_intercept=True) — rogii-ridge-sp45-proj NB と同型。"""
    from sklearn.linear_model import Ridge
    X = np.column_stack(Xcols)
    oof = np.empty(len(y))
    coefs = []
    for f in range(K):
        va = fold == f; tr = ~va
        m = Ridge(alpha=alpha, positive=True, fit_intercept=True)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        coefs.append(np.r_[m.intercept_, m.coef_])
    return oof, np.array(coefs)


def gbdt_oof(Xcols, names, y, fold, n_est=1200, num_leaves=63, lr=0.03, min_child=200,
             reg_lambda=20.0, subsample=0.7):
    """per-point LightGBM(強正則化)。well/tw fold で OOF。"""
    import lightgbm as lgb
    X = pd.DataFrame({n: c for n, c in zip(names, Xcols)})
    oof = np.empty(len(y))
    for f in range(K):
        va = fold == f; tr = ~va
        m = lgb.LGBMRegressor(boosting_type="gbdt", num_leaves=num_leaves, learning_rate=lr,
                              n_estimators=n_est, min_child_samples=min_child, subsample=subsample,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=reg_lambda,
                              reg_alpha=0.1, objective="regression", verbose=-1, n_jobs=-1)
        # early stopping on a slice of train (avoid val leak)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va])
    return oof


# =============================================================================
# per-well sufficient stats + gated-per-well (exp019 architecture)
# =============================================================================
def per_well_stats(sel, uk, y, well):
    """residual r = a*sel + b*uk - y. SSE = a²Saa+b²Sbb+2ab Sab+2a Sae+2b Sbe+See."""
    uw = list(dict.fromkeys(well.tolist()))
    idx = pd.Series(np.arange(len(well))).groupby(well, sort=False).apply(lambda s: s.values)
    rows = []
    for w in uw:
        ii = idx[w]
        s = sel[ii]; u = uk[ii]; t = y[ii]
        rows.append(dict(wid=w, n=len(ii),
                         Saa=float(s @ s), Sbb=float(u @ u), Sab=float(s @ u),
                         Sae=float(-(s @ t)), Sbe=float(-(u @ t)), See=float(t @ t)))
    return pd.DataFrame(rows)


def pooled_blend(sw, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sse = (a * a * sw.Saa + b * b * sw.Sbb + 2 * a * b * sw.Sab
           + 2 * a * sw.Sae + 2 * b * sw.Sbe + sw.See).to_numpy()
    return float(np.sqrt(sse.sum() / sw.n.sum()))


def fit_global_ab(sw):
    A = np.array([[sw.Saa.sum(), sw.Sab.sum()], [sw.Sab.sum(), sw.Sbb.sum()]])
    c = -np.array([sw.Sae.sum(), sw.Sbe.sum()])
    ab = np.linalg.solve(A + 1e-6 * np.eye(2), c)
    return float(ab[0]), float(ab[1])


def oracle_ab(sw, clip=(-0.5, 2.0)):
    a = np.empty(len(sw)); b = np.empty(len(sw))
    for i in range(len(sw)):
        M = np.array([[sw.Saa.iloc[i], sw.Sab.iloc[i]], [sw.Sab.iloc[i], sw.Sbb.iloc[i]]])
        c = -np.array([sw.Sae.iloc[i], sw.Sbe.iloc[i]])
        try:
            ab = np.linalg.solve(M + 1e-3 * np.eye(2), c)
        except np.linalg.LinAlgError:
            ab = np.array(fit_global_ab(sw))
        a[i], b[i] = ab
    return np.clip(a, *clip), np.clip(b, *clip)


def gated_perwell_oof(sw, gate_well, gate_names, fold_well, lam=0.5):
    """per-well oracle (a*,b*) を gate(井単位)で GBDT 回帰 -> global へ lam 縮小。fold で honest。"""
    import lightgbm as lgb
    ao, bo = oracle_ab(sw)
    Xg = pd.DataFrame({n: gate_well[n] for n in gate_names})
    a_oof = np.empty(len(sw)); b_oof = np.empty(len(sw))
    P = dict(num_leaves=15, learning_rate=0.03, n_estimators=400, min_child_samples=30,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=20.0,
             reg_alpha=1.0, objective="regression", verbose=-1, n_jobs=-1)
    for f in range(K):
        va = fold_well == f; tr = ~va
        ga, gb = fit_global_ab(sw[tr])
        ma = lgb.LGBMRegressor(**P); ma.fit(Xg[tr], ao[tr])
        mb = lgb.LGBMRegressor(**P); mb.fit(Xg[tr], bo[tr])
        a_oof[va] = (1 - lam) * ga + lam * np.clip(ma.predict(Xg[va]), -0.5, 2.0)
        b_oof[va] = (1 - lam) * gb + lam * np.clip(mb.predict(Xg[va]), -0.5, 2.0)
    return a_oof, b_oof


# =============================================================================
# main
# =============================================================================
def main():
    t0 = time.time()
    D = load()
    sel, uk, cloud, beam, rawpf, y, well = (D["sel"], D["uk"], D["cloud"], D["beam"],
                                            D["rawpf"], D["y"], D["well"])
    gates, gate_cols, tw_map = D["gates"], D["gate_cols"], D["tw_map"]
    wf, tf = make_point_folds(well, tw_map)
    flat = rmse(np.zeros_like(y), y)
    print(f"rows={len(y)} wells={len(set(well))}  flat={flat:.4f} (exp001 15.9099)")
    print(f"well-fold sizes={np.bincount(wf)}  tw-fold sizes={np.bincount(tf)}\n")

    rows = []

    def report(name, oof_pred_well, oof_pred_tw=None, note=""):
        rw = rmse(oof_pred_well, y)
        rt = rmse(oof_pred_tw, y) if oof_pred_tw is not None else float("nan")
        gap = rt - rw if oof_pred_tw is not None else float("nan")
        rows.append(dict(combiner=name, well=rw, tw=rt, gap=gap, note=note))
        print(f"  {name:34s} well={rw:7.4f}  tw={rt:7.4f}  gap={gap:+.3f}  {note}")

    # ---- standalone (fixed predictions; well==tw) ----
    print("== standalone base ΔTVT (773 pooled) ==")
    for nm, arr in [("selector-PF (sp45)", sel), ("offset-UK-k4", uk),
                    ("cloud_comb (exp004 plane)", cloud), ("beam_mean", beam),
                    ("raw-PF (exp011)", rawpf), ("flat", np.zeros_like(y))]:
        print(f"  {nm:34s} pooled={rmse(arr,y):7.4f}")
    print()

    # ---- 1. linear 2-scalar (sel,uk), no intercept = exp019 style ----
    print("== combiners (well-fold / typewell-fold OOF) ==")
    oof_w, c_w = linear_oof([sel, uk], y, wf)
    oof_t, _ = linear_oof([sel, uk], y, tf)
    report("lin2 sel+uk (no-icpt)", oof_w, oof_t, note=f"a~{c_w[:,0].mean():.3f} b~{c_w[:,1].mean():.3f}")

    # ---- 2. linear 3-scalar add cloud_comb ----
    oof_w, c_w = linear_oof([sel, uk, cloud], y, wf)
    oof_t, _ = linear_oof([sel, uk, cloud], y, tf)
    report("lin3 +cloud_comb", oof_w, oof_t, note=f"w~{c_w.mean(0).round(3)}")

    # ---- 3. linear N add beam, rawpf ----
    oof_w, c_w = linear_oof([sel, uk, cloud, beam, rawpf], y, wf)
    oof_t, _ = linear_oof([sel, uk, cloud, beam, rawpf], y, tf)
    report("linN +cloud+beam+rawpf", oof_w, oof_t, note=f"w~{c_w.mean(0).round(2)}")

    # ---- 4. NNLS (non-negative) sel+uk+cloud+beam+rawpf ----
    oof_w, c_w = linear_oof([sel, uk, cloud, beam, rawpf], y, wf, nonneg=True)
    oof_t, _ = linear_oof([sel, uk, cloud, beam, rawpf], y, tf, nonneg=True)
    report("NNLS sel+uk+cloud+beam+rawpf", oof_w, oof_t, note=f"w~{c_w.mean(0).round(2)}")

    # ---- 5. ridge positive (NB style) ----
    oof_w, _ = ridge_positive_oof([sel, uk, cloud, beam, rawpf], y, wf, alpha=1.66)
    oof_t, _ = ridge_positive_oof([sel, uk, cloud, beam, rawpf], y, tf, alpha=1.66)
    report("ridge+ (sel,uk,cloud,beam,rawpf)", oof_w, oof_t, note="NB-style positive")

    # ---- 6. regime handoff (md_since gated sel<->uk) ----
    md = gates["md_since"]
    thr = 980.0  # exp033 regime boundary: near anchor PF wins, far offset wins
    oof_w = np.empty(len(y)); oof_t = np.empty(len(y))
    for fold, oof in [(wf, oof_w), (tf, oof_t)]:
        for f in range(K):
            va = fold == f; tr = ~va
            for sub_tr, sub_va in [(tr & (md <= thr), va & (md <= thr)),
                                   (tr & (md > thr), va & (md > thr))]:
                X = np.column_stack([sel[sub_tr], uk[sub_tr]])
                w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(2), X.T @ y[sub_tr])
                oof[sub_va] = np.column_stack([sel[sub_va], uk[sub_va]]) @ w
    report(f"regime md_since@{thr:.0f} (sel|uk)", oof_w, oof_t, note="near->PF far->UK")

    # ---- 7. GBDT per-point: components only ----
    comp_cols = [sel, uk, cloud, beam, rawpf]
    comp_names = ["sel", "uk", "cloud", "beam", "rawpf"]
    oof_w = gbdt_oof(comp_cols, comp_names, y, wf)
    oof_t = gbdt_oof(comp_cols, comp_names, y, tf)
    report("GBDT comps only", oof_w, oof_t, note="exp019 warns: tw overfit")

    # ---- 8. GBDT per-point: components + gates ----
    g_cols = comp_cols + [gates[g] for g in gate_cols]
    g_names = comp_names + gate_cols
    oof_w = gbdt_oof(g_cols, g_names, y, wf)
    oof_t = gbdt_oof(g_cols, g_names, y, tf)
    report("GBDT comps+gates", oof_w, oof_t, note=f"{len(g_names)} feats")

    # ---- 9. gated-per-well (exp019 architecture; sel,uk + gate@well) ----
    sw = per_well_stats(sel, uk, y, well)
    # well-level gate features (median per well)
    gate_well = {}
    gw_names = ["md_since", "cloud_knn_dist", "pfx_rmse", "pf_ancc_std", "sel_seed_std",
                "known_len", "eval_len", "ktvt_std", "frm_rmse_ANCC"]
    gw_names = [g for g in gw_names if g in gates]
    well_index = pd.Series(np.arange(len(well))).groupby(well, sort=False).apply(lambda s: s.values)
    for g in gw_names:
        arr = gates[g]
        gate_well[g] = np.array([np.nanmedian(arr[well_index[w]]) for w in sw.wid])
    # folds at well level (same scheme as point folds)
    uw = list(sw.wid)
    wrank = {w: i for i, w in enumerate(sorted(uw))}
    wfold_well = np.array([wrank[w] % K for w in uw])
    groups = sorted(set(int(tw_map.get(w, -1)) for w in uw))
    gfold = {gg: i % K for i, gg in enumerate(groups)}
    tfold_well = np.array([gfold[int(tw_map.get(w, -1))] for w in uw])

    ga, gb = fit_global_ab(sw)
    print(f"\n  [gated] global a={ga:.3f} b={gb:.3f}  pooled={pooled_blend(sw, ga, gb):.4f}")
    ao, bo = oracle_ab(sw)
    print(f"  [gated] per-well LINEAR oracle pooled={pooled_blend(sw, ao, bo):.4f} (ceiling)")
    for lam in (0.3, 0.5):
        aw, bw = gated_perwell_oof(sw, gate_well, gw_names, wfold_well, lam=lam)
        at, bt = gated_perwell_oof(sw, gate_well, gw_names, tfold_well, lam=lam)
        rw = pooled_blend(sw, aw, bw); rt = pooled_blend(sw, at, bt)
        rows.append(dict(combiner=f"gated-perwell lam={lam}", well=rw, tw=rt, gap=rt - rw,
                         note="sel,uk + gate@well -> GBDT -> shrink"))
        print(f"  {'gated-perwell lam='+str(lam):34s} well={rw:7.4f}  tw={rt:7.4f}  gap={rt-rw:+.3f}")

    # ---- summary + bootstrap CI of best robust linear ----
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "stack_results.csv", index=False)
    print("\n== summary (sorted by tw-fold, robust first) ==")
    print(res.sort_values("tw").to_string(index=False))

    # bootstrap CI (well) for lin2 sel+uk
    oof2, _ = linear_oof([sel, uk], y, wf)
    se = (oof2 - y) ** 2
    uwa = np.array(list(dict.fromkeys(well.tolist())))
    wi = pd.Series(np.arange(len(well))).groupby(well, sort=False).apply(lambda s: s.values)
    sse_w = np.array([se[wi[w]].sum() for w in uwa]); n_w = np.array([len(wi[w]) for w in uwa])
    boots = []
    for _ in range(2000):
        ii = RNG.integers(0, len(uwa), len(uwa))
        boots.append(np.sqrt(sse_w[ii].sum() / n_w[ii].sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nlin2 sel+uk well-bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]")

    # ---- full-773 fitted coefficients (for production predict_stack.py) ----
    print("\n== full-773 fitted coefficients (production) ==")
    def full_fit(cols, names, nonneg=False):
        X = np.column_stack(cols)
        if nonneg:
            from scipy.optimize import nnls
            w, _ = nnls(X, y)
        else:
            w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ y)
        print(f"  {'+'.join(names):28s} -> " + ", ".join(f"{n}={c:.5f}" for n, c in zip(names, w))
              + f"   pooled={rmse(X@w, y):.4f}")
        return w
    full_fit([sel, uk], ["sel", "uk"])
    full_fit([sel, uk, cloud], ["sel", "uk", "cloud"])
    full_fit([sel, uk, cloud], ["sel", "uk", "cloud"], nonneg=True)
    print(f"\ntotal {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
