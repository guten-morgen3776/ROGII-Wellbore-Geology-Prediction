"""
exp240 W2 — ★GR駆動補正の物理的中身:
「弱い GR が WARP 内部で何を計算しているか」を物理量で正の分解。
主張: dTVT = dEGFDL - dZ (exp116)。幾何駆動増分が -dZ(既知の縦運動)を、
GR駆動増分が dEGFDL(地層面のうねり)を運ぶ。→ 精度の正体。

GR駆動増分を2経路で取得:
  (a) IG: P2.grouped_ig_increment の ig_gr (展開済み単一 WARP の内部, mean-baseline IG)
  (b) model-diff: (P_all_notw - P_geom) の階差 (exp214 独立学習2モデルの差 = GR を足した効果)

出力: res_W2.json (全数値) / figs/W2_*.png
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2

N_STEPS = 32
NPROC = 6

# ---- globals for workers ----
_G = {}


def _init():
    dev = P2.PL.get_device()
    wells = P2.PL.load_wells()
    assets = P2.PL.load_fold_assets(wells, device=dev)
    pr_g, tr_g = P2.load_exp214_ablation("geom")
    pr_a, tr_a = P2.load_exp214_ablation("all_notw")
    _G["dev"] = dev
    _G["wells"] = {w["wid"]: w for w in wells}
    _G["assets"] = assets
    _G["pr_g"] = pr_g
    _G["pr_a"] = pr_a


def _process(wid):
    w = _G["wells"][wid]
    a = _G["assets"][w["fold"]]
    ig = P2.grouped_ig_increment(a["model"], w["features"], w["tw_tokens"],
                                 a["norm"], _G["dev"], n_steps=N_STEPS)
    ig_gr = ig["ig_gr"].astype(np.float64)
    ig_geom = ig["ig_geom"].astype(np.float64)
    ig_tw = ig["ig_tw"].astype(np.float64)
    inc_full = ig["inc_full"].astype(np.float64)
    delta = np.cumsum(inc_full)                       # pred TVT - last_tvt (absolute-level proxy)
    pred_tvt = delta + w["last_tvt"]

    # physical targets
    dEGFDL = P2.compute_dEGFDL(w)                      # dTVT + dZ  (地層面変化), s=0 -> 0
    z_rel = w["features"][:, 7].astype(np.float64)
    dZ = np.concatenate([[0.0], np.diff(z_rel)])
    negdZ = -dZ
    tvt = w["target_tvt"].astype(np.float64)
    dTVT_true = np.concatenate([[0.0], np.diff(tvt)])

    # model-diff GR increment (b): last_tvt cancels in the difference
    D = _G["pr_a"][wid].astype(np.float64) - _G["pr_g"][wid].astype(np.float64)
    moddiff_gr = np.concatenate([[D[0]], np.diff(D)])  # increment of GR-added effect

    return dict(wid=wid, fold=int(w["fold"]), n=len(ig_gr),
                comp_rel=float(ig["completeness_rel"]),
                last_tvt=float(w["last_tvt"]),
                ig_gr=ig_gr, ig_geom=ig_geom, ig_tw=ig_tw, inc_full=inc_full,
                delta=delta, pred_tvt=pred_tvt,
                dEGFDL=dEGFDL, dZ=dZ, negdZ=negdZ, dTVT_true=dTVT_true,
                moddiff_gr=moddiff_gr)


def pcorr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a = a[m]; b = b[m]
    if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    t0 = time.time()
    _init_main = P2.PL.load_wells()
    wids = [w["wid"] for w in _init_main]
    print(f"[W2] {len(wids)} wells, n_steps={N_STEPS}, nproc={NPROC}")

    ctx = mp.get_context("fork")
    with ctx.Pool(NPROC, initializer=_init) as pool:
        results = pool.map(_process, wids, chunksize=8)
    print(f"[W2] IG done in {time.time()-t0:.1f}s")

    res = {r["wid"]: r for r in results}
    comp = np.array([r["comp_rel"] for r in results])
    print(f"[W2] completeness_rel: mean={comp.mean():.4f} max={comp.max():.4f} "
          f"(#>0.05={int((comp>0.05).sum())})")

    # ---- per-well correlations (drop s=0 where dEGFDL/dZ/dTVT are artificial 0) ----
    def perwell(getter_a, getter_b, drop0=True):
        vals = []
        for r in results:
            a = getter_a(r); b = getter_b(r)
            if drop0:
                a = a[1:]; b = b[1:]
            vals.append(pcorr(a, b))
        return np.array(vals, float)

    pw = {}
    pw["ig_gr__dEGFDL"] = perwell(lambda r: r["ig_gr"], lambda r: r["dEGFDL"])
    pw["moddiff_gr__dEGFDL"] = perwell(lambda r: r["moddiff_gr"], lambda r: r["dEGFDL"])
    pw["ig_geom__negdZ"] = perwell(lambda r: r["ig_geom"], lambda r: r["negdZ"])
    pw["ig_gr__level"] = perwell(lambda r: r["ig_gr"], lambda r: r["delta"], drop0=False)   # 対照: 無相関のはず
    pw["ig_gr__predTVT"] = perwell(lambda r: r["ig_gr"], lambda r: r["pred_tvt"], drop0=False)
    pw["inc_full__dTVT_true"] = perwell(lambda r: r["inc_full"], lambda r: r["dTVT_true"])
    pw["ig_gr__moddiff_gr"] = perwell(lambda r: r["ig_gr"], lambda r: r["moddiff_gr"])  # 2経路一致
    pw["ig_gr__negdZ"] = perwell(lambda r: r["ig_gr"], lambda r: r["negdZ"])   # GR が幾何項に漏れてないか
    pw["ig_geom__dEGFDL"] = perwell(lambda r: r["ig_geom"], lambda r: r["dEGFDL"])  # 幾何が surface に漏れてないか

    # ---- pooled correlations (concatenate, drop s=0) ----
    def pool_concat(key, drop0=True):
        return np.concatenate([r[key][1:] if drop0 else r[key] for r in results])

    P_ig_gr = pool_concat("ig_gr"); P_ig_gr_all = pool_concat("ig_gr", drop0=False)
    P_ig_geom = pool_concat("ig_geom")
    P_dEGFDL = pool_concat("dEGFDL"); P_negdZ = pool_concat("negdZ")
    P_delta = pool_concat("delta", drop0=False)
    P_pred = pool_concat("pred_tvt", drop0=False)
    P_inc = pool_concat("inc_full"); P_dTVT = pool_concat("dTVT_true")
    P_moddiff = pool_concat("moddiff_gr"); P_moddiff_all = pool_concat("moddiff_gr", drop0=False)

    pooled = {}
    pooled["ig_gr__dEGFDL"] = pcorr(P_ig_gr, P_dEGFDL)
    pooled["moddiff_gr__dEGFDL"] = pcorr(P_moddiff, P_dEGFDL)
    pooled["ig_geom__negdZ"] = pcorr(P_ig_geom, P_negdZ)
    pooled["ig_gr__level"] = pcorr(P_ig_gr_all, P_delta)
    pooled["ig_gr__predTVT"] = pcorr(P_ig_gr_all, P_pred)
    pooled["inc_full__dTVT_true"] = pcorr(P_inc, P_dTVT)
    pooled["ig_gr__moddiff_gr"] = pcorr(P_ig_gr, P_moddiff)
    pooled["ig_gr__negdZ"] = pcorr(P_ig_gr, P_negdZ)
    pooled["ig_geom__dEGFDL"] = pcorr(P_ig_geom, P_dEGFDL)

    # ---- lag scan pooled corr(ig_gr, dEGFDL) over lag in -5..5 ----
    # positive lag: ig_gr shifted forward relative to dEGFDL
    lags = list(range(-5, 6))
    lag_corr = {}
    for L in lags:
        aa = []; bb = []
        for r in results:
            g = r["ig_gr"]; d = r["dEGFDL"]
            if L >= 0:
                a = g[L:]; b = d[:len(d) - L] if L > 0 else d
            else:
                a = g[:len(g) + L]; b = d[-L:]
            # also drop first sample corresponding to artificial 0 if present in b window
            aa.append(a); bb.append(b)
        aa = np.concatenate(aa); bb = np.concatenate(bb)
        lag_corr[L] = pcorr(aa, bb)
    best_lag = max(lag_corr, key=lambda k: (lag_corr[k] if np.isfinite(lag_corr[k]) else -9))

    # ---- R²: how much of dEGFDL variance ig_gr explains (pooled linear fit) ----
    # regression dEGFDL ~ a*ig_gr + b  (pooled, drop0)
    def lin_r2_slope(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]; y = y[m]
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = A @ coef
        ss_res = np.sum((y - yhat) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        return float(r2), float(coef[0]), float(coef[1])
    r2_gr, slope_gr, icpt_gr = lin_r2_slope(P_ig_gr, P_dEGFDL)          # dEGFDL = slope*ig_gr
    r2_geom, slope_geom, icpt_geom = lin_r2_slope(P_ig_geom, P_negdZ)   # negdZ = slope*ig_geom
    # combined predictor: dEGFDL ~ a*ig_gr + b (already) vs adding geom (should not help much)
    def lin_r2_multi(Xcols, y):
        m = np.all([np.isfinite(c) for c in Xcols], axis=0) & np.isfinite(y)
        X = np.vstack([c[m] for c in Xcols] + [np.ones(m.sum())]).T
        yy = y[m]
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        yhat = X @ coef
        r2 = 1 - np.sum((yy - yhat) ** 2) / np.sum((yy - yy.mean()) ** 2)
        return float(r2), coef.tolist()
    r2_gr_geom, _ = lin_r2_multi([P_ig_gr, P_ig_geom], P_dEGFDL)

    # per-well R² of dEGFDL~ig_gr (nugget context): accumulated residual -> level offset
    perwell_r2 = []
    perwell_resid_level_std = []   # std of cumsum(dEGFDL - fitted ig_gr) = accumulated surface error
    for r in results:
        x = r["ig_gr"][1:]; y = r["dEGFDL"][1:]
        if len(x) < 10 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
            perwell_r2.append(np.nan); perwell_resid_level_std.append(np.nan); continue
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = A @ coef
        ss_res = np.sum((y - yhat) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
        perwell_r2.append(1 - ss_res / ss_tot)
        resid = y - yhat
        perwell_resid_level_std.append(float(np.std(np.cumsum(resid))))
    perwell_r2 = np.array(perwell_r2, float)
    perwell_resid_level_std = np.array(perwell_resid_level_std, float)

    # magnitude context
    mag = dict(
        std_ig_gr=float(np.std(P_ig_gr)), std_ig_geom=float(np.std(P_ig_geom)),
        std_dEGFDL=float(np.std(P_dEGFDL)), std_negdZ=float(np.std(P_negdZ)),
        std_inc_full=float(np.std(P_inc)), std_dTVT_true=float(np.std(P_dTVT)),
        mean_abs_ig_gr=float(np.mean(np.abs(P_ig_gr))),
        mean_abs_ig_geom=float(np.mean(np.abs(P_ig_geom))),
    )

    def summ(a):
        a = a[np.isfinite(a)]
        return dict(mean=float(np.mean(a)), median=float(np.median(a)),
                    q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)),
                    n=int(len(a)))

    out = dict(
        n_wells=len(results), n_steps=N_STEPS,
        completeness=dict(mean=float(comp.mean()), max=float(comp.max()),
                          n_over_0p05=int((comp > 0.05).sum())),
        pooled=pooled,
        perwell_summary={k: summ(v) for k, v in pw.items()},
        lag_corr={str(k): (None if not np.isfinite(v) else round(v, 4)) for k, v in lag_corr.items()},
        best_lag=int(best_lag),
        r2=dict(dEGFDL_from_ig_gr=r2_gr, slope_ig_gr=slope_gr, intercept_ig_gr=icpt_gr,
                negdZ_from_ig_geom=r2_geom, slope_ig_geom=slope_geom,
                dEGFDL_from_ig_gr_plus_geom=r2_gr_geom),
        perwell_r2_dEGFDL=summ(perwell_r2),
        perwell_resid_accum_level_std=summ(perwell_resid_level_std),
        magnitude=mag,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(HERE, "res_W2.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    # save arrays for figures (compact pooled subsample + representative wells)
    np.savez(os.path.join(HERE, "_W2_pooled.npz"),
             ig_gr=P_ig_gr.astype(np.float32), dEGFDL=P_dEGFDL.astype(np.float32),
             ig_gr_all=P_ig_gr_all.astype(np.float32), delta=P_delta.astype(np.float32),
             ig_geom=P_ig_geom.astype(np.float32), negdZ=P_negdZ.astype(np.float32),
             moddiff_gr=P_moddiff.astype(np.float32),
             pw_ig_gr_dEGFDL=pw["ig_gr__dEGFDL"], pw_ig_gr_level=pw["ig_gr__level"],
             pw_ig_geom_negdZ=pw["ig_geom__negdZ"], perwell_r2=perwell_r2)
    # representative wells: median & good corr
    order = np.argsort(pw["ig_gr__dEGFDL"])
    valid = order[np.isfinite(pw["ig_gr__dEGFDL"][order])]
    rep = {}
    if len(valid):
        idx_med = valid[len(valid) // 2]
        idx_good = valid[-1]
        idx_lo = valid[len(valid) // 5]
        for tag, idx in [("good", idx_good), ("median", idx_med), ("low", idx_lo)]:
            r = results[idx]
            rep[tag] = dict(wid=r["wid"], corr=float(pw["ig_gr__dEGFDL"][idx]),
                            ig_gr=r["ig_gr"].astype(np.float32),
                            dEGFDL=r["dEGFDL"].astype(np.float32),
                            ig_geom=r["ig_geom"].astype(np.float32),
                            negdZ=r["negdZ"].astype(np.float32),
                            delta=r["delta"].astype(np.float32))
    np.savez(os.path.join(HERE, "_W2_rep.npz"), **{f"{t}_{k}": v for t, d in rep.items()
                                                   for k, v in d.items()},
             tags=list(rep.keys()))
    print("[W2] saved arrays")


if __name__ == "__main__":
    main()
