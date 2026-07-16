"""
exp240 W2b — 増分レベル corr(ig_gr,dEGFDL)≈0 を受け、surface仮説に fair test:
  (1) 累積レベル cumsum(ig_gr) vs cumsum(dEGFDL)=EGFDL(相対地層面), cumsum(ig_geom) vs -cumsum(dZ)
      → 非定常トレンド相関の膨張に注意、detrend版も。
  (2) 平滑増分(rolling mean w=1,5,15,31,61)で ig_gr vs dEGFDL の相関(低周波surface追従の検出)
  (3) 直接 corr(ig_gr,dTVT_true) / corr(ig_geom,dTVT_true) / (ig_gr+ig_geom) vs dTVT_true
  (4) 幾何gated分解: inc ≈ g(GR)*(-dZ) か? ig_gr/(-dZ) の符号一致率など
per-well 全配列を _W2_cache.npz に保存(以降の解析は即時)。
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2
import probe_W2 as W2   # reuse _init/_process/pcorr


def pcorr(a, b):
    return W2.pcorr(a, b)


def roll_mean(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def main():
    t0 = time.time()
    wells = P2.PL.load_wells()
    wids = [w["wid"] for w in wells]
    ctx = mp.get_context("fork")
    with ctx.Pool(W2.NPROC, initializer=W2._init) as pool:
        results = pool.map(W2._process, wids, chunksize=8)
    print(f"[W2b] IG done {time.time()-t0:.1f}s")

    # ---- dump per-well cache ----
    keys = ["ig_gr", "ig_geom", "ig_tw", "inc_full", "delta", "pred_tvt",
            "dEGFDL", "dZ", "negdZ", "dTVT_true", "moddiff_gr"]
    ns = np.array([r["n"] for r in results])
    widarr = np.array([r["wid"] for r in results])
    cache = {"n": ns, "wid": widarr}
    for k in keys:
        cache[k] = np.concatenate([r[k] for r in results]).astype(np.float32)
    np.savez(os.path.join(HERE, "_W2_cache.npz"), **cache)
    print("[W2b] cache saved")

    # ---- (1) accumulated level ----
    def acc_corr(getA, getB, detrend=False):
        vals = []
        for r in results:
            a = np.cumsum(getA(r)); b = np.cumsum(getB(r))
            if detrend:
                # remove linear trend from both (isolates undulation shape)
                t = np.arange(len(a))
                a = a - np.polyval(np.polyfit(t, a, 1), t)
                b = b - np.polyval(np.polyfit(t, b, 1), t)
            vals.append(pcorr(a, b))
        return np.array(vals, float)

    acc = {}
    acc["cumIGgr__cumdEGFDL"] = acc_corr(lambda r: r["ig_gr"], lambda r: r["dEGFDL"])
    acc["cumIGgr__cumdEGFDL_detr"] = acc_corr(lambda r: r["ig_gr"], lambda r: r["dEGFDL"], detrend=True)
    acc["cumIGgeom__negcumdZ"] = acc_corr(lambda r: r["ig_geom"], lambda r: r["negdZ"])
    acc["cumIGgr__cumdTVT"] = acc_corr(lambda r: r["ig_gr"], lambda r: r["dTVT_true"])
    acc["cumIGgeom__cumdTVT"] = acc_corr(lambda r: r["ig_geom"], lambda r: r["dTVT_true"])
    # variance of EGFDL undulation explained by cumIGgr (per-well R^2 after linear fit, detrended)
    def perwell_R2_acc(getA, getB, detrend=True):
        r2s = []
        for r in results:
            a = np.cumsum(getA(r)); b = np.cumsum(getB(r))
            t = np.arange(len(a))
            if detrend:
                a = a - np.polyval(np.polyfit(t, a, 1), t)
                b = b - np.polyval(np.polyfit(t, b, 1), t)
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                r2s.append(np.nan); continue
            A = np.vstack([a, np.ones_like(a)]).T
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            yh = A @ coef
            r2s.append(1 - np.sum((b - yh)**2) / np.sum((b - b.mean())**2))
        return np.array(r2s, float)
    r2_surf = perwell_R2_acc(lambda r: r["ig_gr"], lambda r: r["dEGFDL"])

    # ---- (2) smoothed increment corr (multi-scale) ----
    windows = [1, 5, 15, 31, 61]
    sm = {}
    for w in windows:
        # pooled
        aa = np.concatenate([roll_mean(r["ig_gr"], w)[w:-w if w > 1 else None] for r in results])
        bb = np.concatenate([roll_mean(r["dEGFDL"], w)[w:-w if w > 1 else None] for r in results])
        sm[f"pooled_w{w}"] = pcorr(aa, bb)
        # per-well mean
        pw = []
        for r in results:
            a = roll_mean(r["ig_gr"], w); b = roll_mean(r["dEGFDL"], w)
            if w > 1:
                a = a[w:-w]; b = b[w:-w]
            pw.append(pcorr(a, b))
        sm[f"perwell_mean_w{w}"] = float(np.nanmean(pw))
    # also geom-gated version smoothed: ig_gr vs negdZ
    sm_neg = {}
    for w in windows:
        pw = []
        for r in results:
            a = roll_mean(r["ig_gr"], w); b = roll_mean(r["negdZ"], w)
            if w > 1:
                a = a[w:-w]; b = b[w:-w]
            pw.append(pcorr(a, b))
        sm_neg[f"perwell_mean_w{w}"] = float(np.nanmean(pw))

    # ---- (3) direct increment corr with dTVT_true & combined ----
    def pw_corr(getA, getB, drop0=True):
        return np.array([pcorr(getA(r)[1:] if drop0 else getA(r),
                               getB(r)[1:] if drop0 else getB(r)) for r in results], float)
    d = {}
    d["ig_gr__dTVT_true"] = pw_corr(lambda r: r["ig_gr"], lambda r: r["dTVT_true"])
    d["ig_geom__dTVT_true"] = pw_corr(lambda r: r["ig_geom"], lambda r: r["dTVT_true"])
    d["ig_gr_plus_geom__dTVT_true"] = pw_corr(lambda r: r["ig_gr"] + r["ig_geom"],
                                              lambda r: r["dTVT_true"])
    d["inc_full__dTVT_true"] = pw_corr(lambda r: r["inc_full"], lambda r: r["dTVT_true"])
    # multi-linear per-well: dTVT ~ a*ig_gr + b*ig_geom : does adding ig_gr beat ig_geom alone?
    r2_geom_only = []; r2_both = []
    for r in results:
        y = r["dTVT_true"][1:]
        xg = r["ig_geom"][1:]; xr = r["ig_gr"][1:]
        if np.std(y) < 1e-9:
            r2_geom_only.append(np.nan); r2_both.append(np.nan); continue
        Ag = np.vstack([xg, np.ones_like(xg)]).T
        cg, *_ = np.linalg.lstsq(Ag, y, rcond=None); yg = Ag @ cg
        r2_geom_only.append(1 - np.sum((y-yg)**2)/np.sum((y-y.mean())**2))
        Ab = np.vstack([xg, xr, np.ones_like(xg)]).T
        cb, *_ = np.linalg.lstsq(Ab, y, rcond=None); yb = Ab @ cb
        r2_both.append(1 - np.sum((y-yb)**2)/np.sum((y-y.mean())**2))
    r2_geom_only = np.array(r2_geom_only, float); r2_both = np.array(r2_both, float)

    # ---- (4) geometric gating: inc/ig_gr direction vs -dZ sign agreement ----
    # fraction of steps where sign(ig_gr)==sign(negdZ), weighted by |negdZ|
    sign_agree = []
    for r in results:
        a = r["ig_gr"]; b = r["negdZ"]
        m = np.abs(b) > np.percentile(np.abs(b), 50)
        if m.sum() < 10:
            sign_agree.append(np.nan); continue
        sign_agree.append(float(np.mean(np.sign(a[m]) == np.sign(b[m]))))
    sign_agree = np.array(sign_agree, float)

    def summ(a):
        a = a[np.isfinite(a)]
        return dict(mean=float(np.mean(a)), median=float(np.median(a)), n=int(len(a)),
                    q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)))

    out = dict(
        accumulated={k: summ(v) for k, v in acc.items()},
        surface_R2_from_cumIGgr_detrended=summ(r2_surf),
        smoothed_ig_gr__dEGFDL=sm,
        smoothed_ig_gr__negdZ=sm_neg,
        direct_increment={k: summ(v) for k, v in d.items()},
        dTVT_R2_geom_only=summ(r2_geom_only),
        dTVT_R2_geom_plus_gr=summ(r2_both),
        dTVT_R2_gr_uplift=float(np.nanmean(r2_both) - np.nanmean(r2_geom_only)),
        gating_sign_agree_ig_gr_vs_negdZ=summ(sign_agree),
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(HERE, "res_W2b.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
