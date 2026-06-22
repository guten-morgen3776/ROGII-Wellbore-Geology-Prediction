"""
exp107b — 局所バリオグラム「追加変種」スイープ (single-EGFDL proxy, full-773)

exp107 で全局所変種が global(10.369 EGFDL / 10.6414 6-blend)に劣ることを確認済。
ユーザ要求: より堅牢化した変種を HARD に試す。少なくとも以下:
  (1) local-RANGE-only   : global c0,c を保持し、range a のみ局所 fit(cap で制限)
  (2) local-NUGGET-only(robust) : 短ラグ(<=100ft)を robust に推定し c0 のみ局所、c/a は global
  (3) heavy shrinkage    : alpha in {0.1,0.2,0.3}
  (4) larger K_vgm       : {80,120}(安定化)
  (5) distance-weighted pooling : 近傍点群を target からの距離で重み付けして経験 γ を作る

設計は exp107_compute と完全同一(K_PRED=4, anchor/cap, 距離行列キャッシュ)。
single-EGFDL proxy で広く掃引(global EGFDL ~10.369)。flat 検算 ~15.9099。

実行: EXP/exp008/.venv/bin/python EXP/exp107/exp107b_variants.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
from exp107_compute import (emp_semivariance, fit_blended, gfun, krige_solve,
                            rmse, VGM_CLOUD_CAP, MAX_PAIRS)  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, RIDGE = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.RIDGE
BINS = E.VGM_BINS
DOM = "EGFDL"
K_PRED = 4

# a を局所 fit する時の上限(global a=2859 に対し、暴走を抑える複数 cap を試す)
A_CAPS = [2000.0, 3000.0, 4000.0]
# heavy shrinkage
ALPHAS_HEAVY = [0.1, 0.2, 0.3]
KVG_HEAVY = [20, 50]
# larger K_vgm(純局所と alpha 0.2 の両方)
KVG_LARGE = [80, 120]
ALPHAS_LARGE = [0.2, 1.0]


def fit_range_only(lag, gam, cnt, gvgm, a_cap, minpairs=30):
    """global c0,c を固定し、range a のみを局所経験 γ から fit(a<=a_cap)。
    モデルは global と同じ。γ(h)=c0+c*basis(h;a) で a だけ grid 探索。"""
    nb = len(BINS) - 1
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    lags_use = np.where(cnt > 0, lag, centers)
    use = (cnt >= minpairs) & np.isfinite(gam)
    if use.sum() < 3:
        return dict(gvgm)
    c0, c = gvgm["c0"], gvgm["c"]
    f = E.MODELS[gvgm["model"]]
    L, G, W = lags_use[use], gam[use], cnt[use].astype(float)
    a_grid = np.linspace(50.0, a_cap, 60)
    best_a, best_e = gvgm["a"], np.inf
    for a in a_grid:
        pred = c0 + c * f(L, 0.0, 1.0, a)
        e = np.sqrt(np.sum(W * (pred - G) ** 2) / W.sum())
        if e < best_e:
            best_e, best_a = e, a
    return {"model": gvgm["model"], "c0": c0, "c": c, "a": float(best_a)}


def fit_nugget_robust(Xp, Yp, vp, gvgm, rng, lag_cap=100.0, minpairs=20):
    """robust 短ラグ nugget: lag<=lag_cap の semivariance を median で推定し c0 にする。
    c/a は global 維持。c0 は [0, c0g+0.5*cg] に clip。"""
    m = np.isfinite(vp)
    Xp, Yp, vp = Xp[m], Yp[m], vp[m]
    if len(Xp) < MIN:
        return dict(gvgm)
    if len(Xp) > VGM_CLOUD_CAP:
        s = rng.choice(len(Xp), VGM_CLOUD_CAP, replace=False)
        Xp, Yp, vp = Xp[s], Yp[s], vp[s]
    A = np.c_[Xp, Yp, np.ones(len(Xp))]
    coef, *_ = np.linalg.lstsq(A, vp, rcond=None)
    r = vp - A @ coef
    iu, ju = np.triu_indices(len(Xp), k=1)
    if len(iu) > MAX_PAIRS:
        p = rng.choice(len(iu), MAX_PAIRS, replace=False); iu, ju = iu[p], ju[p]
    h = np.hypot(Xp[iu] - Xp[ju], Yp[iu] - Yp[ju])
    sv = 0.5 * (r[iu] - r[ju]) ** 2
    sel = h <= lag_cap
    if sel.sum() < minpairs:
        return dict(gvgm)
    # robust: median semivariance @short-lag(median(sv) ~ semivariance だが median は γ の
    # 1/0.455 倍にバイアス。短ラグ nugget 推定では median を 2*median で整合的にする慣例を用いる)
    c0_loc = float(2.0 * np.median(sv[sel]))   # E[0.5(d)^2]=γ; median(0.5 d^2)*2 ~ ロバスト γ
    c0_loc = float(np.clip(c0_loc, 0.0, gvgm["c0"] + 0.5 * gvgm["c"]))
    return {"model": gvgm["model"], "c0": c0_loc, "c": gvgm["c"], "a": gvgm["a"]}


def emp_semivariance_dw(Xp, Yp, vp, tx, ty, rng, dw_scale):
    """距離重み付き経験セミバリオグラム: pair の重みを target からの平均距離で減衰。
    w_pair = exp(-(d_i+d_j)/2 / dw_scale)。近傍 pair を重視して micro-region を強調。"""
    m = np.isfinite(vp)
    Xp, Yp, vp = Xp[m], Yp[m], vp[m]
    if len(Xp) < MIN:
        return None
    if len(Xp) > VGM_CLOUD_CAP:
        s = rng.choice(len(Xp), VGM_CLOUD_CAP, replace=False)
        Xp, Yp, vp = Xp[s], Yp[s], vp[s]
    A = np.c_[Xp, Yp, np.ones(len(Xp))]
    coef, *_ = np.linalg.lstsq(A, vp, rcond=None)
    r = vp - A @ coef
    dt = np.hypot(Xp - tx, Yp - ty)            # 各点 target 距離
    iu, ju = np.triu_indices(len(Xp), k=1)
    if len(iu) > MAX_PAIRS:
        p = rng.choice(len(iu), MAX_PAIRS, replace=False); iu, ju = iu[p], ju[p]
    h = np.hypot(Xp[iu] - Xp[ju], Yp[iu] - Yp[ju])
    sv = 0.5 * (r[iu] - r[ju]) ** 2
    pw = np.exp(-0.5 * (dt[iu] + dt[ju]) / dw_scale)
    nb = len(BINS) - 1
    idx = np.digitize(h, BINS) - 1
    lag = np.full(nb, np.nan); gam = np.full(nb, np.nan); cnt = np.zeros(nb)  # cnt=effective wt
    for b in range(nb):
        mb = idx == b
        W = pw[mb].sum()
        if mb.sum() and W > 0:
            lag[b] = np.average(h[mb], weights=pw[mb])
            gam[b] = np.average(sv[mb], weights=pw[mb])
            cnt[b] = W   # effective weight として渡す(fit_blended は cnt>=minpairs を使うので scale 注意)
    return lag, gam, cnt


_G = {}
def _init(ref, cloud, clouds, gvgm): _G.update(ref=ref, cloud=cloud, clouds=clouds, gvgm=gvgm)


def _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT):
    p = anchor + (-Ze + krige_solve(nX, nY, vs, Xe, Ye, Hdd, Hdt, vgm))
    p = p - p[aidx] + anchor
    drift = np.clip(p - anchor, -CAP, CAP); p = anchor + drift
    return rmse(p[ev], TVT[ev])


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y", DOM])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, clouds, gvgm = _G["ref"], _G["cloud"], _G["clouds"], _G["gvgm"]
    rng = np.random.default_rng(abs(hash(w)) % (2**32))
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx])
    flat = rmse(np.full(ev.sum(), anchor), TVT[ev])

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); names = oth.index.values

    nbw_pred = set(names[order[:K_PRED]].tolist())
    mask = np.fromiter((ww in nbw_pred for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    fv = cloud[DOM][sel]; mok = np.isfinite(fv)
    nX, nY, vs = cloud["X"][sel][mok], cloud["Y"][sel][mok], fv[mok]
    if len(nX) < MIN:
        return None
    Hdd = np.hypot(nX[:, None] - nX[None, :], nY[:, None] - nY[None, :])
    Hdt = np.hypot(nX[:, None] - Xe[None, :], nY[:, None] - Ye[None, :])

    rec = {"wid": w, "n": int(ev.sum()), "flat": flat}
    rec["rmse_global"] = _predict(gvgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)

    # 局所点群の連結(K_vgm 別)。最大の K を一度作り subset。
    def pts(kvg):
        vw = names[order[:kvg]]
        return (np.concatenate([clouds[n]["X"] for n in vw]),
                np.concatenate([clouds[n]["Y"] for n in vw]),
                np.concatenate([clouds[n][DOM] for n in vw]))

    # (1) local-RANGE-only : K_vgm=20,50 で a のみ局所、a_cap 変化
    for kvg in (20, 50):
        Xp, Yp, vp = pts(kvg)
        e = emp_semivariance(Xp, Yp, vp, rng)
        for ac in A_CAPS:
            if e is None:
                rec[f"rng_k{kvg}_cap{int(ac)}"] = np.nan; continue
            vgm = fit_range_only(e[0], e[1], e[2], gvgm, ac)
            rec[f"rng_k{kvg}_cap{int(ac)}"] = _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)

    # (2) local-NUGGET-only robust : K_vgm=20,50, lag_cap 50/100/150
    for kvg in (20, 50):
        Xp, Yp, vp = pts(kvg)
        for lc in (50.0, 100.0, 150.0):
            vgm = fit_nugget_robust(Xp, Yp, vp, gvgm, rng, lag_cap=lc)
            rec[f"nugR_k{kvg}_lc{int(lc)}"] = _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)

    # (3) heavy shrinkage alpha in {0.1,0.2,0.3} x K_vgm in {20,50}
    for kvg in KVG_HEAVY:
        Xp, Yp, vp = pts(kvg)
        e = emp_semivariance(Xp, Yp, vp, rng)
        for al in ALPHAS_HEAVY:
            if e is None:
                rec[f"shr_k{kvg}_a{al}"] = np.nan; continue
            vgm = fit_blended(e[0], e[1], e[2], gvgm, al)
            rec[f"shr_k{kvg}_a{al}"] = _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)

    # (4) larger K_vgm in {80,120} x alpha in {0.2,1.0}
    for kvg in KVG_LARGE:
        Xp, Yp, vp = pts(kvg)
        e = emp_semivariance(Xp, Yp, vp, rng)
        for al in ALPHAS_LARGE:
            if e is None:
                rec[f"big_k{kvg}_a{al}"] = np.nan; continue
            vgm = fit_blended(e[0], e[1], e[2], gvgm, al)
            rec[f"big_k{kvg}_a{al}"] = _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)

    # (5) distance-weighted pooling : K_vgm=20,50 x dw_scale x alpha
    for kvg in (20, 50):
        Xp, Yp, vp = pts(kvg)
        for dw in (1000.0, 3000.0):
            e = emp_semivariance_dw(Xp, Yp, vp, tx, ty, rng, dw)
            for al in (0.2, 1.0):
                if e is None:
                    rec[f"dw_k{kvg}_s{int(dw)}_a{al}"] = np.nan; continue
                # dw の cnt は effective weight(小さい)→ minpairs を緩めるため scale up
                cnt_scaled = e[2] / max(e[2].max(), 1e-9) * 200.0
                vgm = fit_blended(e[0], e[1], cnt_scaled, gvgm, al)
                rec[f"dw_k{kvg}_s{int(dw)}_a{al}"] = _predict(vgm, anchor, aidx, Xe, Ye, Ze, nX, nY, vs, Hdd, Hdt, ev, TVT)
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    gvgm_all = E.fit_global_variograms(ref, clouds, verbose=False)
    gvgm = gvgm_all[DOM]
    print(f"[global vgm {DOM}] model={gvgm['model']} c0={gvgm['c0']:.1f} c={gvgm['c']:.1f} a={gvgm['a']:.0f}")
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, clouds, gvgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    well.to_csv(HERE / "exp107b_well.csv")
    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.nansum(well[col].values ** 2 * n) / n.sum()))
    g = pooled("rmse_global")
    print(f"\n[exp107b] wells={len(well)}  flat pooled={pooled('flat'):.4f} (期待15.9099)")
    print(f"[exp107b] EGFDL single-proxy global = {g:.4f} (期待 ~10.369)")
    cols = [c for c in well.columns if c not in ("n", "flat", "rmse_global")]
    rows = []
    for c in cols:
        v = pooled(c)
        rows.append((c, v, v - g))
    rows.sort(key=lambda r: r[1])
    print(f"\n{'config':28} {'pooled':>9} {'Δvs_global':>11}")
    print(f"{'global':28} {g:9.4f} {0.0:11.4f}")
    for c, v, d in rows:
        flag = "  <<< BEATS" if d < -1e-4 else ""
        print(f"{c:28} {v:9.4f} {d:+11.4f}{flag}")
    best = rows[0]
    print(f"\n[exp107b] best variant = {best[0]}  {best[1]:.4f}  Δ={best[2]:+.4f}")
    beats = [r for r in rows if r[2] < -1e-4]
    print(f"[exp107b] variants beating global: {len(beats)}")
    json.dump({"global": g, "best": best[0], "best_rmse": best[1],
               "beats_global": [list(r) for r in beats]},
              open(HERE / "exp107b_summary.json", "w"), indent=2)
    print("[done] exp107b_well.csv, exp107b_summary.json")


if __name__ == "__main__":
    main()
