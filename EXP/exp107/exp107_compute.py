"""
exp107 — 局所(近傍井のみ)バリオグラム vs 全773井グローバルバリオグラム

ユーザ提案: 現状は train773井で1本のグローバルバリオグラムを作り「空間相関は全域で均一」と仮定している。
実際はその仮定がズレるので、**近傍井のみから局所バリオグラム**を作れば地域ごとの相関構造を捉えられて
局所ズレに強いのでは。トレードオフ=近傍だけだと標本が少なく不安定。
→ **バリオグラム作成の近傍井数 K_vgm は、クリギング予測の近傍井数 K_pred(=4, exp029確定)と別でよい**。
   K_vgm と 局所⇔グローバル収縮 α を調整して検証する。

設計:
  - K_pred = 4 固定(exp029)。eval/凸包/近傍選択は exp104 と同一(検算 flat=15.9099)。
  - 各 target 井について K_vgm 最近傍井の点群から **局所**バリオグラムを地層別に推定(対象井は除外=leak-free)。
  - 安定化ノブ α: 局所経験セミバリオグラムを グローバルモデル曲線へ収縮:
       γ_target(bin) = α·γ_local_emp(bin) + (1-α)·γ_global(bin)   (局所pair数<MINは γ_global)
     α=0 ≈ グローバル(健全性: ~10.64 に一致のはず)、α=1 = 純局所。
  - グリッド: K_vgm ∈ {4,6,8,12,20,30,50}, α ∈ {0.0,0.5,1.0}。+ 真のグローバル(partA)基準。
  - 速度: 全6地層は完全平行(exp106)なので **掃引は代表EGFDL単独**(baseline単独=10.41)で相対比較。
    勝ち config のみ後で 6地層blend で確定(exp107_confirm.py)。
  - 距離行列は config 間で不変 → 1井1回だけ計算しキャッシュ、config 毎は γ 評価+solveのみ。

実行: EXP/exp008/.venv/bin/python EXP/exp107/exp107_compute.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L, RIDGE = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L, E.RIDGE
BINS = E.VGM_BINS
DOM = "EGFDL"
K_PRED = 4
K_VGM_GRID = [4, 6, 8, 12, 20, 30, 50]
ALPHA_GRID = [0.0, 0.5, 1.0]
VGM_CLOUD_CAP = 400          # 局所点群の上限(計算量)
MAX_PAIRS = 200_000


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def gfun(vgm, h):
    return E.MODELS[vgm["model"]](h, vgm["c0"], vgm["c"], vgm["a"])


def emp_semivariance(Xp, Yp, vp, rng):
    """局所点群の経験セミバリオグラム(局所1次平面除去後)。返り: lag_mean[bin], gamma[bin], n[bin]。"""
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
    iu, ju = np.triu_indices(len(Xp), k=1)
    if len(iu) > MAX_PAIRS:
        p = rng.choice(len(iu), MAX_PAIRS, replace=False); iu, ju = iu[p], ju[p]
    h = np.hypot(Xp[iu] - Xp[ju], Yp[iu] - Yp[ju])
    sv = 0.5 * (r[iu] - r[ju]) ** 2
    nb = len(BINS) - 1
    idx = np.digitize(h, BINS) - 1
    lag = np.full(nb, np.nan); gam = np.full(nb, np.nan); cnt = np.zeros(nb, int)
    for b in range(nb):
        mb = idx == b
        c = int(mb.sum())
        if c:
            lag[b] = h[mb].mean(); gam[b] = sv[mb].mean(); cnt[b] = c
    return lag, gam, cnt


def fit_blended(lag, gam, cnt, gvgm, alpha, minpairs=30):
    """局所経験 γ を グローバル曲線へ α 収縮 → exp/sph を fit。"""
    nb = len(BINS) - 1
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    lags_use = np.where(cnt > 0, lag, centers)
    gglob = gfun(gvgm, lags_use)
    # 局所pairが十分な bin のみ局所を採用、不足は global
    use_local = cnt >= minpairs
    gtarget = np.where(use_local, alpha * np.where(cnt > 0, gam, gglob) + (1 - alpha) * gglob, gglob)
    w = np.where(use_local, cnt.astype(float), 1.0)
    # _fit_one は (lags, gamma, npairs, model) を取り weighted fit
    best = min((E._fit_one(lags_use, gtarget, w, mdl) for mdl in ("exp", "sph")),
               key=lambda d: d["rmse"])
    return best


def krige_solve(nX, nY, vs, Xt, Yt, Hdd, Hdt, vgm):
    """距離行列キャッシュ版 UK。Hdd=data-data, Hdt=data-target。"""
    n = len(nX); M = Xt.shape[0]
    f = E.MODELS[vgm["model"]]
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = nX.mean(), nY.mean()
    F = np.c_[np.ones(n), nX - cx, nY - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + RIDGE * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n] = g0; rhs[n:] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return (sol[:n] * vs[:, None]).sum(0)


_G = {}
def _init(ref, cloud, clouds, gvgm): _G.update(ref=ref, cloud=cloud, clouds=clouds, gvgm=gvgm)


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
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    flat = rmse(np.full(ev.sum(), anchor), TVT[ev])

    # 近傍井(K_vgm最大まで)
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); names = oth.index.values

    # ---- 予測用 K_PRED 近傍の点群 + 距離行列(config 不変)----
    nbw_pred = set(names[order[:K_PRED]].tolist())
    mask = np.fromiter((ww in nbw_pred for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    fv = cloud[DOM][sel]; mok = np.isfinite(fv)
    nX, nY, vs = cloud["X"][sel][mok], cloud["Y"][sel][mok], fv[mok]
    if len(nX) < MIN:
        return None
    Hdd = np.hypot(nX[:, None] - nX[None, :], nY[:, None] - nY[None, :])
    Hdt = np.hypot(nX[:, None] - Xe[None, :], nY[:, None] - Ye[None, :])

    # ---- K_vgm 毎: 局所経験セミバリオグラム(α 非依存)を1回計算 ----
    emp = {}
    for kvg in K_VGM_GRID:
        vw = names[order[:kvg]]
        Xp = np.concatenate([clouds[n]["X"] for n in vw])
        Yp = np.concatenate([clouds[n]["Y"] for n in vw])
        vp = np.concatenate([clouds[n][DOM] for n in vw])
        emp[kvg] = emp_semivariance(Xp, Yp, vp, rng)

    rec = {"wid": w, "n": int(ev.sum()), "flat": flat}
    # global 基準(partA をそのまま)
    pg = anchor + (-Ze + krige_solve(nX, nY, vs, Xe, Ye, Hdd, Hdt, gvgm))
    pg = pg - pg[aidx] + anchor
    drift = np.clip(pg - anchor, -CAP, CAP); pg = anchor + drift
    rec["rmse_global"] = rmse(pg[ev], TVT[ev])

    for kvg, al in itertools.product(K_VGM_GRID, ALPHA_GRID):
        e = emp[kvg]
        if e is None:
            rec[f"rmse_k{kvg}_a{al}"] = np.nan; continue
        vgm_loc = fit_blended(e[0], e[1], e[2], gvgm, al)
        p = anchor + (-Ze + krige_solve(nX, nY, vs, Xe, Ye, Hdd, Hdt, vgm_loc))
        p = p - p[aidx] + anchor
        drift = np.clip(p - anchor, -CAP, CAP); p = anchor + drift
        rec[f"rmse_k{kvg}_a{al}"] = rmse(p[ev], TVT[ev])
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
    well.to_csv(HERE / "exp107_well.csv")
    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))
    print(f"\n[exp107] wells={len(well)}  flat pooled={pooled('flat'):.4f} (期待15.9099)")
    print(f"[exp107] EGFDL単独 global基準(partA直)= {pooled('rmse_global'):.4f}  (exp106 EGFDL=10.41参考)")
    print(f"\n  {'K_vgm':>6} | " + " ".join(f"α={al:<4}" for al in ALPHA_GRID))
    best = (None, 1e9)
    for kvg in K_VGM_GRID:
        row = []
        for al in ALPHA_GRID:
            v = pooled(f"rmse_k{kvg}_a{al}"); row.append(v)
            if v < best[1]: best = ((kvg, al), v)
        print(f"  {kvg:>6} | " + " ".join(f"{v:6.3f}" for v in row))
    print(f"\n[exp107] α=0(≈global健全性チェック)行が global基準 {pooled('rmse_global'):.3f} に近いはず")
    print(f"[exp107] ★best local config: K_vgm={best[0][0]} α={best[0][1]} → {best[1]:.4f}  "
          f"(global基準 {pooled('rmse_global'):.4f}, Δ={best[1]-pooled('rmse_global'):+.4f})")
    json.dump({"best": best[0], "best_rmse": best[1], "global": pooled("rmse_global"),
               "flat": pooled("flat")}, open(HERE / "exp107_summary.json", "w"), indent=2)
    print("[done] exp107_well.csv, exp107_summary.json")


if __name__ == "__main__":
    main()
