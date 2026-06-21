"""
exp106 — 「地層面(formation surface)推定の誤差は何で生じるか」を直接測る

★鍵: 6地層は完全平行(TVT-(-Z+form_c) の std=0.01ft, 全6地層で一致)で Z は厳密。
   よって anchored 予測の誤差は **完全に地層面の形状推定誤差**:
     err(x) = [form_kriged(x)-form_kriged(a)] - [form_true(x)-form_true(a)]   (Z と b_c は相殺)
   = exp104 の err_raw そのもの。Z は誤差にゼロ寄与。
   学習坑井は formation 列(ANCC..BUDA)が eval ゾーンも完全に既知 → **真の地層面 form_true が手に入る**
   ので、kriged vs true を直接突合できる(予測でなく観測)。

本 exp は地層面推定誤差の **発生源** を切り分けるため per-eval-point を出力:
  err_geo   : anchored 地層面誤差(EGFDL単独; err_raw と一致するか検算)
  dist_nn   : 最近傍データ点までの距離(ft)= クリギング内挿距離(range~2860ftに対し)
  krige_var : UK のクリギング分散(semivariance形, モデル自身の不確実性 σ²)
  krige_sd  : sqrt(krige_var)
  roughness : その点近傍の真の地層面の局所粗さ(TVT の窓2階差分の std)
  h, md_from_ps, eucl
別途: 近接異坑井ペアの半バリオグラム(empirical nugget=同一地点で坑井が食い違う量)を算出。

実行: EXP/exp008/.venv/bin/python EXP/exp106/exp106_compute.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
K = 4
DOM = "EGFDL"   # 代表地層(全地層平行なので形状は共通)


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def krige_uk_var(Xs, Ys, vs, Xt, Yt, vgm, ridge=E.RIDGE):
    """UK 予測 + クリギング分散(semivariance形)。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt); f = E.MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    pred = (lam * vs[:, None]).sum(0)
    var = (sol * rhs).sum(0)               # Σλγ + Σμf = UK kriging variance(semivariance形)
    return pred, np.maximum(var, 0.0)


def neighbors(df, w, ref, cloud, k):
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:k]].tolist())
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    return E._cap_idx(np.where(mask)[0])


def signed_hull_dist(nX, nY, Xq, Yq):
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(np.c_[nX, nY], qhull_options="QJ")
        A = hull.equations[:, :2]; b = hull.equations[:, 2]
        return ((np.c_[Xq, Yq] @ A.T) + b[None, :]).max(axis=1)
    except Exception:
        return np.full(len(Xq), np.nan)


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y", DOM])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    MD = df.MD.values; TVT = df.TVT.values
    form_true = df[DOM].values
    aidx = np.where(kn)[0][-1]
    sel = neighbors(df, w, ref, cloud, K)
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    fv = cloud[DOM][sel]; m = np.isfinite(fv)
    if m.sum() < MIN:
        return None
    form_k, kvar = krige_uk_var(nX[m], nY[m], fv[m], Xe, Ye, vgm[DOM])
    # anchored 地層面誤差(=TVT予測誤差 for EGFDL)
    base = -Ze + form_k
    pred = base - base[aidx]            # anchored shape, relative to anchor (anchor const drops in err)
    true_shape = (-Ze + form_true) - (-Ze[aidx] + form_true[aidx])
    err_geo = (pred - true_shape)       # = [formk-formk_a]-[formtrue-formtrue_a]
    # 局所粗さ: 真の地層面 (-Z+form_true)= TVT-b の 2階差分の窓std(31点窓)
    surf = -Ze + form_true
    d2 = np.zeros_like(surf); d2[1:-1] = surf[2:] - 2 * surf[1:-1] + surf[:-2]
    rough = pd.Series(d2).rolling(31, center=True, min_periods=5).std().values
    # 最近傍データ点距離
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[nX[m], nY[m]])
    dist_nn, _ = tree.query(np.c_[Xe[ev], Ye[ev]], k=1)
    h = signed_hull_dist(nX[m], nY[m], Xe[ev], Ye[ev])
    eucl = np.hypot(Xe[ev] - Xe[aidx], Ye[ev] - Ye[aidx])
    md_from_ps = MD[ev] - MD[aidx]
    pt = {
        "wid": np.array([w] * int(ev.sum())),
        "err_geo": err_geo[ev].astype(np.float32),
        "dist_nn": dist_nn.astype(np.float32),
        "krige_var": kvar[ev].astype(np.float32),
        "krige_sd": np.sqrt(kvar[ev]).astype(np.float32),
        "roughness": rough[ev].astype(np.float32),
        "h": h.astype(np.float32),
        "eucl": eucl.astype(np.float32),
        "md_from_ps": md_from_ps.astype(np.float32),
    }
    rec = {"wid": w, "n": int(ev.sum()),
           "rmse_geo": rmse(err_geo[ev], 0),
           "krige_sd_mean": float(np.sqrt(kvar[ev]).mean()),
           "dist_nn_mean": float(dist_nn.mean()),
           "rough_mean": float(np.nanmean(rough[ev])),
           "rough_known": float(np.nanmean(rough[kn]))}
    return rec, pt


def cross_well_nugget(clouds, vgm):
    """近接 異坑井 ペアの半バリオグラム(empirical nugget = 同一地点での坑井不一致)。
       局所1次平面除去後の残差で(variogram と同じ前処理)。"""
    rng = np.random.default_rng(0)
    wells = list(clouds.keys())
    samp = rng.choice(len(wells), min(150, len(wells)), replace=False)
    bins = np.array([0, 25, 50, 100, 200, 400, 800, 1600, 3200], float)
    sv = np.zeros(len(bins) - 1); cnt = np.zeros(len(bins) - 1, int)
    # 全点プール(代表地層) を作り KDTree で近接異坑井ペアを拾う
    Xs, Ys, Vs, Ws = [], [], [], []
    for i in samp:
        w = wells[i]; c = clouds[w]
        v = c[DOM]; mm = np.isfinite(v)
        Xs.append(c["X"][mm]); Ys.append(c["Y"][mm]); Vs.append(v[mm]); Ws.append(np.full(mm.sum(), i))
    Xs = np.concatenate(Xs); Ys = np.concatenate(Ys); Vs = np.concatenate(Vs); Ws = np.concatenate(Ws)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[Xs, Ys])
    pairs = tree.query_pairs(r=3200, output_type="ndarray")
    diffw = Ws[pairs[:, 0]] != Ws[pairs[:, 1]]   # 異坑井ペアのみ
    pairs = pairs[diffw]
    if len(pairs) > 3_000_000:
        pairs = pairs[rng.choice(len(pairs), 3_000_000, replace=False)]
    hh = np.hypot(Xs[pairs[:, 0]] - Xs[pairs[:, 1]], Ys[pairs[:, 0]] - Ys[pairs[:, 1]])
    gg = 0.5 * (Vs[pairs[:, 0]] - Vs[pairs[:, 1]]) ** 2
    idx = np.digitize(hh, bins) - 1
    out = []
    for b in range(len(bins) - 1):
        mb = idx == b
        if mb.sum() > 50:
            out.append((0.5 * (bins[b] + bins[b + 1]), float(gg[mb].mean()),
                        float(np.sqrt(gg[mb].mean() * 2)), int(mb.sum())))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    print(f"[vgm] {DOM}: c0={vgm[DOM]['c0']:.1f} c={vgm[DOM]['c']:.1f} a={vgm[DOM]['a']:.0f} "
          f"nugget_frac={vgm[DOM]['c0']/(vgm[DOM]['c0']+vgm[DOM]['c']):.2f} sqrt(c0)={np.sqrt(vgm[DOM]['c0']):.2f}ft")

    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame([r[0] for r in res]).set_index("wid")
    well.to_csv(HERE / "exp106_well.csv")
    keys = ["err_geo", "dist_nn", "krige_var", "krige_sd", "roughness", "h", "eucl", "md_from_ps"]
    point = {k: np.concatenate([r[1][k] for r in res]) for k in keys}
    point["wid"] = np.concatenate([r[1]["wid"] for r in res])
    np.savez_compressed(HERE / "exp106_point.npz", **point)

    # err_raw との整合(exp104)
    P4 = np.load(ROOT / "EXP" / "exp104" / "exp104_point.npz", allow_pickle=True)
    n = well["n"].values
    pooled = float(np.sqrt(np.sum(well["rmse_geo"].values ** 2 * n) / n.sum()))
    print(f"[geo] wells={len(well)} pts={len(point['err_geo'])}")
    print(f"[geo] pooled rmse_geo(EGFDL single)={pooled:.4f}  (exp104 rawuk blend=10.5105 参考)")
    print(f"[geo] krige_sd: mean={np.sqrt(point['krige_var']).mean():.2f}ft "
          f"(=モデル自身の不確実性; nugget floor sqrt(c0)={np.sqrt(vgm[DOM]['c0']):.2f})")
    print(f"[geo] |err_geo|: mean={np.abs(point['err_geo']).mean():.2f} "
          f"median={np.median(np.abs(point['err_geo'])):.2f}")

    print("\n[cross-well nugget] 近接異坑井ペアの半バリオグラム(同一地点での坑井不一致):")
    for lag, semiv, rmsd, cc in cross_well_nugget(clouds, vgm):
        print(f"   lag~{lag:6.0f}ft  γ={semiv:7.1f}  RMS差={rmsd:6.2f}ft  pairs={cc}")
    print("[done] exp106_well.csv, exp106_point.npz")


if __name__ == "__main__":
    main()
