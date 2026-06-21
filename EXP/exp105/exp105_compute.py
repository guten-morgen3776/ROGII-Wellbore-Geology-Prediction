"""
exp105 — 「何が精度のいい坑道と悪い坑道を分けるか」の深掘り 用 per-well 特徴生成

exp104 で「外挿の量は失敗の最弱予測子・効くのは PS距離×型井信頼度knerr」まで来た。
本 exp は **good vs bad well を分ける真の判別子** を honest OOS(typewell-group holdout)で確定する。
そのため per-well 特徴を **leak-free(予測時に既知) と oracle(eval真値使用=理解用/目的変数) に明確分離**して出力する。

★重要: rmse_flat(=坑井が eval で実際どれだけ暴れたか)は最良の相関だが **oracle**(予測時不明)。
   本 exp の眼目は「rmse_flat を近似する leak-free 特徴は何か」を honest OOS で見極めること。

LEAK-FREE 特徴(予測時に既知。eval の X,Y,Z は既知, TVT のみ未知):
  knerr_min, knerr_wmean, knerr_spread, knerr_nforms   … 既知ゾーンでの UK の TVTフィット誤差(=UK信頼度)
  frac_extrap, mean_h, max_h, p90_h, h_start, h_end, md_cross0  … eval点 vs 近傍凸包の幾何
  dip_pred, max_absdrift_pred, mean_drift_pred         … UK が予測した構造変化(eval真値不使用)
  nbR, align, nbdist_mean, nb_maxgap_deg, nb_area_log, nb_spread, reach_ratio  … 近傍井の配置幾何
  n_eval, md_len, well_len, n_known, md_known_len, anchor_tvt, z_range_eval     … 規模/既知ゾーン記述
  gr_tw_rmse_known, gr_tw_corr_known, gr_tw_cov        … 割当 typewell GR の代表性(既知TVTで照合, leak-free)
  group_size                                            … 同 typewell-group の train 井数

ORACLE(eval真値使用。判別の目的変数 / 誤差タイプ分解。予測子に使ってはいけない):
  rmse_raw, rmse_fin, rmse_flat, gain(=rmse_fin-rmse_flat)
  err_bias, err_trend(符号付err を md で回帰した傾き), err_scatter(回帰残差std), err_lin_r2
  level_frac(=bias²/MSE), drift_frac, scatter_frac      … 誤差のタイプ分解

実行: EXP/exp008/.venv/bin/python EXP/exp105/exp105_compute.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa: E402
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
K = 4


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def signed_hull_dist(nX, nY, Xq, Yq):
    from scipy.spatial import ConvexHull
    P = np.c_[nX, nY]
    try:
        hull = ConvexHull(P, qhull_options="QJ")
        A = hull.equations[:, :2]; b = hull.equations[:, 2]
        d = (np.c_[Xq, Yq] @ A.T) + b[None, :]
        return d.max(axis=1)
    except Exception:
        dx = np.maximum.reduce([nX.min() - Xq, Xq - nX.max(), np.zeros_like(Xq)])
        dy = np.maximum.reduce([nY.min() - Yq, Yq - nY.max(), np.zeros_like(Yq)])
        out = np.hypot(dx, dy)
        inside = (Xq >= nX.min()) & (Xq <= nX.max()) & (Yq >= nY.min()) & (Yq <= nY.max())
        depth = np.minimum.reduce([Xq - nX.min(), nX.max() - Xq, Yq - nY.min(), nY.max() - Yq])
        return np.where(inside, -np.abs(depth), out)


def hull_area(nX, nY):
    from scipy.spatial import ConvexHull
    try:
        return float(ConvexHull(np.c_[nX, nY], qhull_options="QJ").volume)  # 2D: volume=area
    except Exception:
        return float((nX.max() - nX.min()) * (nY.max() - nY.min()) + 1.0)


def max_angular_gap(th):
    """方位角(rad)群の最大ギャップ(度)。一方向偏在ほど大。"""
    if len(th) < 2:
        return 360.0
    s = np.sort(th % (2 * np.pi))
    gaps = np.diff(s)
    wrap = (s[0] + 2 * np.pi) - s[-1]
    return float(np.degrees(max(gaps.max(), wrap)))


def gr_tw_match_known(df, kn, twfile):
    """既知ゾーンで 割当typewell GR(TVT軸)を 既知TVT で補間し 水平GR と照合(leak-free)。"""
    try:
        tw = pd.read_csv(twfile).dropna(subset=["TVT", "GR"]).sort_values("TVT")
        if len(tw) < 5:
            return np.nan, np.nan, 0.0
        tvt_k = df.TVT_input.values[kn]            # 既知ゾーンの TVT(=既知)
        gr_k = df.GR.values[kn]
        m = np.isfinite(tvt_k) & np.isfinite(gr_k)
        if m.sum() < 10:
            return np.nan, np.nan, float(m.mean())
        gr_pred = np.interp(tvt_k[m], tw.TVT.values, tw.GR.values)
        rr = rmse(gr_k[m], gr_pred)
        cc = float(np.corrcoef(gr_k[m], gr_pred)[0, 1]) if np.std(gr_pred) > 1e-6 else np.nan
        return rr, cc, float(m.mean())
    except Exception:
        return np.nan, np.nan, 0.0


def predict_well_rich(df, ref, cloud, vgm, w, k, twfile):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze, MD = df.X.values, df.Y.values, df.Z.values, df.MD.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd)[:k]; nbw_names = oth.index.values[order]
    nbw = set(nbw_names.tolist())
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None
    nb_mx, nb_my, nb_d = oth.loc[nbw_names, "mx"].values, oth.loc[nbw_names, "my"].values, dd[order]

    preds, knerr = [], []
    for cc in FORMS:
        fv = cloud[cc][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[cc]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    damp = float(np.clip(1 - (knerr.min() - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    final = wgt * pcap + (1 - wgt) * anchor

    true_e = TVT[ev]; raw_e = rawuk[ev]; fin_e = final[ev]
    md_e = MD[ev] - MD[aidx]; Xe_e, Ye_e, Ze_e = Xe[ev], Ye[ev], Ze[ev]
    h = signed_hull_dist(nX, nY, Xe_e, Ye_e)
    drift_pred = raw_e - anchor; err_fin = fin_e - true_e

    # --- leak-free 幾何 ---
    th = np.arctan2(nb_my - ty, nb_mx - tx)
    C, Sn = np.cos(th).mean(), np.sin(th).mean()
    nbR = float(np.hypot(C, Sn)); mu_nb = np.arctan2(Sn, C)
    far = int(np.argmax(md_e)); ev_th = np.arctan2(Ye_e[far] - ay, Xe_e[far] - ax)
    align = float(np.cos(ev_th - mu_nb))
    nb_area = hull_area(nX, nY); nb_spread = float(np.std(nb_d))
    eval_reach = float(np.hypot(Xe_e - ax, Ye_e - ay).max())
    reach_ratio = eval_reach / (np.sqrt(nb_area) + 1.0)

    def slope(x, y):
        if len(x) < 2 or np.std(x) < 1e-6:
            return 0.0
        return float(np.polyfit(x, y, 1)[0])
    dip_pred = slope(md_e, drift_pred)

    # --- oracle: 誤差タイプ分解(符号付 err_fin) ---
    bias = float(err_fin.mean())
    a1 = np.polyfit(md_e, err_fin, 1) if (len(md_e) > 2 and np.std(md_e) > 1e-6) else [0.0, bias]
    trend = float(a1[0]); fitline = np.polyval(a1, md_e)
    scatter = float(np.std(err_fin - fitline))
    mse = float(np.mean(err_fin ** 2))
    var_md = float(np.var(md_e))
    drift_var = (trend ** 2) * var_md
    lin_r2 = 1 - np.var(err_fin - fitline) / (np.var(err_fin) + 1e-12)

    gr_rmse, gr_corr, gr_cov = gr_tw_match_known(df, kn, twfile)

    return {
        "wid": w,
        # ---- leak-free ----
        "knerr_min": float(knerr.min()), "knerr_wmean": float((knerr * wts).sum()),
        "knerr_spread": float(knerr.max() - knerr.min()), "knerr_nforms": int(len(knerr)),
        "frac_extrap": float(np.mean(h > 0)), "mean_h": float(h.mean()),
        "max_h": float(h.max()), "p90_h": float(np.quantile(h, 0.9)),
        "h_start": float(h[int(np.argmin(md_e))]), "h_end": float(h[far]),
        "md_cross0": float(md_e[np.where(h > 0)[0][0]]) if np.any(h > 0) else -1.0,
        "dip_pred": dip_pred, "max_absdrift_pred": float(np.abs(drift_pred).max()),
        "mean_drift_pred": float(drift_pred.mean()),
        "nbR": nbR, "align": align, "nbdist_mean": float(nb_d.mean()),
        "nb_maxgap_deg": max_angular_gap(th), "nb_area_log": float(np.log10(nb_area + 1)),
        "nb_spread": nb_spread, "reach_ratio": reach_ratio,
        "n_eval": int(ev.sum()), "md_len": float(md_e.max() - md_e.min()),
        "well_len": float(MD.max() - MD.min()), "n_known": int(kn.sum()),
        "md_known_len": float(MD[kn].max() - MD[kn].min()),
        "anchor_tvt": anchor, "z_range_eval": float(Ze_e.max() - Ze_e.min()),
        "gr_tw_rmse_known": gr_rmse, "gr_tw_corr_known": gr_corr, "gr_tw_cov": gr_cov,
        # ---- oracle ----
        "rmse_raw": rmse(raw_e, true_e), "rmse_fin": rmse(fin_e, true_e),
        "rmse_flat": rmse(np.full(ev.sum(), anchor), true_e),
        "err_bias": bias, "err_trend": trend, "err_scatter": scatter, "err_lin_r2": float(lin_r2),
        "level_frac": float(bias ** 2 / (mse + 1e-12)),
        "drift_frac": float(drift_var / (mse + 1e-12)),
        "scatter_frac": float(scatter ** 2 / (mse + 1e-12)),
    }


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    twfile = str(INPUT / "train" / f"{w}__typewell.csv")
    return predict_well_rich(df, _G["ref"], _G["cloud"], _G["vgm"], w, K, twfile)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    well["tw_group"] = well.index.map(tg)
    well["group_size"] = well["tw_group"].map(well["tw_group"].value_counts())
    well.to_pickle(HERE / "exp105_well.pkl"); well.to_csv(HERE / "exp105_well.csv")

    n = well["n_eval"].values
    def pooled(col): return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))
    print(f"[compute] wells={len(well)}")
    print(f"[compute] flat pooled  = {pooled('rmse_flat'):.4f}  (期待 15.9099)")
    print(f"[compute] final pooled = {pooled('rmse_fin'):.4f}  (期待 ~10.641)")
    print(f"[compute] gr_tw_rmse_known: median={well.gr_tw_rmse_known.median():.2f} "
          f"NaN={well.gr_tw_rmse_known.isna().sum()}")
    print(f"[compute] err-type frac means: level={well.level_frac.mean():.3f} "
          f"drift={well.drift_frac.mean():.3f} scatter={well.scatter_frac.mean():.3f}")
    print("[done] exp105_well.{pkl,csv}")


if __name__ == "__main__":
    main()
