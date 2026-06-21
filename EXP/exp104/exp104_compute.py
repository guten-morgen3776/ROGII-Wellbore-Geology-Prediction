"""
exp104 — offset-UK(K=4 本番)の失敗機序の精密切り分け 用データ生成

exp029 を継承して深掘りする。依頼:
  「内挿なら精度がいいのか / 外挿でも精度がいい時もあるのか / 精度が悪くなる時はどこからずれ始めるのか」

exp029_point.npz は K=3/5 の per-point h と |誤差| しか持たない。本 exp は **本番 K=4** で、
3問に答えるための新規 per-point / per-well 診断量を生成する:

per-eval-point(exp104_point.npz, 全 eval 点を concat):
  wid          : 坑井ID
  md_from_ps   : アンカー(PS)からの along-MD 距離(ft) ★「どこからずれ始めるか」軸。eval は PS 直後から連続
  frac_along   : eval zone 内の相対位置 0..1
  h            : 近傍点群凸包までの符号付き距離(h<0 内挿 / h>0 外挿, leak-free)
  eucl         : アンカーからのユークリッド距離(ft, damp/blend に効く)
  z            : Z(ft)
  err_raw      : 符号付き誤差 rawuk - true(+ = 予測が深すぎ)
  err_fin      : 符号付き誤差 final - true(本番予測)
  err_flat     : 符号付き誤差 anchor - true(persistence)
  drift_raw    : rawuk - anchor(UK が予測した構造変化)
  drift_fin    : final - anchor(damp 後の実効構造変化)
  drift_true   : true - anchor(真の構造変化)

per-well(exp104_well.{pkl,csv}):
  n, md_len, anchor, tw_group
  rmse_raw/rmse_fin/rmse_flat
  frac_extrap, mean_h, max_h, p90_h, h_start, h_end, md_cross0(h が初めて>0 になる md_from_ps; -1=無)
  knerr_min, knerr_wmean
  dip_pred(drift_raw を md_from_ps で回帰した傾き ft/ft), dip_true(同 真値)
  nbR(近傍 K 井 重心方位の resultant 長; 1=一方向偏在), align(eval 進行方位 と 近傍重心方位 の cos; +1=近傍へ向かう)
  nbdist_mean(近傍 K 井 重心までの距離 mean)
  err_fin_first100 / err_fin_last100(|err_fin| の先頭/末尾100ft 平均)

すべて eval 真値不使用(K=4 固定・凸包・近傍幾何・variogram は train のみ)= leak-free。
実行: EXP/exp008/.venv/bin/python EXP/exp104/exp104_compute.py --procs 9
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
K = 4   # ★本番(exp029 で確定)


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def signed_hull_dist(nX, nY, Xq, Yq):
    """クエリ点の近傍点群凸包までの符号付き距離。正=外挿, 負=内挿。縮退時 bbox フォールバック。"""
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


def neighbors(df, w, ref, cloud, k):
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd)[:k]
    nbw_names = oth.index.values[order]
    nbw = set(nbw_names.tolist())
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    # 近傍井 重心(mx,my)と距離(幾何診断用)
    nb_mx = oth.loc[nbw_names, "mx"].values
    nb_my = oth.loc[nbw_names, "my"].values
    nb_d = dd[order]
    return cloud["X"][sel], cloud["Y"][sel], sel, (tx, ty, nb_mx, nb_my, nb_d)


def predict_k(df, ref, cloud, vgm, w, k):
    kn = df.TVT_input.notna().values; ev = ~kn
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT, MD = df.TVT_input.values, df.TVT.values, df.MD.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    nX, nY, sel, geom = neighbors(df, w, ref, cloud, k)
    if len(nX) < MIN:
        return None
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
    return {"ev": ev, "rawuk": rawuk, "final": final, "true": TVT, "anchor": anchor,
            "nX": nX, "nY": nY, "Xe": Xe, "Ye": Ye, "Ze": Ze, "MD": MD, "aidx": aidx,
            "ax": ax, "ay": ay, "knerr": knerr, "wts": wts, "geom": geom}


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    r = predict_k(df, ref, cloud, vgm, w, K)
    if r is None:
        return None
    ev = r["ev"]
    true = r["true"][ev]; anchor = r["anchor"]
    rawuk = r["rawuk"][ev]; final = r["final"][ev]
    Xe, Ye = r["Xe"][ev], r["Ye"][ev]; Ze = r["Ze"][ev]; MD = r["MD"][ev]
    md_anchor = r["MD"][r["aidx"]]
    md_from_ps = (MD - md_anchor).astype(float)
    md_len = float(md_from_ps.max() - md_from_ps.min()) if len(md_from_ps) else 0.0
    frac_along = (md_from_ps - md_from_ps.min()) / max(md_len, 1e-9)
    h = signed_hull_dist(r["nX"], r["nY"], Xe, Ye)
    eucl = np.hypot(Xe - r["ax"], Ye - r["ay"])
    err_raw = rawuk - true; err_fin = final - true; err_flat = anchor - true
    drift_raw = rawuk - anchor; drift_fin = final - anchor; drift_true = true - anchor

    # per-point dump
    pt = {
        "wid": np.array([w] * len(true)),
        "md_from_ps": md_from_ps.astype(np.float32),
        "frac_along": frac_along.astype(np.float32),
        "h": h.astype(np.float32),
        "eucl": eucl.astype(np.float32),
        "z": Ze.astype(np.float32),
        "err_raw": err_raw.astype(np.float32),
        "err_fin": err_fin.astype(np.float32),
        "err_flat": err_flat.astype(np.float32),
        "drift_raw": drift_raw.astype(np.float32),
        "drift_fin": drift_fin.astype(np.float32),
        "drift_true": drift_true.astype(np.float32),
    }

    # ---- per-well 幾何/診断(leak-free) ----
    tx, ty, nb_mx, nb_my, nb_d = r["geom"]
    # 近傍井方位の resultant(一方向偏在度) と 平均方位
    th = np.arctan2(nb_my - ty, nb_mx - tx)
    C, S = np.cos(th).mean(), np.sin(th).mean()
    nbR = float(np.hypot(C, S))                       # 0=四方均等, 1=完全一方向
    mu_nb = np.arctan2(S, C)                           # 近傍重心方位
    # eval 進行方位(アンカー → eval 末端)
    far = np.argmax(md_from_ps)
    ev_th = np.arctan2(Ye[far] - r["ay"], Xe[far] - r["ax"])
    align = float(np.cos(ev_th - mu_nb))              # +1 eval は近傍方向へ, -1 近傍と逆へ(外挿の悪条件)

    # dip(構造変化率, ft/ft along MD)を回帰傾きで
    def slope(y):
        x = md_from_ps
        if len(x) < 2 or x.std() < 1e-6:
            return 0.0
        return float(np.polyfit(x, y, 1)[0])
    dip_pred = slope(drift_raw); dip_true = slope(drift_true)

    knerr = r["knerr"]; wts = r["wts"]
    pos_h = np.where(h > 0)[0]
    md_cross0 = float(md_from_ps[pos_h[0]]) if len(pos_h) else -1.0
    first = md_from_ps <= (md_from_ps.min() + 100)
    last = md_from_ps >= (md_from_ps.max() - 100)
    rec = {
        "wid": w, "n": int(len(true)), "md_len": md_len, "anchor": anchor,
        "rmse_raw": rmse(rawuk, true), "rmse_fin": rmse(final, true), "rmse_flat": rmse(anchor, true),
        "frac_extrap": float(np.mean(h > 0)), "mean_h": float(h.mean()),
        "max_h": float(h.max()), "p90_h": float(np.quantile(h, 0.9)),
        "h_start": float(h[np.argmin(md_from_ps)]), "h_end": float(h[far]), "md_cross0": md_cross0,
        "knerr_min": float(knerr.min()), "knerr_wmean": float((knerr * wts).sum()),
        "dip_pred": dip_pred, "dip_true": dip_true,
        "nbR": nbR, "align": align, "nbdist_mean": float(nb_d.mean()),
        "err_fin_first100": float(np.abs(err_fin[first]).mean()),
        "err_fin_last100": float(np.abs(err_fin[last]).mean()),
    }
    return rec, pt, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]

    recs = [r[0] for r in res]
    well = pd.DataFrame(recs).set_index("wid")
    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    well["tw_group"] = well.index.map(tg)
    well.to_pickle(HERE / "exp104_well.pkl"); well.to_csv(HERE / "exp104_well.csv")

    keys = ["md_from_ps", "frac_along", "h", "eucl", "z", "err_raw", "err_fin",
            "err_flat", "drift_raw", "drift_fin", "drift_true"]
    point = {k: np.concatenate([r[1][k] for r in res]) for k in keys}
    point["wid"] = np.concatenate([r[1]["wid"] for r in res])
    np.savez_compressed(HERE / "exp104_point.npz", **point)

    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))
    print(f"[compute] wells={len(well)}  eval_points={len(point['h'])}")
    print(f"[compute] flat pooled  = {pooled('rmse_flat'):.4f}  (期待 15.9099)")
    print(f"[compute] rawuk pooled = {pooled('rmse_raw'):.4f}")
    print(f"[compute] final pooled = {pooled('rmse_fin'):.4f}  (期待 ~10.641 @K=4)")
    print(f"[compute] frac_extrap: median={well.frac_extrap.median():.3f} "
          f"完全内挿(=0)={int((well.frac_extrap==0).sum())}")
    print("[done] exp104_well.{pkl,csv}, exp104_point.npz")


if __name__ == "__main__":
    main()
