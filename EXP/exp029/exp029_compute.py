"""
exp029 — 内挿/外挿と精度、外挿の程度→最適近傍数K の定量分析(基盤計算)

「外挿の程度」を原理的に定義: 各 eval 点の **近傍点群の凸包までの符号付き距離 h**
  h<0 = 凸包の内側(内挿、|h|=境界までの深さ)、 h>0 = 外側(外挿、h=外挿距離 ft)。

出力:
  exp029_well.{pkl,csv} — 各井 per-K(grid)の rmse(rawuk/final) + K=3基準の外挿指標
    (frac_extrap3=eval点が外挿(h>0)の割合, mean_h3/max_h3=符号付き凸包距離, bbox_out3, onesided3)
  exp029_point.npz — K=3 と K=5 の per-eval-point (h, ae_rawuk, ae_final, ae_flat, true, wid)
    → Part1: 精度 vs 外挿距離 の曲線用。

K と凸包距離は eval 真値不使用=leak-free。
実行: EXP/exp008/.venv/bin/python EXP/exp029/exp029_compute.py --procs 9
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
KGRID = [3, 4, 5, 6, 8, 10, 12, 16, 20, 30]
KPOINT = [3, 5]   # per-point ダンプする K


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def signed_hull_dist(nX, nY, Xq, Yq):
    """クエリ点(Xq,Yq)の、点群(nX,nY)凸包までの符号付き距離。正=外側(外挿)、負=内側(内挿)。
    縮退(ほぼ共線)時は bbox ベースにフォールバック。"""
    from scipy.spatial import ConvexHull
    from scipy.spatial.qhull import QhullError
    P = np.c_[nX, nY]
    try:
        hull = ConvexHull(P, qhull_options="QJ")
        A = hull.equations[:, :2]; b = hull.equations[:, 2]   # A x + b <= 0 が内側, A 単位法線
        d = (np.c_[Xq, Yq] @ A.T) + b[None, :]                 # M x facets
        return d.max(axis=1)                                    # 符号付き距離(正=外)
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
    nbw = set(oth.index.values[np.argsort(dd)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    return cloud["X"][sel], cloud["Y"][sel], sel


def predict_k(df, ref, cloud, vgm, w, k):
    """指定 k の rawuk/final eval 予測 + 近傍点群を返す(exp021 機構)。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    nX, nY, sel = neighbors(df, w, ref, cloud, k)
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
    final = (damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)) * pcap + \
            (1 - damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)) * anchor
    return {"ev": ev, "rawuk": rawuk, "final": final, "true": TVT, "anchor": anchor,
            "nX": nX, "nY": nY, "Xe": Xe, "Ye": Ye}


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    rec = {"wid": w}
    pts = {}
    # per-K rmse
    for k in KGRID:
        r = predict_k(df, ref, cloud, vgm, w, k)
        if r is None:
            return None
        ev = r["ev"]
        rec[f"rawuk_{k}"] = rmse(r["rawuk"][ev], r["true"][ev])
        rec[f"final_{k}"] = rmse(r["final"][ev], r["true"][ev])
        rec["n"] = int(ev.sum())
        rec["anchor"] = r["anchor"]
        rec["flat"] = rmse(r["anchor"], r["true"][ev])
        if k in KPOINT:
            h = signed_hull_dist(r["nX"], r["nY"], r["Xe"][ev], r["Ye"][ev])
            ae_raw = np.abs(r["rawuk"][ev] - r["true"][ev])
            ae_fin = np.abs(r["final"][ev] - r["true"][ev])
            ae_flat = np.abs(r["anchor"] - r["true"][ev])
            pts[k] = {"h": h.astype(np.float32), "ae_raw": ae_raw.astype(np.float32),
                      "ae_fin": ae_fin.astype(np.float32), "ae_flat": ae_flat.astype(np.float32),
                      "true": r["true"][ev].astype(np.float32)}
            if k == 3:
                rec["frac_extrap3"] = float(np.mean(h > 0))
                rec["mean_h3"] = float(np.mean(h)); rec["max_h3"] = float(np.max(h))
                rec["p90_h3"] = float(np.quantile(h, 0.9))
    return rec, {k: pts[k] for k in KPOINT}, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=9); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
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
    well.to_pickle(HERE / "exp029_well.pkl"); well.to_csv(HERE / "exp029_well.csv")

    point = {}
    for k in KPOINT:
        point[f"h_{k}"] = np.concatenate([r[1][k]["h"] for r in res])
        point[f"ae_raw_{k}"] = np.concatenate([r[1][k]["ae_raw"] for r in res])
        point[f"ae_fin_{k}"] = np.concatenate([r[1][k]["ae_fin"] for r in res])
        point[f"ae_flat_{k}"] = np.concatenate([r[1][k]["ae_flat"] for r in res])
    point["wid"] = np.concatenate([np.array([r[2]] * len(r[1][3]["h"])) for r in res])
    np.savez_compressed(HERE / "exp029_point.npz", **point)

    # checksum
    flat_pool = np.sqrt(np.sum(well["flat"].values ** 2 * well["n"].values) / well["n"].values.sum())
    print(f"[compute] wells={len(well)}  flat pooled={flat_pool:.4f} (期待15.9099)")
    print(f"[compute] pooled rawuk/final by K:")
    n = well["n"].values
    for k in KGRID:
        pr = np.sqrt(np.sum(well[f"rawuk_{k}"].values ** 2 * n) / n.sum())
        pf = np.sqrt(np.sum(well[f"final_{k}"].values ** 2 * n) / n.sum())
        print(f"    K={k:>2}: rawuk={pr:.3f}  final={pf:.3f}")
    print(f"[compute] frac_extrap3: median={well.frac_extrap3.median():.3f} "
          f"mean={well.frac_extrap3.mean():.3f}; 完全内挿井(frac=0)={int((well.frac_extrap3==0).sum())}")
    print("[done] exp029_well.{pkl,csv}, exp029_point.npz")


if __name__ == "__main__":
    main()
