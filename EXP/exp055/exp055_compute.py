"""
exp055 — 外挿度合いの「ベクトル和」定式化 と RMSE との関係(基盤計算)

依頼:
  exp029(offset-UK K=4)で「外挿だと地層推定が不安定」という分析があったが、
  (1) 外挿度合いの定式化はなされているか? → **おそらくベクトル和になるはず**(ユーザー直感)
  (2) 外挿度合いと RMSE の関係を解析せよ。実装は exp055。

現状(exp055 で確認 / 詳細は README):
  exp029 は外挿度合いを **スカラの符号付き凸包距離 h**(h<0=内挿の深さ, h>0=外挿距離ft)
  として定式化済み。ユーザーの言う「ベクトル和」は v3_mechanism.py の `onesided_R`
  (各近傍方向の単位ベクトル平均長=合成ベクトル長 R)として*部分的に*存在するが、
  far外挿の代表28井のメカニズム説明にのみ使われ、**全773井で RMSE と体系関連づけされてない**。

本スクリプトが計算する「ベクトル和」外挿度(leak-free, K=4=本番設定, 全773井, per-eval-point):
  各 eval 点 q から K=4 近傍の支持点 {p_i} への **単位変位ベクトル u_i=(p_i-q)/|p_i-q|** を取り、
    R = |Σ_i u_i| / N  ∈ [0,1]   (合成ベクトル長 / 点数 = 平均合成長, 円統計の resultant length)
  幾何的意味:
    R≈0  → 支持点が q を四方から囲む(=内挿。引きが打ち消し合う)
    R≈1  → 支持点が全て q の片側にある(=外挿。引きが同方向に足し合わさる)
  2系統で算出:
    R_cloud … 近傍点群(クリギング支持点そのもの, ≤200点)で計算 = h と同じ支持に整合
    R_well  … K=4 近傍**井の重心**4点で計算 = 「どの井が片側か」の粗いベクトル和
  比較用に併存させる既存スカラ指標:
    h    … 符号付き凸包距離(exp029 と同一. signed_hull_dist)
    gap  … 近傍方向の最大角ギャップ(deg). >180=点は支持の片側=凸包外確実(別の方向指標)

出力:
  exp055_well.{pkl,csv} — 各井: rmse(rawuk/final/flat) + 外挿指標の井内平均
    (mean_R_cloud, mean_R_well, mean_h, frac_extrap=h>0割合, mean_gap, n, anchor, tw_group)
  exp055_point.npz — per-eval-point (h, R_cloud, R_well, gap, ae_raw, ae_fin, ae_flat, true, wid)
    → R↔RMSE 曲線 / 2D(h×R) / 井内demean 解析用。

R も h も eval 真値を一切使わない = leak-free(支持点座標と eval 点座標のみ)。
実行: EXP/exp008/.venv/bin/python EXP/exp055/exp055_compute.py --procs 9
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp029"))
import exp029_compute as C            # predict_k, signed_hull_dist, neighbors, E
E = C.E
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
K = 4                                  # 本番 offset-UK と同一(exp029_offset_uk_k4)


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def resultant_R(pX, pY, qx, qy, chunk=4000):
    """各クエリ点 q から支持点 {p} への単位ベクトルの合成長(ベクトル和の大きさ/点数) R∈[0,1]。
    R=|mean_i (p_i-q)/|p_i-q||。M(クエリ)が大きい時はチャンク分割でメモリを抑える。"""
    qx = np.asarray(qx, float); qy = np.asarray(qy, float)
    pX = np.asarray(pX, float); pY = np.asarray(pY, float)
    M = len(qx); out = np.empty(M, float)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        dx = pX[None, :] - qx[s:e, None]          # (m, P)
        dy = pY[None, :] - qy[s:e, None]
        d = np.hypot(dx, dy)
        d = np.where(d < 1e-9, 1e-9, d)
        sx = (dx / d).mean(axis=1)
        sy = (dy / d).mean(axis=1)
        out[s:e] = np.hypot(sx, sy)
    return out


def neighbor_well_centroids(df, w, ref, k=K):
    """K 近傍井の重心(mx,my)を返す(predict_k の井選択と同一規則)。"""
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = oth.index.values[np.argsort(dd)[:k]]
    return ref.loc[nbw, "mx"].values.astype(float), ref.loc[nbw, "my"].values.astype(float)


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    r = C.predict_k(df, ref, cloud, vgm, w, K)
    if r is None:
        return None
    ev = r["ev"]
    Xe = r["Xe"][ev]; Ye = r["Ye"][ev]; true = r["true"][ev]
    nX, nY = r["nX"], r["nY"]

    # --- 外挿度: スカラ(凸包距離) vs ベクトル和(合成長) ---
    h = C.signed_hull_dist(nX, nY, Xe, Ye)                 # 符号付き凸包距離(既存スカラ)
    R_cloud = resultant_R(nX, nY, Xe, Ye)                  # 点群ベクトル和(主)
    wx, wy = neighbor_well_centroids(df, w, ref, K)
    R_well = resultant_R(wx, wy, Xe, Ye)                   # 井重心ベクトル和(粗)
    gap = _angular_gap(nX, nY, Xe, Ye)                     # 最大角ギャップ(別の方向指標)

    ae_raw = np.abs(r["rawuk"][ev] - true)
    ae_fin = np.abs(r["final"][ev] - true)
    ae_flat = np.abs(r["anchor"] - true)

    rec = {
        "wid": w, "n": int(ev.sum()), "anchor": r["anchor"],
        "rawuk": rmse(r["rawuk"][ev], true), "final": rmse(r["final"][ev], true),
        "flat": rmse(r["anchor"], true),
        "mean_R_cloud": float(R_cloud.mean()), "mean_R_well": float(R_well.mean()),
        "mean_h": float(h.mean()), "max_h": float(h.max()),
        "frac_extrap": float(np.mean(h > 0)), "mean_gap": float(gap.mean()),
    }
    pts = {
        "h": h.astype(np.float32), "R_cloud": R_cloud.astype(np.float32),
        "R_well": R_well.astype(np.float32), "gap": gap.astype(np.float32),
        "ae_raw": ae_raw.astype(np.float32), "ae_fin": ae_fin.astype(np.float32),
        "ae_flat": ae_flat.astype(np.float32), "true": true.astype(np.float32),
    }
    return rec, pts, w


def _angular_gap(nX, nY, qx, qy, chunk=4000):
    """各クエリ点から見た近傍方向の最大角ギャップ(deg)。>180=点は支持の片側(凸包外確実)。"""
    qx = np.asarray(qx, float); qy = np.asarray(qy, float)
    M = len(qx); out = np.empty(M, float)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        dx = nX[None, :] - qx[s:e, None]; dy = nY[None, :] - qy[s:e, None]
        ang = np.sort(np.arctan2(dy, dx), axis=1)
        gaps = np.diff(ang, axis=1)
        wrap = (ang[:, 0] + 2 * np.pi) - ang[:, -1]
        allg = np.concatenate([gaps, wrap[:, None]], axis=1)
        out[s:e] = np.degrees(allg.max(axis=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    print(f"[compute] build reference from {len(files)} wells (K={K}, UK) ...")
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)

    if a.procs and a.procs > 1:
        from multiprocessing import Pool
        with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        res = [r for r in (_work(f) for f in files) if r]

    well = pd.DataFrame([r[0] for r in res]).set_index("wid")
    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    well["tw_group"] = well.index.map(tg)
    well.to_pickle(HERE / "exp055_well.pkl"); well.to_csv(HERE / "exp055_well.csv")

    point = {}
    for key in ("h", "R_cloud", "R_well", "gap", "ae_raw", "ae_fin", "ae_flat", "true"):
        point[key] = np.concatenate([r[1][key] for r in res])
    point["wid"] = np.concatenate([np.array([r[2]] * len(r[1]["h"])) for r in res])
    np.savez_compressed(HERE / "exp055_point.npz", **point)

    n = well["n"].values
    flat_pool = np.sqrt(np.sum(well["flat"].values ** 2 * n) / n.sum())
    raw_pool = np.sqrt(np.sum(well["rawuk"].values ** 2 * n) / n.sum())
    fin_pool = np.sqrt(np.sum(well["final"].values ** 2 * n) / n.sum())
    print(f"[compute] wells={len(well)}  eval_points={len(point['h'])}")
    print(f"[compute] flat pooled = {flat_pool:.4f} (期待15.9099 = 集計健全性)")
    print(f"[compute] rawuk pooled = {raw_pool:.4f}   final pooled = {fin_pool:.4f} (期待 final≈10.641)")
    print(f"[compute] mean_R_cloud: median={well.mean_R_cloud.median():.3f}  "
          f"mean_R_well median={well.mean_R_well.median():.3f}  "
          f"frac_extrap median={well.frac_extrap.median():.3f}")
    print("[done] exp055_well.{pkl,csv}, exp055_point.npz")


if __name__ == "__main__":
    main()
