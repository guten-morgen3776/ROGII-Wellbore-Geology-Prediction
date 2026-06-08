"""
exp029 V3 mechanism: なぜ近傍を増やしても外挿井が救われないのか
仮説: 帯状分布の縁では、追加近傍が populated 側にしか増えず空白側を埋めない
      → far外挿点の h(凸包距離)が K を増やしても下がらない(被覆改善しない)。

同一の far外挿点(K=3で h>HFAR)について K=3,5,8,12,20 で再計算:
  (1) h の変化 (被覆改善)。borderline(K=3で 0<h<HBORD)と比較。
  (2) 追加近傍が対象点から見て同一方位側に偏るか onesided_R(K増で下がりにくいか)。
  (3) rawUK |誤差| が K で下がるか。
代表 20-30 井で実測。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp029_compute as C   # predict_k, signed_hull_dist, neighbors, E
E = C.E
ROOT = HERE.parents[1]; INPUT = ROOT / "input"

KS = [3, 5, 8, 12, 20]
HFAR = 1000.0     # K=3 で h>HFAR を「far外挿点」
HBORD_LO, HBORD_HI = 0.0, 500.0  # K=3 で 0<h<500 を borderline


def onesided_R(nX, nY, qx, qy):
    """点qから見た各近傍方向の単位ベクトル平均長 R (resultant length)。
    1.0=全近傍が同一方位(片側偏在), 0.0=全方位均一。
    各クエリ点ごとに計算 -> 配列で返す。"""
    # qx,qy: (M,)  nX,nY: (P,)
    dx = nX[None, :] - qx[:, None]   # M x P
    dy = nY[None, :] - qy[:, None]
    ang = np.arctan2(dy, dx)
    cx = np.cos(ang).mean(axis=1); sy = np.sin(ang).mean(axis=1)
    return np.hypot(cx, sy)


def angular_gap(nX, nY, qx, qy):
    """点qから見た近傍方向の最大角ギャップ(deg)。180超=点が近傍の片側にある(凸包外確実)。"""
    dx = nX[None, :] - qx[:, None]; dy = nY[None, :] - qy[:, None]
    ang = np.sort(np.arctan2(dy, dx), axis=1)   # M x P
    gaps = np.diff(ang, axis=1)
    wrap = (ang[:, 0] + 2 * np.pi) - ang[:, -1]
    allg = np.concatenate([gaps, wrap[:, None]], axis=1)
    return np.degrees(allg.max(axis=1))


def main():
    files = sorted((INPUT / "train").glob("*__horizontal_well.csv"))
    fmap = {f.name.split("__")[0]: f for f in files}
    ref, cloud, clouds = E.build_reference([str(f) for f in files])
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)

    well = pd.read_pickle(HERE / "exp029_well.pkl")
    # 代表井: far外挿が実在する井 (max_h3>HFAR かつ eval点が十分) を上位から ~28
    cand = well[(well.max_h3 > HFAR) & (well.n > 1500)].sort_values("max_h3", ascending=False)
    wids = list(cand.index[:28])

    print(f"[V3] selected wells: {len(wids)}  (max_h3>{HFAR})")
    print("=" * 110)

    # 集計用アキュムレータ: far点 と borderline点 で別々
    agg = {"far": {k: {"h": [], "R": [], "gap": [], "aeraw": [], "aefin": []} for k in KS},
           "bord": {k: {"h": [], "R": [], "gap": [], "aeraw": [], "aefin": []} for k in KS}}
    per_well_rows = []

    for w in wids:
        df = pd.read_csv(fmap[w]).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values
        if (~kn).sum() == 0 or kn.sum() == 0:
            continue
        # K=3 で far/border マスクを「同一eval点集合」に固定
        r3 = C.predict_k(df, ref, cloud, vgm, w, 3)
        if r3 is None:
            continue
        ev = r3["ev"]
        Xe = r3["Xe"][ev]; Ye = r3["Ye"][ev]
        h3 = C.signed_hull_dist(r3["nX"], r3["nY"], Xe, Ye)
        far_m = h3 > HFAR
        bord_m = (h3 > HBORD_LO) & (h3 < HBORD_HI)
        if far_m.sum() < 30:
            continue
        row = {"wid": w, "n_far": int(far_m.sum()), "n_bord": int(bord_m.sum())}
        # 各 K について、同一 far/border 点で h,R,gap,誤差を再計算
        rec_h = {}
        for k in KS:
            rk = C.predict_k(df, ref, cloud, vgm, w, k)
            if rk is None:
                rec_h[k] = None; continue
            nX, nY = rk["nX"], rk["nY"]
            hk = C.signed_hull_dist(nX, nY, Xe, Ye)   # 同一eval点全体
            aeraw = np.abs(rk["rawuk"][ev] - rk["true"][ev])
            aefin = np.abs(rk["final"][ev] - rk["true"][ev])
            for tag, msk in (("far", far_m), ("bord", bord_m)):
                if msk.sum() == 0:
                    continue
                R = onesided_R(nX, nY, Xe[msk], Ye[msk])
                gap = angular_gap(nX, nY, Xe[msk], Ye[msk])
                agg[tag][k]["h"].append(hk[msk])
                agg[tag][k]["R"].append(R)
                agg[tag][k]["gap"].append(gap)
                agg[tag][k]["aeraw"].append(aeraw[msk])
                agg[tag][k]["aefin"].append(aefin[msk])
            rec_h[k] = float(np.median(hk[far_m])) if far_m.sum() else np.nan
            row[f"medh_far_K{k}"] = rec_h[k]
            row[f"nnb_K{k}"] = len(nX)
        per_well_rows.append(row)

    pw = pd.DataFrame(per_well_rows)
    print("\n--- per-well: far点(K=3でh>1000) の中央 h が K増でどう動くか ---")
    show = ["wid", "n_far"] + [f"medh_far_K{k}" for k in KS] + [f"nnb_K{k}" for k in KS]
    print(pw[show].to_string(index=False))

    print("\n" + "=" * 110)
    print("=== POOLED over all far/border eval points across selected wells ===")
    for tag, name in (("far", "FAR (K=3 h>1000, 空白側=外挿)"), ("bord", "BORDERLINE (K=3 0<h<500)")):
        npts = sum(len(x) for x in agg[tag][3]["h"])
        print(f"\n[{name}]  pooled eval points (K=3 mask) = {npts}")
        print(f"  {'K':>3} {'median_h':>10} {'mean_h':>10} {'p90_h':>10} "
              f"{'mean_R':>8} {'median_gap':>11} {'%gap>180':>9} {'MAE_raw':>9} {'MAE_fin':>9}")
        for k in KS:
            if not agg[tag][k]["h"]:
                continue
            h = np.concatenate(agg[tag][k]["h"]); R = np.concatenate(agg[tag][k]["R"])
            gap = np.concatenate(agg[tag][k]["gap"])
            aer = np.concatenate(agg[tag][k]["aeraw"]); aef = np.concatenate(agg[tag][k]["aefin"])
            print(f"  {k:>3} {np.median(h):>10.1f} {h.mean():>10.1f} {np.quantile(h,0.9):>10.1f} "
                  f"{R.mean():>8.3f} {np.median(gap):>11.1f} {(gap>180).mean()*100:>8.1f}% "
                  f"{aer.mean():>9.2f} {aef.mean():>9.2f}")

    # 機序サマリ: far で h の減少率 vs border、R の K応答、rawUK誤差のK応答
    def series(tag, key, agg_fn=np.mean):
        out = []
        for k in KS:
            arr = np.concatenate(agg[tag][k][key]) if agg[tag][k][key] else np.array([np.nan])
            out.append(agg_fn(arr))
        return np.array(out)
    print("\n" + "=" * 110)
    print("=== 機序サマリ ===")
    for tag in ("far", "bord"):
        hh = series(tag, "h", np.median)
        RR = series(tag, "R")
        rr = series(tag, "aeraw")
        dh = (hh[0] - hh[-1]) / hh[0] * 100 if hh[0] != 0 else np.nan
        print(f"[{tag}] median_h: K3={hh[0]:.0f} -> K20={hh[-1]:.0f}  (減少 {dh:+.1f}%)")
        print(f"      mean_R : K3={RR[0]:.3f} -> K20={RR[-1]:.3f}  (片側偏在の解消度)")
        print(f"      MAE_raw: K3={rr[0]:.2f} -> K20={rr[-1]:.2f}  (rawUK改善={rr[0]-rr[-1]:+.2f})")


if __name__ == "__main__":
    main()
