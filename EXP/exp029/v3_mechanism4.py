"""
V3 深掘り4: 全体で小Kが勝つ機序を point レベルで確定。
exp029_point.npz は K=3,5 のみ。ここでは選抜井で K=3,5,8,12,20 を計算し、
K=3 の h でビン分けし、各 h 帯で final MAE が K でどう動くかを見る。
far点は K増で(僅かに)改善するが、interior/near 点は K増で悪化 → 多数派が悪化するので全体は小K最適。
さらに『far点を救う最大利得』を per-point oracle(K別bestの選択)で上限評価。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp029_compute as C
E = C.E
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
KS = [3, 5, 8, 12, 20]


def main():
    files = sorted((INPUT / "train").glob("*__horizontal_well.csv"))
    fmap = {f.name.split("__")[0]: f for f in files}
    ref, cloud, clouds = E.build_reference([str(f) for f in files])
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    well = pd.read_pickle(HERE / "exp029_well.pkl")
    cand = well[(well.max_h3 > 1000) & (well.n > 1500)].sort_values("max_h3", ascending=False)
    wids = list(cand.index[:28])

    H3 = []; AF = {k: [] for k in KS}; AR = {k: [] for k in KS}
    for w in wids:
        df = pd.read_csv(fmap[w]).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values
        if (~kn).sum() == 0 or kn.sum() == 0:
            continue
        r3 = C.predict_k(df, ref, cloud, vgm, w, 3)
        if r3 is None:
            continue
        ev = r3["ev"]; Xe = r3["Xe"][ev]; Ye = r3["Ye"][ev]
        h3 = C.signed_hull_dist(r3["nX"], r3["nY"], Xe, Ye)
        ok = True; tmpAF = {}; tmpAR = {}
        for k in KS:
            rk = C.predict_k(df, ref, cloud, vgm, w, k)
            if rk is None:
                ok = False; break
            tmpAF[k] = np.abs(rk["final"][ev]-rk["true"][ev])
            tmpAR[k] = np.abs(rk["rawuk"][ev]-rk["true"][ev])
        if not ok:
            continue
        H3.append(h3)
        for k in KS:
            AF[k].append(tmpAF[k]); AR[k].append(tmpAR[k])
    H3 = np.concatenate(H3)
    for k in KS:
        AF[k] = np.concatenate(AF[k]); AR[k] = np.concatenate(AR[k])
    N = len(H3)
    print(f"[V3.4] selected-well eval points = {N}")

    bins = np.array([-1e9, -1000, -500, 0, 500, 1000, 2000, 1e9])
    labels = ["深内挿<-1000", "-1000:-500", "-500:0", "0:500", "500:1000", "1000:2000", "far>2000"]
    idx = np.digitize(H3, bins)-1
    print("\n=== K=3のh帯ごとに final MAE が K でどう動くか(同一点集合) ===")
    print(f"  {'h帯':14} {'点数':>8} " + " ".join(f"{'K'+str(k):>7}" for k in KS) + f"  {'最良K':>6} {'flat?':>6}")
    for b in range(len(labels)):
        m = idx == b
        if m.sum() == 0:
            continue
        vals = [AF[k][m].mean() for k in KS]
        bk = KS[int(np.argmin(vals))]
        print(f"  {labels[b]:14} {int(m.sum()):>8} " + " ".join(f"{v:>7.2f}" for v in vals)
              + f"  {bk:>6}")
    print("\n  (rawUK版)")
    print(f"  {'h帯':14} {'点数':>8} " + " ".join(f"{'K'+str(k):>7}" for k in KS) + f"  {'最良K':>6}")
    for b in range(len(labels)):
        m = idx == b
        if m.sum() == 0:
            continue
        vals = [AR[k][m].mean() for k in KS]
        bk = KS[int(np.argmin(vals))]
        print(f"  {labels[b]:14} {int(m.sum()):>8} " + " ".join(f"{v:>7.2f}" for v in vals)
              + f"  {bk:>6}")

    # interior(h<-500)とfar(h>1000)で K最適がどう違うか + 点数比
    interior = H3 < -500; far = H3 > 1000
    print(f"\n=== 多数派 vs 少数派 ===")
    print(f"  interior(h<-500): {interior.sum()} 点 ({interior.mean()*100:.0f}%)  "
          f"final K3={AF[3][interior].mean():.2f} K20={AF[20][interior].mean():.2f} "
          f"(K増で {AF[20][interior].mean()-AF[3][interior].mean():+.2f})")
    print(f"  far(h>1000):      {far.sum()} 点 ({far.mean()*100:.0f}%)  "
          f"final K3={AF[3][far].mean():.2f} K20={AF[20][far].mean():.2f} "
          f"(K増で {AF[20][far].mean()-AF[3][far].mean():+.2f})")
    # 全体 pooled RMSE per K (この選抜井集合で)
    print(f"\n=== この選抜井集合の final pooled RMSE ===")
    for k in KS:
        print(f"  K={k:>2}: {np.sqrt((AF[k]**2).mean()):.3f}")


if __name__ == "__main__":
    main()
