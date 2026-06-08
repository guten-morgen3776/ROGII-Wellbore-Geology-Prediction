"""
V3 深掘り2: 「被覆改善」と「精度改善」を切り分ける。
1. far点を K増で実際に被覆できる点(h<0化)/できない頑固点(h>0持続)に分け、各群の rawUK/final 誤差を追う。
2. 被覆が達成された点に限れば誤差は下がるのか? それとも被覆≠精度なのか。
3. rawUK overshoot(|rawuk-anchor| が drift cap を超える / 巨大)が K でどう動くか。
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
HFAR = 1000.0


def main():
    files = sorted((INPUT / "train").glob("*__horizontal_well.csv"))
    fmap = {f.name.split("__")[0]: f for f in files}
    ref, cloud, clouds = E.build_reference([str(f) for f in files])
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    well = pd.read_pickle(HERE / "exp029_well.pkl")
    cand = well[(well.max_h3 > HFAR) & (well.n > 1500)].sort_values("max_h3", ascending=False)
    wids = list(cand.index[:28])

    # 全far点(K=3 mask)について、各Kの h と誤差を per-point で蓄積し、最後に層別
    H = {k: [] for k in KS}; AR = {k: [] for k in KS}; AF = {k: [] for k in KS}
    RW = {k: [] for k in KS}  # rawuk値そのもの
    AN = []  # anchor (broadcast per point at K=3)
    TR = []  # true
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
        far_m = h3 > HFAR
        if far_m.sum() < 30:
            continue
        AN.append(np.full(far_m.sum(), r3["anchor"], float))
        TR.append(r3["true"][ev][far_m])
        for k in KS:
            rk = C.predict_k(df, ref, cloud, vgm, w, k)
            if rk is None:
                for d in (H, AR, AF, RW):
                    d[k].append(np.full(far_m.sum(), np.nan))
                continue
            hk = C.signed_hull_dist(rk["nX"], rk["nY"], Xe, Ye)
            H[k].append(hk[far_m])
            AR[k].append(np.abs(rk["rawuk"][ev][far_m] - rk["true"][ev][far_m]))
            AF[k].append(np.abs(rk["final"][ev][far_m] - rk["true"][ev][far_m]))
            RW[k].append(rk["rawuk"][ev][far_m])
    for k in KS:
        H[k] = np.concatenate(H[k]); AR[k] = np.concatenate(AR[k])
        AF[k] = np.concatenate(AF[k]); RW[k] = np.concatenate(RW[k])
    AN = np.concatenate(AN); TR = np.concatenate(TR)
    N = len(AN)
    print(f"[V3.2] far eval points (K=3 h>1000) pooled = {N}\n")

    # --- (1) K=20で被覆できた点 vs 頑固点 で誤差を比較 ---
    covered = H[20] < 0   # K=20で凸包内に入った=被覆達成
    stub = H[20] > HFAR   # K=20でもまだ far
    print("=== far点を『K20で被覆達成(h<0)』vs『K20でも頑固far(h>1000)』に分けて誤差追跡 ===")
    print(f"  被覆達成 {covered.sum()} ({covered.mean()*100:.0f}%)  頑固far {stub.sum()} ({stub.mean()*100:.0f}%)")
    for tag, m in (("covered(K20でh<0)", covered), ("stubborn(K20でh>1000)", stub)):
        print(f"\n  -- {tag}  n={m.sum()} --")
        print(f"     {'K':>3} {'med_h':>9} {'MAE_raw':>8} {'MAE_fin':>8}")
        for k in KS:
            print(f"     {k:>3} {np.median(H[k][m]):>9.0f} {AR[k][m].mean():>8.2f} {AF[k][m].mean():>8.2f}")

    # --- (2) 被覆と精度の相関: K=3→K=20 の h減少量 vs 誤差減少量 (per-point) ---
    dh = H[3] - H[20]          # h が下がった量(被覆改善)
    draw = AR[3] - AR[20]      # rawUK 誤差が下がった量
    fin_ok = np.isfinite(dh) & np.isfinite(draw)
    print("\n=== 被覆改善(Δh)と rawUK精度改善(Δae) の per-point 相関 ===")
    print(f"  corr(Δh_K3->K20, Δae_raw_K3->K20) = {np.corrcoef(dh[fin_ok], draw[fin_ok])[0,1]:.3f}")
    print(f"  (正なら『被覆が増えるほど精度改善』=被覆が効く / 0近傍なら被覆≠精度)")

    # --- (3) rawUK overshoot: |rawuk-anchor| の分布が K でどう動くか ---
    print("\n=== rawUK の anchor からの逸脱 |rawuk-anchor| (overshoot指標) ===")
    print(f"  {'K':>3} {'med|raw-anc|':>13} {'p90':>9} {'p99':>9} {'MAE_raw':>9}")
    for k in KS:
        d = np.abs(RW[k] - AN)
        print(f"  {k:>3} {np.median(d):>13.1f} {np.quantile(d,0.9):>9.1f} "
              f"{np.quantile(d,0.99):>9.1f} {AR[k].mean():>9.2f}")
    print(f"\n  far点で flat(anchor)誤差 = {np.abs(AN-TR).mean():.2f}  "
          f"(rawUK K=4近辺と比較し面が anchor を上回るか)")


if __name__ == "__main__":
    main()
