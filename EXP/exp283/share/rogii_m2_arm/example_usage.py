#!/usr/bin/env python3
"""M2 arm の最小使用例 — honest OOF を作って既存アームとの脱相関を確かめる。

  python3 example_usage.py --comp-dir <競技データ>
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

import m2_arm


def truth(comp_dir):
    """773井の drift 正解(= PS からの TVT 変化)を、OOF と同じ行順で作る。"""
    out = []
    for f in sorted(glob.glob(os.path.join(comp_dir, "train", "*__horizontal_well.csv"))):
        df = pd.read_csv(f, usecols=["TVT", "TVT_input"])
        ti, tv = df["TVT_input"].to_numpy(), df["TVT"].to_numpy()
        s = int(np.where(np.isfinite(ti))[0].max())
        out.append(tv[s + 1:] - tv[s])
    return np.concatenate(out)


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, np.float64) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp-dir", default="input")
    ap.add_argument("--other-arm", default=None,
                    help="比較したい既存アームの OOF(.npy, drift 空間, 同じ行順)")
    a = ap.parse_args()

    # ---- 1) 773井から場と κ をフィット(約30秒) ----
    fit = m2_arm.fit(a.comp_dir)

    # ---- 2) honest OOF ----
    o = m2_arm.oof(fit)
    y = truth(a.comp_dir)
    assert len(o["drift"]) == len(y), (len(o["drift"]), len(y))
    print(f"\nM2 honest CV = {rmse(o['drift'] - y):.4f} ft   "
          f"(persistence {rmse(y):.4f})   rows={len(y)} wells={len(o['wid'])}")

    # ---- 3) 既存アームとの脱相関(★縮み成分を抜いてから測る) ----
    #   e_i = a_i·y + r_i と原点通過回帰で分解し、共通の「persistence への縮み」を除いた
    #   残差 r 同士の相関を見る。生の相関は縮みで底上げされるので比較に使わない。
    if a.other_arm:
        other = np.load(a.other_arm).astype(np.float64)
        assert len(other) == len(y), "行順/行数が合っていない"

        def deshrink(e):
            k = float(np.dot(e, y) / np.dot(y, y))
            return e - k * y, k

        r_m2, k_m2 = deshrink(o["drift"] - y)
        r_ot, _ = deshrink(other - y)
        print(f"{os.path.basename(a.other_arm)}: RMSE {rmse(other - y):.4f}")
        print(f"  生の残差相関        = {np.corrcoef(o['drift'] - y, other - y)[0, 1]:+.3f}")
        print(f"  ★縮み除去後の相関  = {np.corrcoef(r_m2, r_ot)[0, 1]:+.3f}")
        print(f"  M2 の縮み係数 a     = {k_m2:+.3f}  (drift 振幅の {100*(1+k_m2):.1f}% しか出していない)")

        # ---- 4) 2アーム凸ブレンドの上積み(重みは全データで引いた楽観側の目安) ----
        best = min(((rmse((1 - w) * other + w * o["drift"] - y), w)
                    for w in np.arange(0, 0.51, 0.01)), key=lambda t: t[0])
        print(f"  凸ブレンド最良      = {best[0]:.4f} at w_M2={best[1]:.2f} "
              f"(単体 {rmse(other - y):.4f} から {best[0] - rmse(other - y):+.4f})")

    # ---- 5) test 井の予測 ----
    tf = sorted(glob.glob(os.path.join(a.comp_dir, "test", "*__horizontal_well.csv")))
    if tf:
        print()
        for fp in tf[:3]:
            p = m2_arm.predict(fit, fp)
            wid = os.path.basename(fp).split("__")[0]
            print(f"  {wid}  n={p['n']:6d}  TVT {p['anchor']:.1f} -> {p['tvt'][-1]:.1f} "
                  f"(Δ{p['drift'][-1]:+.1f} ft)")


if __name__ == "__main__":
    main()
