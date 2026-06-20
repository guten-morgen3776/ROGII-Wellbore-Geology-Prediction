"""
exp097 A2 — 発散は「アルゴリズムの粒子枯渇/stochastic」か「尤度の本質的多峰」か。
発散井+対照で 粒子数N / seed数 を増やして誤差が下がるか測る。
  base   : N=300,  seeds=32 (現行)
  hiN    : N=2000, seeds=32 (粒子↑ → 枯渇なら改善)
  hiS    : N=300,  seeds=128 (seed↑ → stochastic mode選択なら改善)
  bothHi : N=2000, seeds=128 (div>0.5の最悪井のみ)
改善すればアルゴリズム余地(多峰だがサンプリングで対処可)、改善しなければ本質的(GR非一意=測定の限界)。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/particle_seed_sweep.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp097"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa
from pf_variants import ensemble  # noqa


def work(args):
    wid, div = args
    hw, tw = pf.load_well(wid, "train")
    r = {}
    r["base"] = ensemble(hw, tw, 300, 32)["ens_rmse"]
    r["hiN"] = ensemble(hw, tw, 2000, 32)["ens_rmse"]
    r["hiS"] = ensemble(hw, tw, 300, 128)["ens_rmse"]
    if div > 0.5:
        r["bothHi"] = ensemble(hw, tw, 2000, 128)["ens_rmse"]
    else:
        r["bothHi"] = np.nan
    return dict(wid=wid, frac_seed_div=div, **r)


def main():
    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv")
    div = m[m.frac_seed_div > 0].copy()                 # 発散井 全部(112)
    ctrl = m[m.frac_seed_div == 0].sample(60, random_state=0)  # 対照60
    sample = pd.concat([div, ctrl])
    args = list(zip(sample.wid, sample.frac_seed_div))
    print(f"sweep on {len(args)} wells (div={len(div)}, ctrl={len(ctrl)}) ...")
    with Pool(8) as pool:
        rows = pool.map(work, args)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "EXP/exp097/particle_seed_sweep.csv", index=False)

    def pooled(sub, col):
        # 近似pooled: 各井RMSEのRMS(井サイズ無視の簡易, n_eval重みは別途可)
        return float(np.sqrt(np.mean(sub[col] ** 2)))
    dvg = df[df.frac_seed_div > 0]; dvg5 = df[df.frac_seed_div > 0.5]; ct = df[df.frac_seed_div == 0]
    print("\n=== 井集合ごと RMSE の RMS(簡易pooled) ===")
    print(f"{'set':10s} {'N':>4s} {'base':>8s} {'hiN':>8s} {'hiS':>8s} {'bothHi':>8s}")
    for name, sub in [("div>0", dvg), ("div>0.5", dvg5), ("ctrl", ct)]:
        b = pooled(sub, "base"); hn = pooled(sub, "hiN"); hs = pooled(sub, "hiS")
        bh = pooled(sub.dropna(subset=["bothHi"]), "bothHi") if sub["bothHi"].notna().any() else float("nan")
        print(f"{name:10s} {len(sub):>4d} {b:>8.2f} {hn:>8.2f} {hs:>8.2f} {bh:>8.2f}")
    print("\n=== 発散井での改善率(base比) ===")
    print(f"  hiN(粒子2000): {100*(1-pooled(dvg,'hiN')/pooled(dvg,'base')):+.1f}%")
    print(f"  hiS(seed128) : {100*(1-pooled(dvg,'hiS')/pooled(dvg,'base')):+.1f}%")
    if dvg5["bothHi"].notna().any():
        print(f"  bothHi(2000,128) on div>0.5: base={pooled(dvg5,'base'):.2f} -> {pooled(dvg5.dropna(subset=['bothHi']),'bothHi'):.2f}")
    print("\nsaved particle_seed_sweep.csv")


if __name__ == "__main__":
    main()
