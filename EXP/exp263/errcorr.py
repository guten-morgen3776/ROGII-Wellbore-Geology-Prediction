#!/usr/bin/env python3
"""exp263: WARP-lite の既存アーム(full249 / WARP / HMM …)との誤差相関を測る。

判断軸 = ρ_level(per-well level 誤差の Pearson)。blend 価値は standalone RMSE でなく
脱相関で決まる(memory: blend-gains-come-from-decorrelation-not-arm-polish)。
exp242 の canonical ローダ(行順=exp178/arms178.npz, drift 空間 = pred_abs - last_tvt)を再利用。

exp263 は base=persistence(last_tvt)なので drift 予測 = pred_abs - last_tvt = weight*correction。
target drift = true - last_tvt。→ frame['tvt_true']-frame['base'] == canonical target で整列検証。
"""
import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
sys.path.insert(0, str(HERE))

from correlate import load_arms, rmse  # exp242 canonical loader
import warp_lite_core as wl
from run_cv import build_one, TRAIN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for _fp in [
    "/Users/aokitenju/.pyenv/versions/3.12.8/lib/python3.12/site-packages/"
    "japanize_matplotlib/fonts/ipaexg.ttf",
] + glob.glob(str(Path.home() / ".pyenv/versions/*/lib/*/site-packages/"
                   "japanize_matplotlib/fonts/ipaexg.ttf")):
    if Path(_fp).exists():
        fm.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_fp).get_name()
        break

FOCUS = ["full249", "warp", "hmm"]          # ユーザ指定
CONTEXT = ["cb", "cnn", "pf", "geoM2", "cseg"]  # 参考


def build_warp_lite_drift():
    """canonical 行順に整列した WARP-lite drift 予測(cap12/sg15)を返す。"""
    files = sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv")))
    parts = Parallel(n_jobs=8)(delayed(build_one)(f) for f in files)
    frame = pd.concat([p for p in parts if isinstance(p, pd.DataFrame)], ignore_index=True)
    frame.index = np.arange(len(frame))

    z = np.load(HERE / "oof_773.npz", allow_pickle=True)
    oof_rate = z["oof_rate"].astype(np.float64)
    # oof_773.npz は frame 生成と同一 build ゆえ同順。base/truth で厳密照合。
    assert np.allclose(z["base"].astype(np.float64), frame["base"].to_numpy(float), atol=1e-2)
    assert np.allclose(z["truth"].astype(np.float64), frame["tvt_true"].to_numpy(float), atol=1e-2)

    corr12 = wl.bounded_correction(frame, oof_rate, smoothing_window=15, cap=12.0)
    return frame, oof_rate, corr12


def main():
    well, target, arms = load_arms()
    frame, oof_rate, corr12 = build_warp_lite_drift()

    # ---- 整列検証: exp263 frame 行順 == canonical(well 一致 & drift==target) ----
    fr_well = frame["well"].to_numpy().astype(str)
    fr_drift_target = (frame["tvt_true"].to_numpy(float) - frame["base"].to_numpy(float))
    assert np.array_equal(fr_well, well), "well 順が canonical と不一致"
    max_dt = float(np.max(np.abs(fr_drift_target - target)))
    print(f"整列検証: well 完全一致 / max|drift-target| = {max_dt:.4f}ft (0 なら完全整列)")

    # ---- exp263 arm を drift 空間で追加(base=persistence ゆえ drift = w*corr) ----
    arms["warp_lite"] = 1.00 * corr12      # standalone (cap12/w1.0) = 主対象
    arms["warp_lite_dep"] = 0.25 * corr12  # deploy throttle (w0.25) 参考

    names = list(arms.keys())
    print(f"\nN={len(target):,} wells={len(np.unique(well))}")
    print("\n=== standalone pooled RMSE (drift 空間) ===")
    for k in ["warp_lite", "warp_lite_dep"] + FOCUS + CONTEXT + ["pers"]:
        print(f"  {k:14s} {rmse(arms[k], target):7.4f}")

    # ---- 誤差ベクトル ----
    err = {k: arms[k] - target for k in names}
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl_err = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}

    def pear(a, b, d):
        return float(np.corrcoef(d[a], d[b])[0, 1])

    def spear(a, b, d):
        return float(spearmanr(d[a], d[b]).statistic)

    targets = FOCUS + CONTEXT
    print("\n=== WARP-lite(standalone w1.0) vs 既存アーム 誤差相関 ===")
    print(f"{'arm':10s} {'ρ_point':>9s} {'ρ_LEVEL':>9s} {'ρ_lvl(spear)':>13s} "
          f"{'blend gain':>11s} {'w_wl':>6s}")
    rows = []
    for k in targets:
        rp = pear("warp_lite", k, err)
        rl = pear("warp_lite", k, lvl_err)
        rls = spear("warp_lite", k, lvl_err)
        # 2-arm convex blend gain (drift 空間 pooled RMSE)
        ws = np.linspace(0, 1, 101)
        rs = [rmse(w * arms["warp_lite"] + (1 - w) * arms[k], target) for w in ws]
        j = int(np.argmin(rs))
        best = rs[j]
        single = min(rmse(arms["warp_lite"], target), rmse(arms[k], target))
        gain = best - single
        rows.append(dict(arm=k, rho_point=round(rp, 3), rho_level=round(rl, 3),
                         rho_level_spearman=round(rls, 3), blend_rmse=round(best, 4),
                         best_single=round(single, 4), blend_gain=round(gain, 4),
                         w_warp_lite=round(ws[j], 2)))
        print(f"{k:10s} {rp:9.3f} {rl:9.3f} {rls:13.3f} {gain:11.4f} {ws[j]:6.2f}")

    # deploy throttle 版も level 相関だけ参考表示
    print("\n(参考) WARP-lite(deploy w0.25) の ρ_LEVEL:")
    for k in FOCUS:
        print(f"  vs {k:8s} {pear('warp_lite_dep', k, lvl_err):.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(HERE / "errcorr.csv", index=False)
    print("\nsaved errcorr.csv")

    # ---- 図: ρ_level バー + level 誤差散布(vs 最も相関する warp) ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    order = sorted(targets, key=lambda k: pear("warp_lite", k, lvl_err))
    rls_vals = [pear("warp_lite", k, lvl_err) for k in order]
    colors = ["#c0392b" if k in FOCUS else "#95a5a6" for k in order]
    b = ax[0].barh(order, rls_vals, color=colors)
    for rect, v in zip(b, rls_vals):
        ax[0].text(v + 0.01, rect.get_y() + rect.get_height() / 2, f"{v:.2f}",
                   va="center", fontsize=9)
    ax[0].axvline(0.47, ls="--", color="k", alpha=0.6, label="exp259 目安 ρ_level<=0.47")
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("per-well LEVEL 誤差 Pearson (低いほど脱相関=blend価値)")
    ax[0].set_title("WARP-lite(standalone) vs 既存アーム  ρ_level\n赤=ユーザ指定(full249/WARP/HMM)")
    ax[0].legend(loc="lower right")
    ax[0].grid(alpha=0.3, axis="x")

    # 最も相関が高い focus アームとの level 誤差散布
    kmax = max(FOCUS, key=lambda k: pear("warp_lite", k, lvl_err))
    ax[1].scatter(lvl_err[kmax], lvl_err["warp_lite"], s=5, alpha=0.3, color="#2980b9")
    lim = max(np.abs(lvl_err[kmax]).max(), np.abs(lvl_err["warp_lite"]).max())
    ax[1].plot([-lim, lim], [-lim, lim], "r--", lw=1)
    ax[1].set_xlabel(f"{kmax} per-well level 誤差 [ft]")
    ax[1].set_ylabel("WARP-lite per-well level 誤差 [ft]")
    ax[1].set_title(f"井別 level 誤差: WARP-lite vs {kmax}\n"
                    f"Pearson r={pear('warp_lite', kmax, lvl_err):.3f}")
    ax[1].grid(alpha=0.3)

    fig.suptitle("exp263  WARP-lite 誤差相関 (canonical 773井, drift 空間)", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "exp263_errcorr.png", dpi=130)
    print("saved exp263_errcorr.png")


if __name__ == "__main__":
    main()
