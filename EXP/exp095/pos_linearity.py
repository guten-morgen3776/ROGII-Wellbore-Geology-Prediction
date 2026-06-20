"""
exp095 追補2 — pos = TVT+Z を「MDの一次関数」で線形回帰したときのフィット度合い。

2通りを 773 井フル honest で測る:
  (A) in-sample(oracle): 評価ゾーンの真の pos に最小二乗直線を当てる
       → pos がそもそも直線でどれだけ表せるか(R², 残差RMSE)。
       ※ TVT=pos−Z で Z は既知ゆえ、pos~MD 直線の残差 = TVT~MD 直線の残差(exp087 linfit と一致するはず)。
  (B) 外挿: 既知ゾーン末尾K点で直線を当て、評価ゾーンへ延長 → pos予測の残差。
       「in-sample で直線なのに外挿は効かない(傾き=dipが将来で変わる)」を定量化。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp095/pos_linearity.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP" / "exp095"


def lstsq_line(x, y):
    """y = a*x + b の最小二乗。slope, intercept を返す。"""
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return sol[0], sol[1]


def main():
    files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    r2_in, resid_in, range_pos = [], [], []
    err_in_all, err_tvt_all = [], []        # in-sample pos / TVT 直線残差(同一のはず)
    err_ex30_all, err_exAll_all = [], []    # 外挿(末尾30 / 既知全)残差
    nwell = 0
    for f in files:
        df = pd.read_csv(f, usecols=["MD", "Z", "TVT", "TVT_input"])
        md = df["MD"].values.astype(float)
        z = df["Z"].values.astype(float)
        tvt = df["TVT"].values.astype(float)
        tin = df["TVT_input"].values.astype(float)
        ev = np.isnan(tin)
        kn = ~ev & ~np.isnan(tvt)
        evv = ev & ~np.isnan(tvt)
        if evv.sum() < 3 or kn.sum() < 5:
            continue
        pos = tvt + z

        # (A) in-sample 直線(評価ゾーン, oracle)
        xe, ye = md[evv], pos[evv]
        a, b = lstsq_line(xe, ye)
        fit = a * xe + b
        res = ye - fit
        ss_res = np.sum(res ** 2)
        ss_tot = np.sum((ye - ye.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else np.nan
        r2_in.append(r2)
        resid_in.append(np.sqrt(np.mean(res ** 2)))
        range_pos.append(float(ye.max() - ye.min()))
        err_in_all.append(res)
        # TVT 直線の残差(同一のはず=検算)
        at, bt = lstsq_line(xe, tvt[evv])
        err_tvt_all.append(tvt[evv] - (at * xe + bt))

        # (B) 外挿: 既知末尾K点で直線→評価ゾーンへ
        ki = np.where(kn)[0]
        for K, bucket in [(30, err_ex30_all), (len(ki), err_exAll_all)]:
            tail = ki[-K:]
            ax, bx = lstsq_line(md[tail], pos[tail])
            pred = ax * xe + bx
            bucket.append(pred - ye)
        nwell += 1

    r2_in = np.array(r2_in)
    resid_in = np.array(resid_in)
    range_pos = np.array(range_pos)

    def pooled(lst):
        return float(np.sqrt(np.mean(np.concatenate(lst) ** 2)))

    print(f"wells used = {nwell}")
    print("=== (A) in-sample 直線フィット(評価ゾーン, oracle) ===")
    print(f"  R²(pos~MD): median={np.nanmedian(r2_in):.3f}  mean={np.nanmean(r2_in):.3f}  "
          f"frac(R²>0.9)={np.mean(r2_in > 0.9):.2f}  frac(R²>0.5)={np.mean(r2_in > 0.5):.2f}")
    print(f"  残差RMSE: pooled={pooled(err_in_all):.3f}ft  (well中央値={np.median(resid_in):.3f}ft)")
    print(f"  検算: TVT~MD直線の残差 pooled={pooled(err_tvt_all):.3f}ft  (pos版と一致なら✓, exp087 linfit≈6.70)")
    print(f"  参考: 評価ゾーンpos変動幅 中央値={np.median(range_pos):.1f}ft")
    print("=== (B) 既知ゾーンから外挿(直線を延長) ===")
    print(f"  末尾30点fit→外挿: pooled残差RMSE={pooled(err_ex30_all):.3f}ft")
    print(f"  既知全点fit→外挿: pooled残差RMSE={pooled(err_exAll_all):.3f}ft")

    # ---- 図: R²ヒスト + in-sample vs 外挿の残差比較
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axs[0]
    ax.hist(r2_in[~np.isnan(r2_in)], bins=40, range=(0, 1), color="#7b3fa0", alpha=0.8)
    ax.axvline(np.nanmedian(r2_in), color="k", ls="--", label=f"median={np.nanmedian(r2_in):.2f}")
    ax.set_title("⑥ pos~MD 直線フィットの R²(評価ゾーン, oracle, 773井)", fontsize=12, fontweight="bold")
    ax.set_xlabel("R²(1井ごと)")
    ax.set_ylabel("井数")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axs[1]
    labels = ["in-sample\n直線(oracle)", "既知全fit\n→外挿", "末尾30fit\n→外挿"]
    vals = [pooled(err_in_all), pooled(err_exAll_all), pooled(err_ex30_all)]
    cols = ["#7b3fa0", "#c0504d", "#c0504d"]
    bars = ax.bar(labels, vals, color=cols, alpha=0.85)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontweight="bold")
    ax.set_title("pos の直線残差: in-sample は小・外挿は大\n(=直線だが傾きが将来で変わる)", fontsize=12, fontweight="bold")
    ax.set_ylabel("pooled 残差RMSE [ft]")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_pos_linearity.png", dpi=140)
    plt.close(fig)
    print("saved fig6")


if __name__ == "__main__":
    main()
