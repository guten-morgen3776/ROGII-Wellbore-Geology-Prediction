"""
exp189 補足2 — 個別坑道の近傍選択を「縦断面(along-track × Z)」で可視化。

依頼(ユーザ): 上から見た図(viz_patterns)だけでなく、Z軸を縦軸に取った図も。
坑道は上から見ると概ね線分なので、その主方向(heel→toe)を横軸に取り断面として切り出す。

section 方向 û = ターゲット評価ゾーン XY の第一主成分(PS点基準・toe向き正)。
全点(ターゲット + 選択近傍井)を û に投影 s = (X-Xps)·û を横軸、Z を縦軸に描画。
= 近傍井が「どの深度帯を通るか」がターゲット坑道と並べて見える。
(TVT ≈ EGFDL − Z + C[exp116] なので Z の並びは TVT レジームの並びを反映)

viz_patterns.BATCHES / eval_well を再利用(選択パターンは平面図と完全一致)。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import viz_patterns as V  # noqa: E402

SECT_BATCHES = {
    "fig_section.png": V.BATCHES["fig_patterns.png"],
    "fig_section2.png": V.BATCHES["fig_patterns2.png"],
    "fig_section3.png": V.BATCHES["fig_patterns3.png"],
    "fig_section4.png": V.BATCHES["fig_patterns4.png"],
}


def section_axis(R):
    """ターゲット評価ゾーンの主方向 û(PS基準, toe向き正) と投影関数を返す。"""
    df = R["df"]; ev = R["ev"]; aidx = R["aidx"]
    X = df.X.values; Y = df.Y.values
    xe, ye = X[ev], Y[ev]
    xm, ym = xe.mean(), ye.mean()
    C = np.cov(np.vstack([xe - xm, ye - ym]))
    _, vec = np.linalg.eigh(C)
    u = vec[:, -1]
    xps, yps = X[aidx], Y[aidx]
    if np.dot([xm - xps, ym - yps], u) < 0:
        u = -u
    return lambda x, y: (np.asarray(x) - xps) * u[0] + (np.asarray(y) - yps) * u[1]


def draw(fmap, results, outname):
    nrow = len(results)
    fig, axes = plt.subplots(nrow, 3, figsize=(15, 4.4 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    cmap = plt.cm.tab10
    for i, (w, desc, R) in enumerate(results):
        df = R["df"]; kn = R["kn"]; ev = R["ev"]; aidx = R["aidx"]
        Z = df.Z.values
        sproj = section_axis(R)
        s_t = sproj(df.X.values, df.Y.values)
        # 選択井 Z profile(全レベルの井を先に読み、行の s/Z 範囲を決める)
        prof = {}
        for lvl, sc in R["levels"].items():
            for nm in sc["wells"]:
                if nm not in prof:
                    d = pd.read_csv(fmap[nm], usecols=["X", "Y", "Z"]).dropna().iloc[::V.STEP if hasattr(V, "STEP") else 25]
                    prof[nm] = (sproj(d.X.values, d.Y.values), d.Z.values)
        s_all = [s_t] + [p[0] for p in prof.values()]
        z_all = [Z] + [p[1] for p in prof.values()]
        s_all = np.concatenate(s_all); z_all = np.concatenate(z_all)
        pad_s = 0.05 * np.ptp(s_all)
        slim = (s_all.min() - pad_s, s_all.max() + pad_s)
        # Z は評価ゾーン帯にズーム(垂直ビルド区間=浅い側の少数点でレンジが潰れるのを防ぐ)。
        # ターゲット評価ゾーン Z ± マージンを基準に、選択井の水平部 Z も含める robust 範囲。
        zev = Z[ev]
        zlo = min(np.percentile(z_all, 2), zev.min())
        zhi = max(np.percentile(z_all, 70), zev.max())
        pad_z = 0.12 * (zhi - zlo)
        zlim = (zlo - pad_z, zhi + pad_z)
        for c, (lvl, sc) in enumerate(R["levels"].items()):
            ax = axes[i, c]
            for k, nm in enumerate(sc["wells"]):
                sn, zn = prof[nm]
                col = cmap(k % 10)
                ax.plot(sn, zn, color=col, lw=1.6, zorder=4)
                jmid = len(sn) // 2
                ax.scatter(sn[jmid], zn[jmid], s=70, color=col, edgecolors="k",
                           lw=0.5, zorder=5)
                ax.annotate(f"r{R['rank'][nm]}", (sn[jmid], zn[jmid]), fontsize=8,
                            fontweight="bold", xytext=(4, 3),
                            textcoords="offset points", zorder=6)
            ax.plot(s_t[kn], Z[kn], color="k", lw=1.6, zorder=7)
            ax.plot(s_t[ev], Z[ev], color="#d62728", lw=2.4, zorder=7)
            ax.scatter(s_t[aidx], Z[aidx], marker="*", s=240, color="gold",
                       edgecolors="k", lw=0.8, zorder=8)
            ax.set_xlim(slim); ax.set_ylim(zlim)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{lvl}\n{sc['label']}  RMSE={sc['rmse']:.2f} "
                         f"(Δ{-sc['delta']:.2f} vs base)", fontsize=10)
            ax.set_xlabel("断面距離 s (ft, heel→toe)", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{w}\n{desc}\nbase(dist4)={R['base_r']:.2f}\nZ (ft)",
                              fontsize=9)
    handles = [
        Line2D([0], [0], color="k", lw=1.6, label="ターゲット既知(pre-PS)"),
        Line2D([0], [0], color="#d62728", lw=2.4, label="ターゲット評価ゾーン"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="k", markersize=15, label="PS点"),
        Line2D([0], [0], color=cmap(0), lw=1.6, label="採用近傍井 Z profile(rN=距離rank)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, 1.005))
    plt.suptitle("exp189補足2: 個別坑道の縦断面(断面距離 × Z) — 近傍選択パターン", y=1.015,
                 fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    out = HERE / outname
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[saved] {out}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    ref, cloud, blocks, vgm, fmap = V.build()
    for outname, targets in SECT_BATCHES.items():
        if args.only and outname != args.only:
            continue
        results = []
        for w, desc in targets:
            R = V.eval_well(w, ref, cloud, blocks, vgm, fmap)
            if R is None:
                continue
            results.append((w, desc, R))
        if results:
            draw(fmap, results, outname)


if __name__ == "__main__":
    main()
