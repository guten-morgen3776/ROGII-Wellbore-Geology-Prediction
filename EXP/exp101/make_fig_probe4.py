"""exp101 probe4 summary figure (adversarial steelman test)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
d1 = pd.read_csv(os.path.join(HERE, "t1_perstep.csv"))
d2 = pd.read_csv(os.path.join(HERE, "t2_cumulative.csv"))
d2b = pd.read_csv(os.path.join(HERE, "t2b_decisive.csv"))

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))

ax[0].plot(d1.W, d1.chain_dTVT, "o-", color="#1f77b4", lw=2, label="mover = dTVT (正しい物理)")
ax[0].plot(d1.W, d1.chain_dpos, "s-", color="#d62728", lw=2, label="mover = dpos (pos枠組み)")
ax[0].plot(d1.W, d1.chain_dZ, "^--", color="#999999", lw=1.5, label="mover = dZ (既知幾何のみ)")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xlabel("窓スケール W [ft]"); ax[0].set_ylabel("r( GR'(TVT)·mover , 観測ΔGR )")
ax[0].set_title("T1 評価ゾーン連鎖律\nGRが説明するのは dTVT であって dpos でない", fontsize=11)
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].plot(d2.L, d2.r_GRest_cumTVT, "o-", color="#1f77b4", lw=2, label="r(GR積分推定, cumTVT)")
ax[1].plot(d2.L, d2.r_GRest_cumPos, "s-", color="#d62728", lw=2, label="r(GR積分推定, cumPos)")
ax[1].plot(d2.L, d2.r_GRest_cumZ, "^--", color="#999999", lw=1.5, label="r(GR積分推定, cumZ)")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xscale("log"); ax[1].set_xlabel("積分区間 L [ft] (log)")
ax[1].set_ylabel("相関 r"); ax[1].set_title("T2 累積/積分レジーム\n長スケールでも cumTVT のみ当たる (cumPos≈0)", fontsize=11)
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].plot(d2b.L, d2b.partial_GRest_cumPos_given_cumTVT, "o-", color="#d62728", lw=2,
           label="部分相関 r(GR, cumPos | cumTVT)")
ax[2].plot(d2b.L, d2b.r_cumTVT_cumZ, "x:", color="#555555", lw=1.5,
           label="r(cumTVT, cumZ) 真の交絡")
ax[2].axhline(0, color="k", lw=0.6)
ax[2].set_xscale("log"); ax[2].set_xlabel("積分区間 L [ft] (log)")
ax[2].set_ylabel("相関 r")
ax[2].set_title("T2b 決定的判定\ncumTVTを統制すると pos優位は消える(≈0)\n=GRは独立なディップ情報を持たない", fontsize=11)
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

fig.suptitle("exp101 PROBE4: GR↔pos変化 は GR↔TVT変化 と情報的に同一(既知Zの再添字)— pos枠組みは厳密に劣る (773井, 評価ゾーン)",
             fontsize=12.5, y=1.02)
fig.tight_layout()
p = os.path.join(HERE, "fig_probe4.png")
fig.savefig(p, dpi=130, bbox_inches="tight")
print("saved", p)
