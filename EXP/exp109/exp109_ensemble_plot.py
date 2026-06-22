"""exp109 図2: アンサンブル可否。
  左 : 2-arm ブレンド RMSE vs UK重み w(全手法とも w=1=UK で最小=内点最適なし→混ぜる利得ゼロ)
  右 : corr(e_uk, e_method) と単体RMSE(高相関×単体劣=「UK誤差+同符号ノイズ」で直交せず)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent
UK_REF = 10.6414
d = np.load(HERE / "exp109_ens_points.npz", allow_pickle=True)
METHODS = ["uk", "tps", "tps_nug", "biharmonic", "bih_nug", "multiquadric", "cubic"]
true = d["true"].astype(np.float64)
P = {m: d[m].astype(np.float64) for m in METHODS}
NONUK = [m for m in METHODS if m != "uk"]
summ = pd.read_csv(HERE / "exp109_ensemble.csv").set_index("method")

LAB = {"tps_nug": "TPS平滑", "tps": "TPS厳密", "biharmonic": "biharmonic(最小曲率)",
       "bih_nug": "最小曲率平滑", "multiquadric": "Multiquadric", "cubic": "Cubic"}
CMAP = plt.cm.viridis(np.linspace(0, 0.85, len(NONUK)))

fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))

# --- 左: 2-arm w-sweep ---
ws = np.linspace(0, 1, 41)
for m, col in zip(NONUK, CMAP):
    rs = [np.sqrt(np.mean((w * P["uk"] + (1 - w) * P[m] - true) ** 2)) for w in ws]
    ax[0].plot(ws, rs, "-", color=col, lw=1.8, label=LAB[m])
ax[0].axhline(UK_REF, ls=":", c="#2c7fb8", lw=1.4)
ax[0].scatter([1.0], [UK_REF], s=90, color="#2c7fb8", zorder=5, label=f"UK単体={UK_REF:.2f}")
ax[0].set_xlabel("ブレンド重み w  (0 = 各手法のみ ←→ 1 = UKのみ)")
ax[0].set_ylabel("pooled RMSE (ft)")
ax[0].set_title("① 2-arm ブレンド  w·UK + (1−w)·手法\n全手法 w=1(UK端)で最小=内点に谷なし=混合利得ゼロ")
ax[0].legend(fontsize=8.5, loc="upper right")
ax[0].grid(alpha=0.3)
ax[0].set_xlim(0, 1)

# --- 右: 相関 × 単体劣位 ---
cc = [summ.loc[m, "corr"] for m in NONUK]
sg = [summ.loc[m, "single"] for m in NONUK]
for m, x, y, col in zip(NONUK, sg, cc, CMAP):
    ax[1].scatter([x], [y], s=140, color=col, edgecolors="k", zorder=4)
    ax[1].annotate(LAB[m], (x, y), textcoords="offset points", xytext=(8, 5), fontsize=8.5)
ax[1].axvline(UK_REF, ls=":", c="#2c7fb8", lw=1.4)
ax[1].text(UK_REF + 0.15, 0.46, "UK単体\n10.64", color="#2c7fb8", fontsize=9, va="bottom")
ax[1].set_xlabel("各手法の単体 pooled RMSE (ft)  → 右ほど劣")
ax[1].set_ylabel("corr( e_UK , e_手法 )  → 上ほどUKと同方向誤差")
ax[1].set_title("② なぜ混ぜても効かないか\n全手法が『UK誤差と同符号(0.5–0.9)× 単体は劣』\n=直交せず=足すとノイズ注入")
ax[1].grid(alpha=0.3)
ax[1].set_ylim(0.4, 1.0)

plt.tight_layout()
out = HERE / "fig2_ensemble.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"[plot] wrote {out}")
