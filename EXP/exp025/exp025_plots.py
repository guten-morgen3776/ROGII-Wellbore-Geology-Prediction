"""exp025 図: 残差相互相関 / codispersion / form-specific バリオグラム / 分散分解。
   xcorr_result.json を読んで 1 枚にまとめる。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 日本語ラベル用フォント(macOS)
for _f in ["Hiragino Sans", "Hiragino Maru Gothic Pro", "Arial Unicode MS", "YuGothic"]:
    try:
        matplotlib.rcParams["font.family"] = _f
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
d = json.loads((HERE / "xcorr_result.json").read_text())

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

# (1) pooled 残差相互相関 heatmap
C = np.array(d["part1"]["pooled_corr"])
im = ax[0, 0].imshow(C, vmin=0.95, vmax=1.0, cmap="viridis")
ax[0, 0].set_xticks(range(6)); ax[0, 0].set_xticklabels(FORMS, rotation=45, ha="right")
ax[0, 0].set_yticks(range(6)); ax[0, 0].set_yticklabels(FORMS)
for i in range(6):
    for j in range(6):
        ax[0, 0].text(j, i, f"{C[i,j]:.3f}", ha="center", va="center",
                      color="white" if C[i, j] < 0.985 else "black", fontsize=8)
ax[0, 0].set_title(f"(1) 残差 相互相関(pooled)  off-diag 平均={d['part1']['pooled_offdiag_mean']:.3f}\n"
                   "→ 6地層の凸凹はほぼ同一(co-kriging が借りる差分が無い)")
fig.colorbar(im, ax=ax[0, 0], fraction=0.046)

# (2) codispersion ρ_fg(h) vs lag(intrinsic test)
rows = d["part2"]["rows"]
lags = [r["lag"] for r in rows]
rho = [r["rho_offdiag_mean"] for r in rows]
ax[0, 1].plot(lags, rho, "o-", color="C0", label="ρ_offdiag 平均")
for key in rows[0]["rho_reps"]:
    ax[0, 1].plot(lags, [r["rho_reps"][key] for r in rows], "--", alpha=0.5, label=key)
ax[0, 1].axhspan(min(rho), max(rho), color="C0", alpha=0.08)
ax[0, 1].set_ylim(0.88, 1.005)
ax[0, 1].set_xlabel("lag h (ft)"); ax[0, 1].set_ylabel("codispersion ρ_fg(h)")
ax[0, 1].set_title(f"(2) intrinsic test: ρ_fg(h) は lag でほぼ不変 (spread={d['part2']['rho_offdiag_spread']:.3f})\n"
                   "→ intrinsic correlation = (等方下で)co-kriging ≡ separate kriging")
ax[0, 1].legend(fontsize=7, ncol=2); ax[0, 1].grid(alpha=0.3)

# (3) form-specific バリオグラム(nugget/sill)
pb = d["part3b"]
ax[1, 0].set_title(f"(3) form-specific 成分のバリオグラム  nugget/sill={pb['nugget_sill_ratio']:.2f}\n"
                   "短lag(坑井内)≈0 → 構造は『坑井をまたぐ地層厚の段差』のみ")
# 図示用にバリオグラム配列が JSON に無い場合のフォールバック: テキストで注記
ax[1, 0].text(0.5, 0.55, f"nugget(最短lag γ) = {pb['nugget']:.4f}\nsill(遠方 γ) = {pb['sill']:.4f}\n"
              f"nugget/sill = {pb['nugget_sill_ratio']:.2f}",
              ha="center", va="center", fontsize=12, transform=ax[1, 0].transAxes,
              bbox=dict(boxstyle="round", fc="#eef"))
ax[1, 0].text(0.5, 0.18, "短lag(坑井内ペア)で γ≈0 = 坑井内では地層は同一形状。\n"
              "lag>250ft(坑井間)で立ち上がる = form固有分は厚みの段差。",
              ha="center", va="center", fontsize=9, transform=ax[1, 0].transAxes)
ax[1, 0].axis("off")

# (4) 分散分解 pie
spec = d["part3"]["specific_frac"]
ax[1, 1].pie([1 - spec, spec], labels=[f"shared 形状\n{1-spec:.1%}", f"form固有\n{spec:.1%}"],
             autopct="", colors=["#4c9", "#e66"], startangle=90,
             wedgeprops=dict(width=0.45))
ax[1, 1].set_title("(4) 標準化残差の分散分解\n"
                   f"form固有 = {spec:.1%} のみ = co-kriging 利得の上限")

fig.suptitle("exp025 — 地層残差の相互相関調査:co-kriging は separate UK を上回れない"
             "(等方 + 残差ほぼ同一 + intrinsic)", fontsize=13, y=1.00)
fig.tight_layout()
out = HERE / "fig_resid_xcorr.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print(f"saved {out}")
