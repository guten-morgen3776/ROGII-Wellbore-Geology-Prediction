"""exp281 の結果を1枚の図にまとめる。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
               "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break

EXP = Path(__file__).resolve().parent
D = json.loads((EXP / "repro_summary.json").read_text())

fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

# ── (1) 再現一致: |実測 − 期待値| と公式 tolerance ───────────────
ax = fig.add_subplot(gs[0, 0])
r = D["reproduction"]
labels = ["pooled RMSE", "level", "swing", "射影 pooled"]
deltas = [abs(r["delta_rmse"]), abs(r["delta_level"]), abs(r["delta_swing"]),
          abs(D["projection_deg4_raw030"]["pooled_rmse"]
              - D["projection_deg4_raw030"]["reported_in_handoff"])]
bars = ax.bar(labels, deltas, color="#2b8a3e")
ax.axhline(5e-5, color="crimson", ls="--", lw=2, label="公式 tolerance 5e-5")
ax.set_yscale("log")
ax.set_ylim(1e-6, 3e-4)
ax.set_ylabel("|実測 − 期待値| (ft, log)")
ax.set_title("① 再現一致 — 全指標が tolerance 内\n(pooled 12.014681 vs 期待 12.014705)",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
for b, v in zip(bars, deltas):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.1e}",
            ha="center", fontsize=8.5)
ax.tick_params(axis="x", labelsize=9)

# ── (2) fold 別 RMSE ─────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
f = pd.DataFrame(D["fold_rmse"])
x = np.arange(5)
ax.bar(x - 0.2, f["rmse_raw"], 0.4, label="raw", color="#adb5bd")
ax.bar(x + 0.2, f["rmse_projected"], 0.4, label="dU射影(deg4,0.3)", color="#1c7ed6")
ax.plot(x + 0.2, D["fold_rmse_projected_reported"], "kx", ms=11, mew=2.2,
        label="handoff 報告値")
ax.set_xticks(x)
ax.set_xticklabels([f"fold{i}\n({n:,})" for i, n in zip(x, f["n_rows"])], fontsize=8.5)
ax.set_ylabel("RMSE (ft)")
ax.set_ylim(9, 13.6)
ax.set_title("② geo_kmeans 5fold 別 RMSE\n(報告値と全fold ±7.5e-5 以内で一致)",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5)
for xi, v in zip(x, f["rmse_projected"]):
    ax.text(xi + 0.2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8)

# ── (3) 同一 fold 上のアーム比較 ─────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
sa = D["standalone_rmse"]
order = ["u_beam", "warp_geo", "hmm", "u_beam_proj", "sdf", "full249_geo"]
disp = {"u_beam": "U-beam(exp281)", "u_beam_proj": "U-beam+射影",
        "warp_geo": "WARP(exp271)", "hmm": "HMM(exp223)",
        "sdf": "CNN-SDF(exp264)", "full249_geo": "full249(exp270)"}
vals = [sa[k] for k in order]
cols = ["#e8590c" if "u_beam" in k else "#868e96" for k in order]
b = ax.barh([disp[k] for k in order], vals, color=cols)
ax.axvline(D["exp275_geo_rounded_base_rmse"], color="#2b8a3e", ls="--", lw=2)
ax.text(D["exp275_geo_rounded_base_rmse"] + 0.12, 2.6,
        f"exp275 4arm blend\n{D['exp275_geo_rounded_base_rmse']:.4f}",
        color="#2b8a3e", fontsize=9, fontweight="bold", va="center", rotation=90)
ax.set_xlim(6, 13)
ax.set_xlabel("pooled RMSE (ft) — 全て同一 geo_kmeans 5fold")
ax.set_title("③ U-beam の立ち位置(単体では最弱)", fontsize=11, fontweight="bold")
for bb, v in zip(b, vals):
    ax.text(v + 0.08, bb.get_y() + bb.get_height() / 2, f"{v:.3f}",
            va="center", fontsize=8.5)
ax.tick_params(axis="y", labelsize=9)

# ── (4) 誤差相関ヒートマップ ─────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
cm = pd.DataFrame(D["residual_correlation"])
keep = ["full249_geo", "warp_geo", "hmm", "sdf", "u_beam"]
cm = cm.loc[keep, keep]
short = {"full249_geo": "full249", "warp_geo": "WARP", "hmm": "HMM",
         "sdf": "SDF", "u_beam": "U-beam"}
im = ax.imshow(cm.values, cmap="RdYlBu_r", vmin=0.2, vmax=1.0)
ax.set_xticks(range(len(keep)))
ax.set_xticklabels([short[k] for k in keep], rotation=35, ha="right", fontsize=9)
ax.set_yticks(range(len(keep)))
ax.set_yticklabels([short[k] for k in keep], fontsize=9)
for i in range(len(keep)):
    for j in range(len(keep)):
        v = cm.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                color="white" if v > 0.72 else "black",
                fontweight="bold" if (keep[i] == "u_beam") ^ (keep[j] == "u_beam") else "normal")
fig.colorbar(im, ax=ax, fraction=0.046)
ax.set_title("④ 残差 Pearson 相関(全アーム geo fold)\nU-beam×WARP=0.270 が最小",
             fontsize=11, fontweight="bold")

# ── (5) 第5アームとして足したときの利得(参考) ───────────────────
ax = fig.add_subplot(gs[1, 1])
p = pd.DataFrame(D["fifth_arm_probe"])
base = D["exp275_geo_rounded_base_rmse"]
for tag, col, lab in (("raw", "#e8590c", "U-beam raw"),
                      ("proj", "#1c7ed6", "U-beam + dU射影")):
    s = p[p["u_variant"] == tag].sort_values("u_weight")
    ax.plot(s["u_weight"], s["rmse"], "o-", color=col, label=lab, lw=2, ms=5)
ax.axhline(base, color="#2b8a3e", ls="--", lw=1.8, label=f"exp275 土台 {base:.4f}")
best = p.loc[p["rmse"].idxmin()]
ax.plot(best["u_weight"], best["rmse"], "*", color="crimson", ms=20, zorder=5)
ax.annotate(f"最良 w={best['u_weight']:.2f} ({best['u_variant']})\n"
            f"{best['rmse']:.4f}  Δ{best['rmse'] - base:+.4f}",
            (best["u_weight"], best["rmse"]), textcoords="offset points",
            xytext=(24, 34), fontsize=9, color="crimson", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))
ax.set_xlabel("U-beam の重み(既存4アームを (1−w) で一律縮小)")
ax.set_ylabel("pooled RMSE (ft)")
ax.set_ylim(6.75, 7.05)
ax.set_title("⑤【参考】第5アーム probe\n※重みは pooled truth 上で選択 = 楽観側の上限",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

# ── (6) サマリテキスト ──────────────────────────────────────────
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")
wt = D["well_tail"]
txt = (
    "【exp281 結論】\n\n"
    f"[PASS] U-beam 再現\n"
    f"   pooled  {r['pooled_rmse']:.6f}\n"
    f"   期待値  {r['expected_pooled_rmse']:.6f}\n"
    f"   Δ = {r['delta_rmse']:+.2e}  (tol 5e-5)\n"
    f"   key='post' / rows 3,783,989 / 773井\n"
    f"   fold map SHA256 一致(=wody geo_kmeans)\n\n"
    f"[PASS] dU射影も再現\n"
    f"   {D['projection_deg4_raw030']['pooled_rmse']:.6f}"
    f"  (報告 11.848810)\n"
    f"   射影の利得 {D['projection_deg4_raw030']['gain_vs_raw']:+.4f} ft\n\n"
    f"■ 井別テール(raw)\n"
    f"   mean {wt['well_mean_rmse']:.2f} / median {wt['well_median_rmse']:.2f}\n"
    f"   Q90 {wt['well_q90_rmse']:.2f} / Q95 {wt['well_q95_rmse']:.2f}\n"
    f"   → 中央値は良いがテールが重い\n\n"
    f"■ 単体では我々の最弱アーム未満\n"
    f"   12.015 vs full249 7.954 / SDF 8.083\n"
    f"   価値があるとすれば脱相関のみ\n\n"
    f"■ 実行コスト: 773井 60.5s (M5, 8スレッド)"
)
ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=10.5,
        transform=ax.transAxes, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.7", fc="#f8f9fa", ec="#adb5bd"))

fig.suptitle(
    "exp281 — yiyu STRIDE-U(非PF)U-beam の geo_kmeans 5fold pooled CV 再現",
    fontsize=15, fontweight="bold", y=0.975)
fig.savefig(EXP / "exp281_u_beam_repro.png", dpi=130, bbox_inches="tight")
print("saved", EXP / "exp281_u_beam_repro.png")
