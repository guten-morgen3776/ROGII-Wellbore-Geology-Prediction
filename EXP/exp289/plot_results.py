#!/usr/bin/env python3
"""exp289 — 結果を4枚のパネルで図示する."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf",
            "**/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat, recursive=True)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break

E = Path(__file__).resolve().parent
R = json.loads((E / "artifacts" / "results.json").read_text())
V = R["variants"]
BASE = R["base_tag"]
MDE = R["mde"]
base = V[BASE]["pooled_rmse"]

ORDER = [("none_s42", "none\n411列\n(基準)"), ("path7_s42", "path7\n418列\n生path4+差分3"),
         ("upf_path_s42", "upf_path\n412列\nUPF経路1列"), ("upf_stats_s42", "upf_stats\n420列\nUPF確信度9列"),
         ("full14_s42", "full14\n425列\ndup3列除去"), ("upf10_s42", "★upf10\n421列\nUPF10列"),
         ("full17_s42", "full17\n428列\nyiyu の17列")]
ORDER = [(t, l) for t, l in ORDER if t in V]

fig = plt.figure(figsize=(16.5, 10.5))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22)

# (1) pooled CV
ax = fig.add_subplot(gs[0, 0])
vals = [V[t]["pooled_rmse"] for t, _ in ORDER]
cols = ["0.55" if t == BASE else ("#c0392b" if V[t]["delta_vs_base"] > 0 else "#1a7f37")
        for t, _ in ORDER]
b = ax.bar(range(len(ORDER)), vals, color=cols, width=0.62)
ax.bar_label(b, fmt="%.4f", fontsize=9)
ax.axhspan(base - MDE, base + MDE, color="0.85", zorder=0)
ax.axhline(base, color="0.4", ls="--", lw=1)
for i, (t, _) in enumerate(ORDER):
    d = V[t]["delta_vs_base"]
    if t != BASE:
        ax.text(i, min(vals) - 0.036, f"Δ{d:+.4f}", ha="center", fontsize=9,
                color="#b00" if d > 0 else "#0a7", fontweight="bold")
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels([l for _, l in ORDER], fontsize=8)
ax.set_ylabel("773 geo CV pooled RMSE (ft)")
ax.set_ylim(min(vals) - 0.045, max(vals) + 0.018)
ax.set_title(f"(1) pooled CV — ★効果は UPF10 に集中\n灰帯 = 測定限界 MDE ±{MDE}", fontsize=11)

# (2) UPF10 の分解(交互作用)
ax = fig.add_subplot(gs[0, 1])
parts = {"upf_path\n(経路1列)": "upf_path_s42", "upf_stats\n(確信度9列)": "upf_stats_s42",
         "upf10\n(両方)": "upf10_s42"}
have = {k: v for k, v in parts.items() if v in V}
d = [-V[v]["delta_vs_base"] for v in have.values()]
if len(d) == 3:
    inter = d[2] - (d[0] + d[1])
    b = ax.bar(range(3), d, color=["#2e86c1", "#8e44ad", "#1a7f37"], width=0.55)
    ax.bar_label(b, fmt="−%.4f", fontsize=10)
    ax.plot([0, 1], [d[0] + d[1]] * 2, color="#e67e22", lw=2, ls="--")
    ax.annotate(f"単純和 {d[0]+d[1]:.4f}", xy=(0.5, d[0] + d[1]), xytext=(0.5, d[0] + d[1] + 0.003),
                ha="center", fontsize=9, color="#e67e22")
    ax.annotate(f"★交互作用 +{inter:.4f}\n({inter/d[2]*100:.0f}%)",
                xy=(2, d[2]), xytext=(1.30, d[2] * 0.50), fontsize=10, color="#c0392b",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax.set_xticks(range(3))
    ax.set_xticklabels(list(have), fontsize=9)
ax.set_ylabel("改善幅 |Δ RMSE| (ft)")
ax.set_title("(2) UPF10 の分解 — 確信度列は予測子でなく★ゲート\n"
             "片方だけでは効かず、同席して初めて load-bearing", fontsize=11)

# (3) fold別 Δ
ax = fig.add_subplot(gs[1, 0])
show = [t for t in ("upf10_s42", "full17_s42", "full14_s42", "path7_s42") if t in V]
bf = V[BASE]["fold_rmse"]        # ★evaluate.py 側で pooled を除去済み・fold順
w = 0.8 / len(show)
for j, t in enumerate(show):
    fr = V[t]["fold_rmse"]
    dd = [f - b0 for f, b0 in zip(fr, bf)]
    ax.bar(np.arange(len(dd)) + j * w - 0.4 + w / 2, dd, width=w, label=t.replace("_s42", ""))
ax.axhline(0, color="0.3", lw=1)
ax.set_xticks(range(len(bf)))
ax.set_xticklabels([f"fold{i+1}" for i in range(len(bf))])
ax.set_ylabel("Δ RMSE vs 基準 (ft)")
ax.legend(fontsize=8.5)
ax.set_title("(3) fold別 Δ — ★4/5 fold で改善、fold5 のみ悪化\n"
             "[[exp288]] の『fold3/4 が全部食う』とは別の挙動", fontsize=11)

# (4) 井バケット別
ax = fig.add_subplot(gs[1, 1])
tgt = "upf10_s42" if "upf10_s42" in V else show[0]
bk = V[tgt].get("buckets", {})
if bk:
    ks = list(bk)
    dv = [bk[k]["delta_mean"] for k in ks]
    b = ax.bar(range(len(ks)), dv, color=["#7f8c8d", "#2e86c1", "#1a7f37"], width=0.55)
    ax.bar_label(b, fmt="%+.4f", fontsize=10)
    for i, k in enumerate(ks):
        ax.text(i, 0.0006, f"{bk[k]['improved']}/{bk[k]['wells']}井 改善",
                ha="center", fontsize=8.5, color="0.25")
    ax.axhline(0, color="0.3", lw=1)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, fontsize=9.5)
ax.set_ylabel("井別 RMSE の平均 Δ (ft)")
ax.set_title(f"(4) 井バケット別 Δ({tgt.replace('_s42','')})\nバケットは full249 の per-well RMSE で切る", fontsize=11)

sig = R.get("seed_sigma", {})
sub = " / ".join(f"{k} seed sd={v['sd']:.4f}(n={v['n']})" for k, v in sig.items())
fig.suptitle("exp289 — yiyu の「17次元 path」を ModelB(geo_v5na 411列)に足す\n"
             f"★効果 −0.082 は 100% が UPF10 由来・生path7は null / {sub}", fontsize=13)
fig.subplots_adjust(top=0.88, bottom=0.07, left=0.06, right=0.98)
out = E / "exp289_upf_transplant.png"
fig.savefig(out, dpi=140)
print(f"[write] {out}")
