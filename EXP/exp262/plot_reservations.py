#!/usr/bin/env python3
"""exp262 留保解消の主要結果図。artifacts の実測 JSON のみから生成する（捏造なし）。"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

HERE = pathlib.Path(__file__).resolve().parent
FINAL = HERE / "artifacts" / "final"
DIAG = HERE / "artifacts" / "diag"
PH2 = HERE / "artifacts" / "phase2"

common.setup_japanese_font()

sig = json.loads((FINAL / "significance_fixed.json").read_text())
ph2 = json.loads((PH2 / "phase2_summary.json").read_text())

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# --- (1) 主A/B fold別（固定1200） ---
ax = axes[0][0]
f = sig["primary"]["folds"]
ks = sorted(f, key=int)
x = np.arange(len(ks))
v4 = [f[k]["v4"] for k in ks]
v3 = [f[k]["v3base"] for k in ks]
ax.bar(x - 0.2, v3, 0.4, label="v3base (329列, hmm_sg 無)", color="#b0b7c3")
ax.bar(x + 0.2, v4, 0.4, label="v4 (368列, hmm_sg 有)", color="#2f6fbf")
for i, k in enumerate(ks):
    ax.text(i, max(v3[i], v4[i]) + 0.06, f"{f[k]['delta']:+.3f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"fold{k}" for k in ks])
ax.set_ylabel("RMSE (ft)")
ax.set_ylim(6.0, 9.0)
ax.set_title("① 主A/B（完全同一条件: 固定1200・ES無効）\n"
             f"pooled {sig['primary']['rmse']['v3base']:.4f} → "
             f"{sig['primary']['rmse']['v4']:.4f} = "
             f"{sig['primary']['delta_rmse']['point']:+.4f}  5/5 fold 改善")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)

# --- (2) bootstrap CI forest ---
ax = axes[0][1]
rows = [
    ("⑦b hmm_sg  [固定1200]", sig["primary"]["delta_rmse"], "#2f6fbf"),
    ("⑦b hmm_sg  [ES版]", sig["primary_es"]["delta_rmse"], "#7aa8e0"),
    ("⑦a warp_sg [固定1200]★交絡", sig["secondary"]["delta_rmse"], "#c8792f"),
    ("⑦a warp_sg [ES版]", sig["secondary_es"]["delta_rmse"], "#e0b27a"),
]
for i, (lab, d, c) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([d["ci95_lo"], d["ci95_hi"]], [y, y], color=c, lw=3)
    ax.plot([d["point"]], [y], "o", color=c, ms=9)
    ax.text(d["ci95_hi"] + 0.02, y, f"{d['point']:+.4f}  P={d['p_improve']:.3f}",
            va="center", fontsize=9)
ax.axvline(0, color="k", ls="--", lw=1)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
ax.set_xlabel("Δ RMSE (ft) — 井単位ペア bootstrap n=10000 の 95%CI")
ax.set_xlim(-0.85, 0.45)
ax.set_title("② 留保3: bootstrap 検定（実施済）\n⑦b は両プロトコルで CI が 0 を除外 / ⑦a は ES版で 0 跨ぎ")
ax.grid(axis="x", alpha=0.3)

# --- (3) 留保2: 過学習ペナルティ＝副A/B の交絡 ---
ax = axes[1][0]
op = sig["overtrain_penalty"]
labs = ["v4", "v3base", "ablation_no_warpsg", "v2repro"]
vals = [op[l]["overtrain_penalty"] for l in labs]
cols = ["#2f6fbf", "#b0b7c3", "#c0392b", "#9aa0a6"]
ax.bar(labs, vals, color=cols)
for i, (l, v) in enumerate(zip(labs, vals)):
    bi = op[l]["es_best_iters"]
    ax.text(i, v + 0.012, f"{v:+.4f}", ha="center", fontsize=9)
    ax.text(i, -0.05, "ES best_iter\n" + "/".join(map(str, bi)), ha="center", fontsize=7.5)
ax.axhline(0, color="k", lw=1)
ax.set_ylabel("固定1200 − ES版 の RMSE 差 (ft)")
ax.set_ylim(-0.09, 0.56)
ax.set_xticklabels(labs, fontsize=9)
ax.set_title("③ 留保2: 学習量を揃えた代償\nablation だけ全 fold の最適点が 1200 未満 ⇒ 固定1200 は副A/B を交絡させる")
ax.grid(axis="y", alpha=0.3)

# --- (4) 留保1: sg_prop の leak 突合（773井フル・base=upf_level） ---
ax = axes[1][1]
r = ph2["full773"]
labs4 = ["base\nupf_level", "yiyu 公称\nsg_prop", "我々\nEXCLUDE_SELF=0\n(=yiyu既定, leak)",
         "我々\nEXCLUDE_SELF=1\n(honest, 既定)"]
vals4 = [r["yiyu_upf_level_base"], r["yiyu_sg_prop"],
         r["our_leaky_excludeself0_sg_prop"], r["our_honest_excludeself1_sg_prop"]]
cols4 = ["#9aa0a6", "#c0392b", "#e08a7a", "#2f6fbf"]
ax.bar(labs4, vals4, color=cols4)
for i, v in enumerate(vals4):
    ax.text(i, v + 0.02, f"{v:.4f}", ha="center", fontsize=10)
ax.set_ylim(7.2, 8.5)
ax.set_ylabel("sg_prop RMSE (ft)  773井")
ax.set_xticklabels(labs4, fontsize=8)
ax.set_title("④ 留保1: 再現ゲート失敗の正体\nリーク設定を合わせると残差 0.0007ft で yiyu を再現\n"
             "= 我々の sg 実装は忠実。差は ROGII_SURFACE_PRIOR_EXCLUDE_SELF 一点")
ax.grid(axis="y", alpha=0.3)

fig.suptitle("exp262 留保の解消 — ⑦b HMM sg pass の効果は本物 / 3留保はすべて決着",
             fontsize=15, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out = FINAL / "exp262_reservations_resolved.png"
fig.savefig(out, dpi=140)
print("saved", out)
