#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selector_leak.json を図にする。"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
from common import setup_japanese_font  # noqa
setup_japanese_font()

LA = EXP / "artifacts" / "leak_audit"
d = json.loads((LA / "selector_leak.json").read_text())
runs = d["ablation_runs"]
anchor = d["ablation_config"]["anchor_rmse_subset"]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

# --- (1) mtw4 / sg_prop の RMSE 比較 ---
ax = axes[0]
order = [("normal_0", "通常\n(両selector ON)"), ("sg_off_0", "sg selector OFF"),
         ("memb_off_0", "member selector\nOFF"), ("both_off_0", "両方 OFF"),
         ("memb_fpblank_0", "★member selector\n指紋列を潰す")]
rand_sg = [runs[f"sg_rand_{s}"]["sg_prop_rmse"] for s in (11, 22, 33)]
rand_both = [runs[f"both_rand_{s}"]["memb_path_mtw4_d_rmse"] for s in (11, 22, 33)]
labels = [l for _, l in order] + ["ランダム化\n(seed3本平均)"]
sgp = [runs[k]["sg_prop_rmse"] for k, _ in order] + [float(np.mean(rand_sg))]
m4 = [runs[k].get("memb_path_mtw4_d_rmse", np.nan) for k, _ in order] + [float(np.mean(rand_both))]
x = np.arange(len(labels))
ax.bar(x - 0.2, sgp, 0.4, label="sg_prop", color="#7aa6c2")
ax.bar(x + 0.2, m4, 0.4, label="memb_path_mtw4", color="#c9736b")
ax.axhline(anchor, ls="--", c="k", lw=1, label=f"アンカー exp249 ({anchor:.3f})")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
ax.set_ylabel("RMSE (ft)"); ax.set_ylim(6.5, 9.2)
ax.set_title("① selector を切ると sidecar 出力はどう動くか\n(120井, anchor=exp249)", fontsize=11)
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
for xi, v in zip(x - 0.2, sgp): ax.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)
for xi, v in zip(x + 0.2, m4): ax.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)

# --- (2) bootstrap CI ---
ax = axes[1]
keys = ["mtw4: normal vs memb_off (=member selector の全寄与)",
        "mtw4: normal vs both_off",
        "mtw4: normal vs sg_off (=sg selector の寄与, 負なら sg は有害)",
        "sg_prop: normal vs sg_off",
        "mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"]
short = ["member selector の全寄与\n(mtw4)", "両 selector の全寄与\n(mtw4)",
         "sg selector の寄与\n(mtw4)", "sg selector の寄与\n(sg_prop)",
         "★指紋列を潰した差\n= memorization 成分"]
b = d["bootstrap_perwell"]
y = np.arange(len(keys))[::-1]
for yi, k in zip(y, keys):
    v = b[k]
    c = "#c0392b" if "指紋" in k else "#2c6fa8"
    ax.plot([v["ci95"][0], v["ci95"][1]], [yi, yi], c=c, lw=2.5)
    ax.plot(v["delta"], yi, "o", c=c, ms=8)
    ax.text(v["delta"], yi + 0.22, f'{v["delta"]:+.4f}', ha="center", fontsize=8, color=c)
ax.axvline(0, c="k", lw=1)
ax.set_yticks(y); ax.set_yticklabels(short, fontsize=8)
ax.set_xlabel("Δ RMSE (ft)  負 = selector が効いている")
ax.set_title("② 井単位 bootstrap 95%CI (n=10000)\n★指紋列テストだけ 0 に張り付く", fontsize=11)
ax.grid(axis="x", alpha=0.3)

# --- (3) selector の gain 内訳 ---
ax = axes[2]
g = d["selector_gain"]["member_selector_top8"]
ks = list(g)[::-1]
vs = [g[k] * 100 for k in ks]
cols = ["#c0392b" if k in d["selector_gain"]["fingerprint_cols"] else "#7f8c8d" for k in ks]
ax.barh(np.arange(len(ks)), vs, color=cols)
ax.set_yticks(np.arange(len(ks))); ax.set_yticklabels(ks, fontsize=8)
ax.set_xlabel("LightGBM gain シェア (%)")
fp = d["selector_gain"]["member_selector_fingerprint_share"] * 100
ax.set_title(f"③ member selector の gain 内訳\n赤=井を特定できる指紋列 (全体で {fp:.1f}%)", fontsize=11)
ax.grid(axis="x", alpha=0.3)

fig.suptitle("exp262 リーク監査 疑いA: selector(全井学習)のリーク定量  "
             "— 寄与 0.700ft のうち memorization 成分は 0.0002ft", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = LA / "selector_leak.png"
fig.savefig(out, dpi=140)
print("saved", out)
