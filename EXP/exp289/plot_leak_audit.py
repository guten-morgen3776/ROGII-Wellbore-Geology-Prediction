#!/usr/bin/env python3
"""exp289 — structural cloud リーク監査の結果を図示する."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
R = json.loads((E / "artifacts" / "struct_cloud_audit.json").read_text())
PERS = R["ANCC"]["rmse_persistence"]

LAB = {"with_self": "自井を含む\n(= self除外が無い場合)",
       "self_only": "自井のみ除外\n★= cached / deploy",
       "fold_out": "自fold全体を除外\n★= strict"}
COL = {"with_self": "#c0392b", "self_only": "#2e86c1", "fold_out": "#28b463"}

fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))

for k, form in enumerate(("ANCC", "EGFDL")):
    d = R[form]["rmse_drift"]
    keys = ["with_self", "self_only", "fold_out"]
    vals = [d[x] for x in keys]
    b = ax[k].bar(range(3), vals, color=[COL[x] for x in keys], width=0.6)
    ax[k].bar_label(b, fmt="%.2f", fontsize=11)
    ax[k].axhline(PERS, color="0.3", ls="--", lw=1.4)
    ax[k].text(2.45, PERS + 0.9, f"persistence {PERS:.2f}", ha="right", fontsize=9, color="0.3")
    ax[k].set_xticks(range(3))
    ax[k].set_xticklabels([LAB[x] for x in keys], fontsize=9)
    ax[k].set_ylabel("cloud から読めた TVT ドリフトの RMSE (ft)")
    ax[k].set_ylim(0, max(vals) * 1.18)
    delta = d["self_only"] - d["fold_out"]
    ax[k].set_title(
        f"({k+1}) {form} 面  —  自井除外で情報は消える\n"
        f"cached vs strict の差 = {delta:+.2f} ft(persistence の {abs(delta)/PERS*100:.1f}%)",
        fontsize=11)

fig.suptitle(
    "exp289 — UPF structural cloud は「ターゲットリーク」か?\n"
    f"自井の点が最近傍になる割合 {R['ANCC']['nearest_point_is_self_frac']*100:.1f}% / "
    f"上位KQ=60点を占める donor 井は中央値 {R['ANCC']['donor_wells_in_top_KQ_median']:.0f} 本 "
    f"/ 評価 {R['config']['n_wells_eval']}井・cloud {R['config']['n_wells_cloud']}井",
    fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.90))
out = E / "exp289_struct_cloud_leak_audit.png"
fig.savefig(out, dpi=140)
print(f"[write] {out}")
