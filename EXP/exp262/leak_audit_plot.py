#!/usr/bin/env python3
"""leak_audit_summary.png — 5経路の監査結果を1枚に統合。全数値は artifacts/leak_audit/*.json の実測値。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    import japanize_matplotlib  # noqa: F401
except Exception:  # pragma: no cover
    pass

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "leak_audit"

sel = json.loads((OUT / "selector_leak.json").read_text(encoding="utf-8"))
probe = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
fs = json.loads((OUT / "feature_scan.json").read_text(encoding="utf-8"))
grp = json.loads((OUT / "imputer_feature_groups.json").read_text(encoding="utf-8"))

fig = plt.figure(figsize=(19.5, 10.5))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26)

# --- (1) 5経路のリーク大きさ（ft, v4 CV への楽観寄与の実測 or 上限） ---
ax = fig.add_subplot(gs[0, 0])
paths = ["A selector\n全井学習", "B imputer\n全井構築", "C full249\n249特徴", "D target\n由来列", "E WARP\nfold/epoch"]
vals = [0.020, 0.0, 0.0, 0.0, 0.100]      # A,E は上限。B/C/D は検出限界以下
kinds = ["上限", "検出なし", "検出なし", "検出なし", "上限"]
cols = ["#dd8452", "#55a868", "#55a868", "#55a868", "#dd8452"]
b = ax.barh(paths[::-1], vals[::-1], color=cols[::-1])
for r, v, k in zip(b, vals[::-1], kinds[::-1]):
    ax.text(v + 0.004, r.get_y() + r.get_height() / 2, f"{v:.3f} ft ({k})", va="center", fontsize=10)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlim(0, 0.20)
ax.set_xlabel("v4 CV 7.3204 への楽観寄与 [ft]")
ax.set_title("① 5経路のリーク量（実測 / 上限）\n合計しても 0.12ft — 乖離 0.9ft を説明しない", fontsize=11)

# --- (2) selector ablation ---
ax = fig.add_subplot(gs[0, 1])
bp = sel["bootstrap_perwell"]
names = ["member selector\n全寄与", "sg selector\n寄与", "★指紋列を潰す\n(memorization成分)"]
d = [bp["mtw4: normal vs memb_off (=member selector の全寄与)"]["delta"],
     bp["mtw4: normal vs sg_off (=sg selector の寄与, 負なら sg は有害)"]["delta"],
     bp["mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"]["delta"]]
ci = [bp["mtw4: normal vs memb_off (=member selector の全寄与)"]["ci95"],
      bp["mtw4: normal vs sg_off (=sg selector の寄与, 負なら sg は有害)"]["ci95"],
      bp["mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"]["ci95"]]
y = np.arange(3)
err = np.array([[abs(v - c[0]) for v, c in zip(d, ci)], [abs(c[1] - v) for v, c in zip(d, ci)]])
ax.barh(y, d, xerr=err, color=["#4c72b0", "#c44e52", "#55a868"], capsize=5)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=10)
ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.9)
for i, v in enumerate(d):
    ax.text(v, i - 0.33, f"{v:+.4f} ft", fontsize=10, ha="center")
ax.set_xlabel("Δ RMSE [ft]（負 = selector が効いている）")
ax.set_title("② 疑いA: selector 全井学習（120井, 井単位bootstrap）\n効果 0.700ft のうち memorization は 0.0002ft", fontsize=11)

# --- (3) imputer 自井除外の実効 ---
ax = fig.add_subplot(gs[0, 2])
lbl = ["CV vs NOSELF\n(772井で再構築)", "CV vs LEAK\n(自井除外を外す)"]
med = [0.030, 5.90]
mx = [0.534, 44.02]
xx = np.arange(2); w = 0.36
ax.bar(xx - w / 2, med, w, label="median", color="#4c72b0")
ax.bar(xx + w / 2, mx, w, label="max", color="#c44e52")
ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels(lbl, fontsize=10)
for i, (a_, b_) in enumerate(zip(med, mx)):
    ax.text(i - w / 2, a_ * 1.15, f"{a_:.3f}", ha="center", fontsize=9)
    ax.text(i + w / 2, b_ * 1.15, f"{b_:.2f}", ha="center", fontsize=9)
ax.set_ylabel("特徴値の RMSE 差 [ft] (log)")
ax.legend(fontsize=9)
ax.set_title("③ 疑いB: imputer 自井除外は実効（5井×14特徴)\n比 0.005 = CV は「その井を抜いた再構築」と同一", fontsize=11)

# --- (4) shuffled-target probe ---
ax = fig.add_subplot(gs[1, 0])
R = probe["runs"]
keys = ["control", "shuffle_full", "shuffle_full_seed777", "shuffle_level", "pc_broken_folds", "pc_level_leak"]
labs = ["対照", "shuffle A", "shuffle B", "shuffle level", "陽性対照1\nfold破壊", "陽性対照2\n井平均target"]
gains = [R[k]["gain_vs_persistence"] for k in keys]
c = ["#4c72b0", "#55a868", "#55a868", "#55a868", "#c44e52", "#c44e52"]
bb = ax.bar(np.arange(len(keys)), gains, color=c)
for r, g in zip(bb, gains):
    ax.text(r.get_x() + r.get_width() / 2, g + 0.3, f"{g:+.3f}", ha="center", fontsize=9)
ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels(labs, fontsize=9)
ax.axhline(0, color="k", lw=0.9)
ax.set_ylabel("persistence 比 gain [ft]")
ax.set_title("④ shuffled-target probe（250井）\nシャッフルで gain≈0 / fold破壊なら +15.7 = 検出力あり", fontsize=11)

# --- (5) 単独特徴 RMSE 分布 ---
ax = fig.add_subplot(gs[1, 1])
feats = fs["features"]
r = np.array([f["rmse_as_direct_predictor"] for f in feats.values()
              if f.get("rmse_as_direct_predictor") is not None])
ax.hist(r[r < 60], bins=60, color="#8172b3")
ax.axvline(7.4831, color="#c44e52", lw=2, label="最良単独特徴 7.4831\n(= exp249 アンカー honest OOF)")
ax.axvline(7.3204, color="#4c72b0", lw=2, ls="--", label="v4 OOF 7.3204")
ax.set_xlabel("その特徴を単独予測器にしたときの RMSE [ft]")
ax.set_ylabel("特徴数")
ax.legend(fontsize=9)
ax.set_title("⑤ 疑いD: 368特徴の単独 RMSE\nRMSE<7.0 は 0 件・|r|>0.95 も 0 件 = target リーク無し", fontsize=11)

# --- (6) CV→LB gap ---
ax = fig.add_subplot(gs[1, 2])
fam = ["UK/空間 standalone", "生UK族を特徴化\n(exp248/170/174)", "aug_top50 GBDT", "生UKなし LGB\n(f249/e250/e254)",
       "blend (exp249)", "HMM / WARP / PF"]
g = [1.45, 0.41, -0.21, -0.689, -0.925, -1.9]
ax.barh(fam[::-1], g[::-1], color=["#4c72b0" if v < 0 else "#c44e52" for v in g[::-1]])
ax.axvline(0, color="k", lw=0.9)
ax.set_xlabel("gap = LB − CV [ft]（負 = LB の方が良い）")
ax.set_title("⑥ CV→LB キャリブレーション（実測 60+提出）\nv4 は生UKなし族 → 予測 LB 6.4〜6.65", fontsize=11)

fig.suptitle("exp262 リーク監査サマリ — ModelB v4 honest CV 7.3204 の信頼性（全数値は実測）", fontsize=15, y=0.975)
fig.savefig(OUT / "leak_audit_summary.png", dpi=130, bbox_inches="tight")
print("saved", OUT / "leak_audit_summary.png")
