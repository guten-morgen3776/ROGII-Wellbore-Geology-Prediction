#!/usr/bin/env python3
"""exp283 STEP5 — 結果図。eval_m2.json / blend_linear.json を読んで描く(監査反映版)。"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/lib/python3.11/"
            "site-packages/japanize_matplotlib/fonts/ipaexg.ttf",
            "/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

E = Path(__file__).resolve().parent
R = json.loads((E / "artifacts" / "eval" / "eval_m2.json").read_text())
L = R["linear"]
agg, pair, boot = R["agg"], R["paired"], R["bootstrap"]
FZ4, FZ5 = L["frozen"]["base4"]["rmse"], L["frozen"]["base4+M2"]["rmse"]
FH4 = L["results"]["base4"]["rmse_foldhonest"]
FH5 = L["results"]["base4+M2"]["rmse_foldhonest"]

fig, ax = plt.subplots(2, 3, figsize=(19.5, 10.5))

# ---------------- (1) variant ラダー ----------------
a = ax[0, 0]
order = [v for v in ["v5na", "v6ctl", "v6mat", "v6arm", "v6full"] if v in agg]
lab = {"v5na": "v5na\n411列\nベースライン", "v6ctl": "v6ctl\n414列\n★対照(修理のみ)",
       "v6mat": "v6mat\n426列\n材料15列", "v6arm": "v6arm\n431列\n★予測値+cross",
       "v6full": "v6full\n481列\n全部"}
col = {"v5na": "#7f7f7f", "v6ctl": "#9467bd", "v6mat": "#ff7f0e", "v6arm": "#d62728",
       "v6full": "#8c564b"}
xs = np.arange(len(order))
mu = [agg[v]["rmse_mean"] for v in order]
sd = [agg[v]["rmse_sd"] or 0 for v in order]
a.bar(xs, mu, yerr=sd, capsize=5, color=[col[v] for v in order])
for i, v in enumerate(order):
    a.plot([i] * len(agg[v]["per_seed"]), agg[v]["per_seed"], "k.", ms=5, zorder=3)
    a.text(i, mu[i] + sd[i] + 0.008, f"{mu[i]:.4f}", ha="center", fontsize=9)
fo = agg.get("v6arm_foldout")
if fo:
    i = order.index("v6arm")
    a.bar([i], [fo["rmse_mean"]], width=0.42, facecolor="none", edgecolor="#d62728",
          hatch="///", lw=1.6, zorder=4)
    a.text(i, fo["rmse_mean"] + 0.004, f"{fo['rmse_mean']:.4f}", ha="center", fontsize=8,
           color="#d62728", zorder=5)
    a.text(i + 0.52, fo["rmse_mean"], "斜線=fold-out M2\n(保守側/leak-free)", fontsize=7,
           color="#d62728", va="center")
a.axhline(FZ5, ls="--", lw=1.4, color="#2ca02c")
a.text(len(order) - .5, FZ5 + .005, f"凍結線形5アーム {FZ5:.4f}", fontsize=8, color="#2ca02c", ha="right")
a.axhline(FH5, ls="-.", lw=1.2, color="#17becf")
a.text(-.45, FH5 + .005, f"fold-honest線形5 {FH5:.4f}", fontsize=8, color="#17becf")
a.set_xticks(xs); a.set_xticklabels([lab[v] for v in order], fontsize=8)
a.set_ylabel("773 honest pooled RMSE (ft)")
a.set_ylim(min(mu) - 0.06, max(max(mu) + max(sd), FH5) + 0.05)
a.set_title("① variant ラダー(seed3本 平均±sd、点=各seed)", fontsize=11)

# ---------------- (2) ★帰属分解 ----------------
a = ax[1, 0] if False else ax[0, 1]
att = R["attribution"]
a.barh([0], [abs(att["dead_col_repair"])], color="#9467bd", label="死列 src_stack_* の修理(M2不使用)")
a.barh([0], [abs(att["m2_net"])], left=[abs(att["dead_col_repair"])], color="#d62728",
       label="★M2 の正味寄与")
a.text(abs(att["dead_col_repair"]) / 2, 0, f"{att['dead_col_repair']:+.4f}\n{att['repair_pct']:.1f}%",
       ha="center", va="center", fontsize=9, color="w")
a.text(abs(att["dead_col_repair"]) + abs(att["m2_net"]) / 2, 0,
       f"{att['m2_net']:+.4f}\n{att['m2_pct']:.1f}%", ha="center", va="center", fontsize=10, color="w")
a.set_yticks([0]); a.set_yticklabels(["v6arm の\n総利得\n−0.2041"], fontsize=9)
a.set_xlabel("|Δ RMSE| (ft)")
a.legend(fontsize=8, loc="lower right")
a.set_title("② ★帰属分解 — 対照実験 v6ctl で切り分け\n"
            "「gain 44% が M2 由来」は誤読(gain は相関列間で恣意配分)", fontsize=11)

# ---------------- (3) paired Δ (森林プロット) ----------------
a = ax[0, 2]
keys = [("v6ctl_vs_v5na", "v6ctl − v5na\n(修理のみ)"), ("v6mat_vs_v5na", "v6mat − v5na\n(材料)"),
        ("v6arm_vs_v6ctl", "★v6arm − v6ctl\n(M2 正味)"), ("v6arm_vs_v5na", "v6arm − v5na\n(合計)"),
        ("v6full_vs_v6arm", "v6full − v6arm"), ("v6arm_foldout_vs_v6arm", "fold-out M2\n(leak-free検算)")]
keys = [(k, t) for k, t in keys if k in pair]
ys = np.arange(len(keys))[::-1]
for (k, t), yy in zip(keys, ys):
    d = pair[k]
    a.plot([d["ci95"][0], d["ci95"][1]], [yy, yy], color="#444", lw=2)
    a.plot(d["delta"], yy, "o", ms=8, color="#d62728" if d["ci95"][1] < 0 else "#1f77b4")
    a.text(d["delta"], yy + 0.22, f"{d['delta']:+.4f}", ha="center", fontsize=8)
a.axvline(0, color="k", lw=1)
a.set_yticks(ys); a.set_yticklabels([t for _, t in keys], fontsize=8)
a.set_xlabel("paired Δ RMSE (ft) — seed3本、bar=95%CI(t, df=2)")
a.set_title("③ paired Δ(seed は variant 間で共有なので対応をとる)", fontsize=11)

# ---------------- (4) 分散成分 & 影響度 ----------------
a = ax[1, 0]
inf = R["influence"]["v6arm_s42_vs_v5na_s42"]
jk = inf["jackknife_drop_topk"]
xs2 = ["全773井", "top1除外", "top5除外", "top10除外", "top20除外"]
vs2 = [inf["pooled_delta"], jk["1"] if "1" in jk else jk[1], jk["5"] if "5" in jk else jk[5],
       jk["10"] if "10" in jk else jk[10], jk["20"] if "20" in jk else jk[20]]
b = a.bar(xs2, vs2, color=["#d62728"] + ["#f4a3a3"] * 4)
for r, v in zip(b, vs2):
    a.text(r.get_x() + r.get_width() / 2, v - 0.006, f"{v:+.4f}", ha="center", fontsize=8, va="top")
a.axhline(0, color="k", lw=1)
a.set_ylabel("Δ RMSE (v6arm − v5na, ft)")
a.tick_params(axis="x", labelsize=8)
a.set_title(f"④ 影響度: pooled Δ は代表値か\n"
            f"改善井 {inf['n_improved']}/773({100*inf['frac_improved']:.1f}%) / "
            f"中央値 {inf['median_well_delta']:+.3f} / SSE減少の top5井={inf['top5_pct_of_reduction']:.0f}%",
            fontsize=10)

# ---------------- (5) 線形の壁 2×2 ----------------
a = ax[1, 1]
xs3 = np.arange(2)
a.bar(xs3 - 0.2, [FZ4, FH4], 0.4, color="#bbb", label="M2 なし(4アーム)")
a.bar(xs3 + 0.2, [FZ5, FH5], 0.4, color="#2ca02c", label="M2 あり(5アーム)")
for i, (v4, v5) in enumerate([(FZ4, FZ5), (FH4, FH5)]):
    a.text(i - 0.2, v4 + .006, f"{v4:.4f}", ha="center", fontsize=8)
    a.text(i + 0.2, v5 + .006, f"{v5:.4f}", ha="center", fontsize=8)
    a.text(i, max(v4, v5) + 0.035, f"M2 の効果 Δ{v5-v4:+.4f}", ha="center", fontsize=9,
           color="#2ca02c", fontweight="bold")
for v, c, s in [("v6arm", "#d62728", "-"), ("v5na", "#7f7f7f", ":")]:
    a.axhline(agg[v]["rmse_mean"], ls=s, color=c, lw=1.4)
    a.text(1.45, agg[v]["rmse_mean"] + .006, f"GBDT {v} {agg[v]['rmse_mean']:.4f}",
           fontsize=8, color=c, ha="right")
a.set_xticks(xs3); a.set_xticklabels(["凍結重み\n(全773で最適化=線形に有利)",
                                      "fold-honest\n(fold毎に再fit=線形に不利)"], fontsize=8)
a.set_ylabel("773 pooled RMSE (ft)"); a.legend(fontsize=8, loc="upper left")
a.set_ylim(6.50, 6.99)
a.set_title("⑤ 線形の壁は1本に固定しない(★どちらでも v6arm は勝つ)", fontsize=11)

# ---------------- (6) 層別: ドナー距離 ----------------
a = ax[1, 2]
st = R.get("strat", {})
w = 0.26
for i, (v, c) in enumerate([("v6ctl", "#9467bd"), ("v6mat", "#ff7f0e"), ("v6arm", "#d62728")]):
    if v not in st:
        continue
    dd = st[v]["donor_dist"]
    x = np.arange(len(dd)) + (i - 1) * w
    a.bar(x, [d["delta"] for d in dd], w, color=c, label=v)
    if v == "v6arm":
        for xx, d in zip(x, dd):
            a.plot([xx, xx], d["ci95"], color="#333", lw=1.2)
dd0 = st.get("v6arm", st.get("v6mat", {"donor_dist": []}))["donor_dist"]
a.set_xticks(np.arange(len(dd0)))
a.set_xticklabels([f"{int(d['lo'])}-{int(d['hi']) if d['hi'] else 9999}\n({d['n_wells']}井)"
                   for d in dd0], fontsize=7)
a.axhline(0, color="k", lw=1)
a.set_xlabel("M2 のドナー距離 (ft) / n は寄与した井数")
a.set_ylabel("Δ RMSE vs v5na (ft)")
a.legend(fontsize=8)
a.set_title("⑥ 層別: 利得は★遠ドナーほど大きい(事前予測 P6 と逆符号)\n"
            "bar=v6arm の井クラスタ bootstrap 95%CI", fontsize=10)

fig.suptitle(
    f"exp283 — exp233 M2 を exp276 geo_v5na に組み込む(773 honest CV, geo_kmeans fold, seed3本)  "
    f"★最良 v6arm {agg['v6arm']['rmse_mean']:.4f} "
    f"(v5na {agg['v5na']['rmse_mean']:.4f} 比 {pair['v6arm_vs_v5na']['delta']:+.4f} / "
    f"うち M2 正味 {pair['v6arm_vs_v6ctl']['delta']:+.4f})", fontsize=13)
fig.tight_layout()
p = E / "exp283_results.png"
fig.savefig(p, dpi=120)
print(f"[plot] {p}")
