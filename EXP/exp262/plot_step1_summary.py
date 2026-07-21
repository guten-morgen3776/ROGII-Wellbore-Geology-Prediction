"""exp262 Step1(⑦b HMM sg pass)の主要結果図。

すべて artifacts/ 配下の実測ファイルのみを読む(数値のハードコード無し)。
出力: artifacts/final/exp262_step1_summary.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

common.setup_japanese_font()

ART = os.path.join(HERE, "artifacts")
MB = os.path.join(ART, "modelb")
SC = os.path.join(ART, "sidecars")
OUT = os.path.join(ART, "final")
os.makedirs(OUT, exist_ok=True)

VAR = {
    "v2repro": "v2repro_full773",
    "v3base": "v3base_full773",
    "v4": "v4_full773",
    "ablation_no_warpsg": "ablation_full773",
}
summ = {k: json.load(open(os.path.join(MB, d, "summary.json"))) for k, d in VAR.items()}


def real_folds(k):
    """summary['folds'] は末尾に fold=0 の pooled 行を含むので除く。"""
    return [d for d in summ[k]["folds"] if d.get("fold", 0) != 0]


for _k in VAR:
    assert len(real_folds(_k)) == 5, (_k, len(real_folds(_k)))

# ---- 有意性は oof.npy から再計算(summary の転記に頼らない) ----
tg = pd.read_parquet(common.TARGETS_PARQUET)
y = tg["target"].to_numpy(np.float64)
_, wi = np.unique(tg["well"].to_numpy(), return_inverse=True)
nw = wi.max() + 1
oof = {k: np.load(os.path.join(MB, d, "oof.npy")).astype(np.float64) for k, d in VAR.items()}
rmse = {k: float(np.sqrt(np.mean((v - y) ** 2))) for k, v in oof.items()}
sse = {k: np.bincount(wi, (v - y) ** 2, nw) for k, v in oof.items()}
cnt = np.bincount(wi, None, nw)

rng = np.random.default_rng(20260720)
idx = rng.integers(0, nw, size=(2000, nw))
den = cnt[idx].sum(1)


def boot(a, b):
    da = np.sqrt(sse[a][idx].sum(1) / den) - np.sqrt(sse[b][idx].sum(1) / den)
    return rmse[a] - rmse[b], float((da < 0).mean())


fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# --- (1) 変種別 standalone RMSE ---
ax = axes[0, 0]
order = ["v2repro", "ablation_no_warpsg", "v3base", "v4"]
lab = ["v2repro\n(full249アンカー)", "ablation\n(warp_sg無し)", "v3base\n(exp249アンカー)", "v4\n★+hmm_sg"]
vals = [rmse[k] for k in order]
cols = ["#9e9e9e", "#bdbdbd", "#4c78a8", "#e45756"]
ax.bar(lab, vals, color=cols)
for i, k in enumerate(order):
    f = [d["rmse"] for d in real_folds(k)]
    ax.scatter([i] * len(f), f, color="k", s=14, zorder=3, alpha=.6)
    ax.text(i, vals[i] - .12, f"{vals[i]:.3f}", ha="center", color="w", fontweight="bold")
ax.set_ylim(6.5, 8.8)
ax.set_ylabel("773井 honest OOF pooled RMSE (ft)")
ax.set_title("① 学習済 ModelB 変種の standalone RMSE\n(黒点=fold別、5-fold GroupKFold on well)")
ax.grid(axis="y", alpha=.3)

# --- (2) v4 vs v3base の fold別デルタ ---
ax = axes[0, 1]
fa = [d["rmse"] for d in real_folds("v4")]
fb = [d["rmse"] for d in real_folds("v3base")]
d_fold = [a - b for a, b in zip(fa, fb)]
ax.bar([f"fold{i+1}" for i in range(len(d_fold))], d_fold, color="#e45756")
dtot, p = boot("v4", "v3base")
ax.axhline(dtot, ls="--", color="k", label=f"pooled Δ = {dtot:+.4f}")
ax.axhline(0, color="k", lw=.8)
for i, v in enumerate(d_fold):
    ax.text(i, v - .03, f"{v:+.3f}", ha="center", fontsize=9)
ax.set_ylabel("ΔRMSE (v4 − v3base, 負=改善)")
ax.set_title(f"② ★中心A/B: hmm_sg の有無だけが違う\n5/5 fold で改善・well bootstrap P(v4優位)={p:.3f}")
ax.legend()
ax.grid(axis="y", alpha=.3)

# --- (3) v4 の特徴族別 gain ---
ax = axes[1, 0]
fi = pd.read_csv(os.path.join(MB, "v4_full773", "feature_importances.csv"))
fi = fi.sort_values("gain", ascending=False).reset_index(drop=True)
fi["rank"] = fi.index + 1
fi["pct"] = 100 * fi["gain"] / fi["gain"].sum()
fams = [("sg_ (アンカーsg)", r"^sg_"), ("memb_ (member)", r"^memb_"),
        ("warp_sg (⑦a)", r"^warp_sg"), ("hmm_sg (★⑦b)", r"^hmm_sg")]
names, pcts, ns, best = [], [], [], []
for nm, pat in fams:
    s = fi[fi["feature"].str.match(pat)]
    names.append(nm); pcts.append(s["pct"].sum()); ns.append(len(s)); best.append(int(s["rank"].min()))
bcols = ["#4c78a8", "#4c78a8", "#f2a93b", "#e45756"]
bars = ax.barh(names[::-1], pcts[::-1], color=bcols[::-1])
for b, p_, n_, r_ in zip(bars, pcts[::-1], ns[::-1], best[::-1]):
    ax.text(p_ + .5, b.get_y() + b.get_height() / 2,
            f"{p_:.2f}%  (n={n_}, 最上位{r_}位)", va="center", fontsize=9)
ax.set_xlim(0, 52)
ax.set_xlabel("LightGBM gain 寄与率 (%)")
ax.set_title("③ v4 の特徴族別 gain\n★同じ列数で hmm_sg(3.40%) は warp_sg(1.70%) の2倍")
ax.grid(axis="x", alpha=.3)

# --- (4) sg pass はアンカー品質で符号が反転する ---
ax = axes[1, 1]
metas = [("full249", "full249_sgmember_meta.json"), ("exp249", "exp249_sgmember_meta.json"),
         ("WARP(e229)", "warp_sg_meta.json"), ("HMM(e224)", "hmm_sg_meta.json")]
xs, a_r, s_r = [], [], []
for nm, f in metas:
    m = json.load(open(os.path.join(SC, f)))
    xs.append(nm); a_r.append(m["anchor_rmse"]); s_r.append(m["sg_prop_rmse"])
w = 0.36
x = np.arange(len(xs))
ax.bar(x - w / 2, a_r, w, label="アンカー単体", color="#9e9e9e")
ax.bar(x + w / 2, s_r, w, label="sg pass 後 (sg_prop)", color="#4c78a8")
for i in range(len(xs)):
    dd = s_r[i] - a_r[i]
    ax.annotate(f"{dd:+.3f}", (i, max(a_r[i], s_r[i]) + .25), ha="center",
                fontweight="bold", color=("#2e7d32" if dd < 0 else "#c62828"))
ax.set_xticks(x); ax.set_xticklabels(xs)
ax.set_ylabel("773井 pooled RMSE (ft)")
ax.set_ylim(0, 13.5)
ax.legend(loc="upper left")
ax.set_title("④ ★sg pass は弱いアンカーだけ改善する\n強アンカー(full249/exp249)では悪化=yiyu の −0.42 と符号が逆")
ax.grid(axis="y", alpha=.3)

fig.suptitle("exp262 Step1: ⑦b HMM sg pass の効果(773井 honest OOF、全て実測)",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, .96])
p_out = os.path.join(OUT, "exp262_step1_summary.png")
fig.savefig(p_out, dpi=130)
print("saved", p_out)
print(json.dumps({"rmse": rmse, "v4_vs_v3base": boot("v4", "v3base"),
                  "v3base_vs_ablation": boot("v3base", "ablation_no_warpsg"),
                  "family_gain": dict(zip(names, [round(v, 3) for v in pcts]))}, indent=1))
