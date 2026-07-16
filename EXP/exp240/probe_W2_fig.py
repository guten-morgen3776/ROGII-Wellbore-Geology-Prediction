"""exp240 W2 図: (a) GR駆動 vs dEGFDL(無相関=surface仮説REFUTED) (b) GR駆動 vs 絶対レベル(無相関)
(c) 幾何駆動 vs -dZ(正相関) (d) leave-one-out RMSE(GR=精度の主源+4.10ft) (e) 何をtrack/しないか
(f) 代表井の時系列。"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2
plt = P2.PL.setup_jp_font()

pool = np.load(os.path.join(HERE, "_W2_pooled.npz"), allow_pickle=True)
rep = np.load(os.path.join(HERE, "_W2_rep.npz"), allow_pickle=True)
c2 = json.load(open(os.path.join(HERE, "res_W2c.json")))
cB = json.load(open(os.path.join(HERE, "res_W2b.json")))
cache = np.load(os.path.join(HERE, "_W2_cache.npz"), allow_pickle=True)

rng = np.random.default_rng(0)
def sub(a, n=8000):
    idx = rng.choice(len(a), size=min(n, len(a)), replace=False)
    return a[idx]


def scatter(ax, x, y, xl, yl, title, color="#2b6cb0"):
    idx = rng.choice(len(x), size=min(8000, len(x)), replace=False)
    xx = x[idx]; yy = y[idx]
    ax.scatter(xx, yy, s=3, alpha=0.15, color=color, edgecolors="none")
    m = np.isfinite(xx) & np.isfinite(yy)
    r = np.corrcoef(xx[m], yy[m])[0, 1]
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f"{title}\npooled r = {r:.3f}")
    ax.axhline(0, color="k", lw=0.5, alpha=0.3); ax.axvline(0, color="k", lw=0.5, alpha=0.3)


fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# (a) GR駆動 vs dEGFDL  -> ~0 (REFUTED)
scatter(axes[0, 0], pool["ig_gr"], pool["dEGFDL"],
        "GR駆動増分 ig_gr (ft/step)", "地層面変化 dEGFDL=dTVT+dZ (ft/step)",
        "(a) GR駆動 vs 地層面dEGFDL【surface仮説=棄却】", color="#c0392b")
# (b) GR駆動 vs 絶対レベル -> ~0
scatter(axes[0, 1], pool["ig_gr_all"], pool["delta"],
        "GR駆動増分 ig_gr (ft/step)", "予測TVT絶対レベル delta=cumsum(inc) (ft)",
        "(b) GR駆動 vs 絶対レベル【対照:無相関】", color="#7f8c8d")
# (c) 幾何駆動 vs -dZ -> 正
scatter(axes[0, 2], pool["ig_geom"], pool["negdZ"],
        "幾何駆動増分 ig_geom (ft/step)", "-dZ = -diff(z_rel) (ft/step)",
        "(c) 幾何駆動 vs -dZ【幾何=縦運動項】", color="#27ae60")

# (d) leave-one-out RMSE bar
ax = axes[1, 0]
rm = c2["rmse"]
labels = ["flat\n15.91", "baseline\nのみ", "+幾何\nのみ", "+GR\nのみ", "幾何+GR", "full\n(+tw)"]
vals = [rm["flat"], rm["baseline_only"], rm["geom_only"], rm["gr_only"],
        rm["geom_plus_gr"], rm["full"]]
colors = ["#95a5a6", "#bdc3c7", "#82c785", "#e07b6a", "#5b9bd5", "#2b6cb0"]
bars = ax.bar(range(len(vals)), vals, color=colors)
ax.axhline(rm["flat"], color="k", ls="--", lw=0.8, alpha=0.5)
ax.axhline(rm["full"], color="#2b6cb0", ls=":", lw=0.8, alpha=0.6)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("pooled RMSE (ft)"); ax.set_ylim(10.5, 17.5)
ax.set_title(f"(d) 成分積み上げ RMSE\nGR除去で {rm['no_gr']:.2f}(≈flat)→GR限界価値+{c2['marginal_value_ft']['gr']:.2f}ft=最大源")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8)

# (e) 何をtrack/しないか: per-well corr 分布
ax = axes[1, 1]
data = [
    ("GR駆動\nvs dEGFDL", pool["pw_ig_gr_dEGFDL"], "#c0392b"),
    ("GR駆動\nvs レベル", pool["pw_ig_gr_level"], "#7f8c8d"),
    ("GR駆動\nvs -dZ", cache and None, None),
]
# rebuild per-well corr for ig_gr vs -dZ, ig_gr vs dTVT, combined vs dTVT from res_W2b (summaries) + cache quick
# use stored arrays where available; else use summary means as points
ns = cache["n"]; off = np.concatenate([[0], np.cumsum(ns)])
def slc(k, i): return cache[k][off[i]:off[i+1]].astype(np.float64)
def pw(getA, getB, drop0=True):
    out = []
    for i in range(len(ns)):
        a = getA(i); b = getB(i)
        if drop0: a = a[1:]; b = b[1:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            out.append(np.nan); continue
        out.append(np.corrcoef(a[m], b[m])[0, 1])
    return np.array(out)
c_gr_dz = pw(lambda i: slc("ig_gr", i), lambda i: slc("negdZ", i))
c_geom_dz = pool["pw_ig_geom_negdZ"]
c_gr_dtvt = pw(lambda i: slc("ig_gr", i), lambda i: slc("dTVT_true", i))
c_both_dtvt = pw(lambda i: slc("ig_gr", i) + slc("ig_geom", i), lambda i: slc("dTVT_true", i))
box_data = [pool["pw_ig_gr_dEGFDL"], pool["pw_ig_gr_level"], c_gr_dz,
            c_geom_dz, c_gr_dtvt, c_both_dtvt]
box_data = [d[np.isfinite(d)] for d in box_data]
box_lab = ["GR駆動\nvs dEGFDL\n(surface)", "GR駆動\nvs レベル\n(対照)", "GR駆動\nvs -dZ\n(幾何方向)",
           "幾何駆動\nvs -dZ", "GR駆動\nvs dTVT", "GR+幾何\nvs dTVT"]
bp = ax.boxplot(box_data, labels=box_lab, showfliers=False, patch_artist=True)
for patch, col in zip(bp["boxes"], ["#c0392b", "#7f8c8d", "#e67e22", "#27ae60", "#8e44ad", "#2b6cb0"]):
    patch.set_facecolor(col); patch.set_alpha(0.55)
ax.axhline(0, color="k", lw=0.7, alpha=0.5)
ax.set_ylabel("per-well Pearson r"); ax.tick_params(axis="x", labelsize=7.5)
ax.set_title("(e) GR駆動が『追う/追わない』もの\nlevel=0, dEGFDL=0(surface棄却); -dZ・dTVT=正")

# (f) 代表井 時系列: GR駆動増分 と dEGFDL(無関係) / -dZ, dTVT
ax = axes[1, 2]
tags = list(rep["tags"])
tag = "median" if "median" in tags else tags[0]
ig_gr = rep[f"{tag}_ig_gr"].astype(float); deg = rep[f"{tag}_dEGFDL"].astype(float)
ig_geom = rep[f"{tag}_ig_geom"].astype(float); ndz = rep[f"{tag}_negdZ"].astype(float)
s = slice(0, min(600, len(ig_gr)))
t = np.arange(len(ig_gr))[s]
ax.plot(t, ig_gr[s] / (np.std(ig_gr) + 1e-9), color="#c0392b", lw=1.0, label="GR駆動 ig_gr (z)")
ax.plot(t, ndz[s] / (np.std(ndz) + 1e-9), color="#27ae60", lw=0.9, alpha=0.8, label="-dZ (z)")
ax.plot(t, deg[s] / (np.std(deg) + 1e-9), color="#7f8c8d", lw=0.7, alpha=0.6, label="dEGFDL (z)")
wid = str(rep[f"{tag}_wid"])
ax.set_xlabel("step"); ax.set_ylabel("z-score")
ax.set_title(f"(f) 代表井 {wid}: GR駆動は -dZ に沿い dEGFDL には沿わない")
ax.legend(fontsize=8)

plt.tight_layout()
outp = os.path.join(HERE, "figs", "W2_gr_physical_content.png")
plt.savefig(outp, dpi=130, bbox_inches="tight")
print("saved", outp)

# second fig: dTVT R2 uplift + per-well GR gain distribution
fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.6))
r2g = cB["dTVT_R2_geom_only"]["mean"]; r2b = cB["dTVT_R2_geom_plus_gr"]["mean"]
ax2[0].bar([0, 1], [r2g, r2b], color=["#82c785", "#2b6cb0"], width=0.6)
ax2[0].set_xticks([0, 1]); ax2[0].set_xticklabels(["幾何のみ", "幾何+GR"])
ax2[0].set_ylabel("per-well 平均 R²(dTVT_true)")
ax2[0].set_title(f"dTVT分散の説明率: 幾何{r2g:.3f}→幾何+GR{r2b:.3f}\nGR上乗せ +{r2b-r2g:.3f}(=交互作用)")
for i, v in enumerate([r2g, r2b]):
    ax2[0].text(i, v + 0.004, f"{v:.3f}", ha="center")
c2c = np.load(os.path.join(HERE, "_W2c.npz"), allow_pickle=True)
g = c2c["per_gr_gain"]
ax2[1].hist(np.clip(g, -8, 20), bins=60, color="#e07b6a", alpha=0.8)
ax2[1].axvline(0, color="k", lw=0.8)
ax2[1].axvline(np.median(g), color="#2b6cb0", ls="--", label=f"中央値 +{np.median(g):.2f}ft")
ax2[1].set_xlabel("GR駆動の井別価値 = RMSE(GR除去) - RMSE(full) (ft)")
ax2[1].set_ylabel("井数")
ax2[1].set_title(f"(井別)GR価値: {100*np.mean(g>0):.0f}%の井で改善だが尾で逆効果\nmean +{np.mean(g):.2f} / q10 {np.percentile(g,10):.2f} / q90 +{np.percentile(g,90):.2f}")
ax2[1].legend()
plt.tight_layout()
outp2 = os.path.join(HERE, "figs", "W2_dtvt_uplift_and_gain.png")
plt.savefig(outp2, dpi=130, bbox_inches="tight")
print("saved", outp2)
