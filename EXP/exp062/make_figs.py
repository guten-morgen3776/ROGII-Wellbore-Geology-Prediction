"""
exp062 — PF の強さの秘訣を裏づける図(既存キャッシュから生成, 新規実験なし)

材料:
  - EXP/exp012/diagnostics_s128_full.csv  (773井, 128-seed PF, leak-free, per-well 観測量+SSE)
  - EXP/exp023/exp023_cv_results.csv       (773井, selector-PF / scale変種 / persistence の per-well SSE)

出力: fig1_pf_vs_pers.png / fig2_seedstd.png / fig3_selector_tail.png / fig4_hierarchy.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.join(HERE, "..", "exp012", "diagnostics_s128_full.csv")
SEL = os.path.join(HERE, "..", "exp023", "exp023_cv_results.csv")

d = pd.read_csv(DIAG)
s = pd.read_csv(SEL)


def pooled(sse_col, n_col, df):
    return np.sqrt(df[sse_col].sum() / df[n_col].sum())


# ---------------------------------------------------------------------------
# fig1: PF(128seed) vs persistence, per-well RMSE 散布
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 6.0))
win = d["rmse_pf"] < d["rmse_pers"]
ax.scatter(d.loc[win, "rmse_pers"], d.loc[win, "rmse_pf"], s=10, c="#2c7fb8",
           alpha=0.5, label=f"PFが勝ち ({win.mean()*100:.0f}%)")
ax.scatter(d.loc[~win, "rmse_pers"], d.loc[~win, "rmse_pf"], s=10, c="#d95f0e",
           alpha=0.5, label=f"persistenceが勝ち ({(~win).mean()*100:.0f}%)")
lim = 60
ax.plot([0, lim], [0, lim], "k--", lw=1, label="同点")
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel("persistence(横引き)の per-well RMSE [ft]")
ax.set_ylabel("PF 128-seed の per-well RMSE [ft]")
p_pf = pooled("sse_pf", "n", d)
p_pe = pooled("sse_pers", "n", d)
ax.set_title(f"PF は持続予測を{win.mean()*100:.0f}%の井で上回る\n"
             f"(pooled: PF {p_pf:.2f} ft vs persistence {p_pe:.2f} ft)")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig1_pf_vs_pers.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# fig2: seed_std(多シードでしか得られない信頼度) vs PF誤差
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 5.2))
sc = ax.scatter(d["seed_std_max"], d["rmse_pf"], s=12, c=d["dev_mean"],
                cmap="viridis", alpha=0.7)
rho = d[["seed_std_max", "rmse_pf"]].corr(method="spearman").iloc[0, 1]
ax.set_xlabel("seed_std_max(128シード間の自己不一致)[ft]")
ax.set_ylabel("PF の per-well RMSE [ft]")
ax.set_title(f"多シードPFだけが出せる『自己不一致 seed_std』が誤差の唯一の有効信号\n"
             f"Spearman ρ(seed_std_max, rmse_pf) = {rho:+.2f}")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("評価帯で実際に動いた量 dev_mean [ft]")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_seedstd.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# fig3: selector が「攻めPF」の壊滅テールを刈る(累積SSE寄与)
# ---------------------------------------------------------------------------
# 各手法の per-well SSE を降順に並べ、累積寄与を描く
methods = {
    "selector(本番エンジン)": "sse_selector",
    "pf_scale_3(最攻)": "sse_pf_scale_3",
    "pf_scale_12(最保守)": "sse_pf_scale_12",
    "persistence": "sse_pers",
}
colors = {"selector(本番エンジン)": "#1a9850", "pf_scale_3(最攻)": "#d73027",
          "pf_scale_12(最保守)": "#4575b4", "persistence": "#999999"}
fig, ax = plt.subplots(figsize=(7.0, 5.2))
for name, col in methods.items():
    sse_sorted = np.sort(s[col].values)[::-1]
    cum = np.cumsum(sse_sorted) / s[col].sum()
    pr = np.sqrt(s[col].sum() / s["n_eval"].sum())
    ax.plot(np.arange(1, len(cum) + 1), cum, lw=1.8, color=colors[name],
            label=f"{name}  (pooled {pr:.2f})")
ax.set_xlim(0, 80)
ax.set_xlabel("誤差の大きい井 上位N(降順)")
ax.set_ylabel("全SSEに占める累積寄与")
ax.set_title("selector は『攻めPF(scale_3)』の壊滅テールを刈る\n"
             "= 勝ち井を増やすのでなく大負けを保険(persistence hold)で抑える")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_selector_tail.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# fig4: 手法の階層(pooled RMSE, leak-free 773)
# ---------------------------------------------------------------------------
bars = [
    ("flat persistence", pooled("sse_pers", "n", d), "#999999"),
    ("pf_scale_3 (最攻・単一scale)", pooled("sse_pf_scale_3", "n_eval", s), "#d73027"),
    ("pf_mean (均等平均)", pooled("sse_pf_mean", "n_eval", s), "#fc8d59"),
    ("PF 128-seed 尤度加重", pooled("sse_pf", "n", d), "#fee08b"),
    ("pf_scale_8 (NB既定)", pooled("sse_pf_scale_8", "n_eval", s), "#d9ef8b"),
    ("selector-PF", pooled("sse_selector", "n_eval", s), "#1a9850"),
]
# 参考: stack の honest CV(docから既知の固定値)
ref = [("offset-UK + selPF stack (exp034)", 8.618, "#5e3c99"),
       ("cloud-plane stack (exp007)", 9.975, "#8073ac")]
labels = [b[0] for b in bars] + [r[0] for r in ref]
vals = [b[1] for b in bars] + [r[1] for r in ref]
cols = [b[2] for b in bars] + [r[2] for r in ref]
order = np.argsort(vals)[::-1]
labels = [labels[i] for i in order]
vals = [vals[i] for i in order]
cols = [cols[i] for i in order]
fig, ax = plt.subplots(figsize=(8.4, 5.0))
y = np.arange(len(labels))
ax.barh(y, vals, color=cols)
for yi, v in zip(y, vals):
    ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("leak-free 773井 pooled RMSE [ft](低いほど良い)")
ax.set_title("PF系の立ち位置: persistence は確実に超えるが、honest CV では stack に届かない\n"
             "(PFの『強さ』は ①持続超え ②standalone本番エンジン ③LB favorable-draw の3層)")
ax.set_xlim(0, 17)
ax.invert_yaxis()
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig4_hierarchy.png"), dpi=130)
plt.close(fig)

print("pooled persistence :", round(p_pe, 4))
print("pooled PF 128seed  :", round(p_pf, 4))
print("pooled selector    :", round(pooled('sse_selector', 'n_eval', s), 4))
print("pooled pf_scale_3  :", round(pooled('sse_pf_scale_3', 'n_eval', s), 4))
print("pooled pf_scale_12 :", round(pooled('sse_pf_scale_12', 'n_eval', s), 4))
print("PF win rate        :", round(win.mean(), 4))
print("seed_std rho       :", round(rho, 4))
print("figs written to", HERE)
