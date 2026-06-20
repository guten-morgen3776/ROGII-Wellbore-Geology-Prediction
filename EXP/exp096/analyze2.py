"""
exp096 追補 — workflow が出した「発散の集中」「易しい井でPFが改悪」「honest GRはnull」を
main-loop が独立再現 + 図化。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp096/analyze2.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP" / "exp096"
df = pd.read_csv(OUT / "well_metrics.csv")
df["sse"] = df.pf_rmse ** 2 * df.n_eval

# ---- 発散の集中 + 除外したときの pooled PF
def pooled(mask):
    return float(np.sqrt((df.loc[mask, "sse"].sum()) / df.loc[mask, "n_eval"].sum()))
tot_sse = df.sse.sum()
div_any = df.frac_seed_div > 0
div_hi = df.frac_seed_div > 0.5
print("=== 発散の集中(workflow再現) ===")
print(f"  div>0 井: {div_any.sum()} ({100*div_any.mean():.1f}%), SSE占有 {100*df.loc[div_any,'sse'].sum()/tot_sse:.1f}%")
print(f"  div>0.5井: {div_hi.sum()} ({100*div_hi.mean():.1f}%), SSE占有 {100*df.loc[div_hi,'sse'].sum()/tot_sse:.1f}%")
print(f"  pooled PF 全体={pooled(df.index>=0):.4f}  / div<=0.25除外={pooled(df.frac_seed_div<=0.25):.4f}")

# ---- honest vs oracle GR(workflow再現)
print("\n=== GR指標: honest(gs/欠損)はnull, oracleのみ相関 ===")
for p in ["gr_match_oracle", "gs", "gr_nan_frac_ev"]:
    print(f"  ρ(pf,{p:16s})={stats.spearmanr(df[p],df.pf_rmse).statistic:+.3f}")
# 易しい井でPFが改悪
df["pq"] = pd.qcut(df.persist_rmse, 5, labels=[1, 2, 3, 4, 5])
print("\n=== persist五分位ごとの pf_minus_pers(易しい井でPFが改悪?) ===")
g = df.groupby("pq", observed=True)
for q in [1, 2, 3, 4, 5]:
    s = df[df.pq == q]
    print(f"  P{q}: pf_minus_pers mean={s.pf_minus_pers.mean():+.2f}  %worse={100*(s.pf_minus_pers>0).mean():.0f}%  "
          f"pf={s.pf_rmse.mean():.2f} vs persist={s.persist_rmse.mean():.2f}")

# ============ fig5: 発散の集中(SSEローレンツ) ============
order = df.sort_values("frac_seed_div", ascending=False).reset_index(drop=True)
cum_sse = np.cumsum(order.sse) / tot_sse
frac_wells = (np.arange(len(order)) + 1) / len(order)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axs[0]
ax.plot(frac_wells * 100, cum_sse * 100, color="#c0504d", lw=2.4)
ax.axhline(56.7, color="gray", ls="--", lw=1)
n_divany = int(div_any.sum())
ax.axvline(100 * n_divany / len(df), color="#795548", ls="--", lw=1)
ax.text(100 * n_divany / len(df) + 1, 30, f"発散井(div>0)\n上位{100*n_divany/len(df):.0f}% が\nSSEの{100*df.loc[div_any,'sse'].sum()/tot_sse:.0f}%", fontsize=10)
ax.set_xlabel("井(frac_seed_div 降順)累積 %")
ax.set_ylabel("累積 SSE %")
ax.set_title("⑤ PF誤差は発散井に集中(ローレンツ)", fontweight="bold")
ax.grid(alpha=0.25)
ax = axs[1]
vals = [pooled(df.index >= 0), pooled(df.frac_seed_div <= 0.25), pooled(df.frac_seed_div == 0)]
labels = ["全773井", "div≤0.25\n除外", "div=0\nのみ"]
bars = ax.bar(labels, vals, color=["#c0504d", "#ff9800", "#4caf50"], alpha=0.9)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
ax.axhline(15.91, color="gray", ls="--", lw=1); ax.text(2.4, 15.91, "flat 15.91", ha="right", va="bottom", fontsize=9)
ax.set_ylabel("pooled PF RMSE [ft]")
ax.set_title("発散井を除くと PF は 11.17→8.64", fontweight="bold")
ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig5_divergence_concentration.png", dpi=140); plt.close(fig)

# ============ fig6: 易しい井でPFが改悪 ============
fig, ax = plt.subplots(figsize=(8.4, 5.2))
means = [df[df.pq == q].pf_minus_pers.mean() for q in [1, 2, 3, 4, 5]]
pw = [100 * (df[df.pq == q].pf_minus_pers > 0).mean() for q in [1, 2, 3, 4, 5]]
cols = ["#c0504d" if m > 0 else "#4caf50" for m in means]
bars = ax.bar([f"P{q}" for q in [1, 2, 3, 4, 5]], means, color=cols, alpha=0.9)
for b, m, w in zip(bars, means, pw):
    ax.text(b.get_x() + b.get_width() / 2, m, f"{m:+.1f}\n({w:.0f}%悪)", ha="center",
            va="bottom" if m > 0 else "top", fontweight="bold", fontsize=9)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("persist_rmse 五分位(P1=易 ... P5=難)")
ax.set_ylabel("pf_minus_pers 平均 [ft]  (>0=PFが改悪)")
ax.set_title("⑥ PFは易しい井で改悪・難しい井で大改善\n(第4の失敗モード=過剰移動)", fontweight="bold")
ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig6_easywell_harm.png", dpi=140); plt.close(fig)
print("\nsaved fig5, fig6")
