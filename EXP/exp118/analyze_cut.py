"""
exp118 — typewell の「切り出す深さ」はどう決まるか

問い(ユーザ): 同じ垂直井から異なる深さで切り出して typewell を作るとあるが、切り出す深さは
どう決めているのか。PS 以降がほぼ平坦だから PS 深さ周辺を切り出している?

前提(exp112): group 内で typewell スライスは **下端 tw_max が完全共通**(master 垂直井の底)、
**上端 tw_min のみ可変**。→ 「切り出す深さ」= 各 well のスライス上端 tw_min が何で決まるか。

検証: tw_min / tw_max を well の各 TVT 量(最浅 tvt_min / heel / PS / 最深 tvt_max)と照合し、
どれが規定しているかを残差で判定。図2枚。
"""
import numpy as np, pandas as pd, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
g = pd.read_csv(os.path.join(ROOT, "EDA", "typewell_groups.csv"))
g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"].to_dict()

rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "input", "train", "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in g:
        continue
    d = pd.read_csv(f, usecols=["MD", "TVT", "TVT_input"]).sort_values("MD").reset_index(drop=True)
    kn = d.TVT_input.notna().values
    if kn.sum() == 0 or (~kn).sum() == 0:
        continue
    aidx = np.where(kn)[0][-1]
    ev = d.TVT.values[~kn]
    tw = pd.read_csv(f.replace("horizontal_well", "typewell"), usecols=["TVT"]).dropna()
    rows.append(dict(case=case, grp=g[case],
                     tvt_min=d.TVT.min(), tvt_max=d.TVT.max(),
                     heel_tvt=d.TVT.values[0], toe_tvt=d.TVT.values[-1],
                     ps_tvt=d.TVT.values[aidx], eval_tvt_mean=ev.mean(),
                     tw_min=float(tw.TVT.min()), tw_max=float(tw.TVT.max())))
m = pd.DataFrame(rows)
m.to_csv(os.path.join(HERE, "cut_table.csv"), index=False)

print(f"n={len(m)}")
print("\n=== スライス上端 tw_min(=可変な『切り出す深さ』)の規定子 ===")
for col in ["tvt_min", "heel_tvt", "ps_tvt", "toe_tvt"]:
    r = m.tw_min - m[col]
    print(f"  tw_min − {col:9s}: 残差 mean={r.mean():+7.1f}ft  std={r.std():5.1f}ft  corr={np.corrcoef(m.tw_min,m[col])[0,1]:.3f}")
print("\n=== スライス下端 tw_max(group内共通=master底)===")
gmax = m.groupby("grp").tvt_max.max(); m["grp_tvt_max"] = m.grp.map(gmax)
for col, lab in [("tvt_max", "well最深"), ("grp_tvt_max", "group内最深well")]:
    r = m.tw_max - m[col]
    print(f"  tw_max − {lab:13s}: mean={r.mean():+6.1f}ft  std={r.std():5.1f}ft")
ps_pct = 100 * (m.ps_tvt - m.tw_min) / (m.tw_max - m.tw_min)
print(f"\nPS はスライス上端から {ps_pct.median():.0f}% 位置(0=上端,100=下端)= 中央でなく深部")
print(f"tw_min≤well最浅 を覆う: {100*(m.tw_min<=m.tvt_min+1).mean():.0f}%  /  tw_max≥well最深: {100*(m.tw_max>=m.tvt_max-1).mean():.0f}%")

# ---------------- Fig1: 上端の規定子 ----------------
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
ax = axes[0]
ax.scatter(m.tvt_min, m.tw_min, s=10, alpha=0.5, color="C0")
lim = [m.tvt_min.min() - 50, m.tvt_min.max() + 50]
ax.plot(lim, lim, "k--", lw=1, label="y=x")
ax.set_xlabel("well の最浅 TVT (tvt_min ≈ heel/着地)"); ax.set_ylabel("typewell スライス上端 tw_min")
ax.set_title(f"スライス上端 ≈ well の最浅 TVT\n残差 std={ (m.tw_min-m.tvt_min).std():.0f}ft, corr=0.996(上に約6ft 余白)")
ax.legend()
ax = axes[1]
ax.scatter(m.ps_tvt, m.tw_min, s=10, alpha=0.5, color="C3")
ax.plot(lim, lim, "k--", lw=1, label="y=x")
ax.set_xlabel("PS の TVT"); ax.set_ylabel("typewell スライス上端 tw_min")
ax.set_title(f"PS 深さでは規定されない\n残差 std={(m.tw_min-m.ps_tvt).std():.0f}ft(上端はPSより約720ft 浅い)")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_slice_top.png"), dpi=130)
plt.close(fig)

# ---------------- Fig2: 代表wellのスライス梯子図 ----------------
fig, ax = plt.subplots(figsize=(11, 8))
samp = m.sort_values("tw_min").iloc[::len(m) // 16].head(16).reset_index(drop=True)
for i, r in samp.iterrows():
    ax.plot([r.tw_min, r.tw_max], [i, i], "-", color="C0", lw=6, alpha=0.35,
            solid_capstyle="butt", label="typewell スライス" if i == 0 else None)
    ax.plot([r.tvt_min, r.tvt_max], [i, i], "-", color="C1", lw=2.5,
            label="well TVT 区間" if i == 0 else None)
    ax.scatter(r.heel_tvt, i, s=30, color="green", zorder=5, label="heel(着地)" if i == 0 else None)
    ax.scatter(r.ps_tvt, i, s=40, color="red", marker="v", zorder=5, label="PS" if i == 0 else None)
ax.set_xlabel("TVT (ft) → 深い"); ax.set_ylabel("代表 well(上端でソート)")
ax.set_title("typewell スライスは well の『heel(最浅)→ group共通の底』を覆う\n"
             "上端=well最浅(可変), 下端=master共通底, PS は深部(中央でない)")
ax.legend(loc="lower right", fontsize=9)
ax.invert_yaxis()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_slice_ladder.png"), dpi=130)
plt.close(fig)
print("\nsaved cut_table.csv, fig_slice_top.png, fig_slice_ladder.png")
