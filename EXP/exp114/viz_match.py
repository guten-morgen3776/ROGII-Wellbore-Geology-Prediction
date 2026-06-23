"""
exp114 / viz_match.py
マッチ度の可視化 + 最悪ケース(mislink候補)の抽出。
  Fig1: corr 分布(疑惑 vs 非疑惑)+ resid_std 分布
  Fig2: 疑惑坑道の corr_assigned vs corr_nearest 散布(対角線上=割当の方が良い)
  Fig3: 代表的な深逸脱坑道の GR-TVT 重ね描き(坑道 vs 割当typewell vs 最近傍typewell)
  worst-link: corr_assigned 低 かつ 他group が大幅に上回る坑道 = 真の mislink 候補
"""
import numpy as np, pandas as pd, os, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
res = pd.read_csv(os.path.join(HERE, "match_results.csv"))
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
GROUPS = sorted(master.grp.unique())
with open(os.path.join(HERE, "profiles.pkl"), "rb") as fh:
    well_prof, grp_prof = pickle.load(fh)

sus = res.suspect.values
nonsus = ~sus

# ---- Fig1: corr & resid 分布 ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.hist(res.loc[nonsus, "corr_assigned"].dropna(), bins=np.linspace(0, 1, 40), density=True,
        alpha=0.6, color="C0", label=f"非疑惑 (median {res.loc[nonsus,'corr_assigned'].median():.3f})")
ax.hist(res.loc[sus, "corr_assigned"].dropna(), bins=np.linspace(0, 1, 40), density=True,
        alpha=0.55, color="C3", label=f"逸脱疑惑 (median {res.loc[sus,'corr_assigned'].median():.3f})")
ax.set_xlabel("割当 typewell との GR-TVT corr(挙動一致)"); ax.set_ylabel("密度")
u, p = mannwhitneyu(res.loc[nonsus, "corr_assigned"].dropna(), res.loc[sus, "corr_assigned"].dropna())
ax.set_title(f"割当 typewell とのマッチ(corr): 疑惑 ≈ 非疑惑\nMann-Whitney p={p:.3f}(分布ほぼ同じ=逸脱坑道も良マッチ)")
ax.legend()
ax = axes[1]
ax.hist(res.loc[nonsus, "resid_std"].dropna(), bins=np.linspace(0, 40, 40), density=True,
        alpha=0.6, color="C0", label="非疑惑")
ax.hist(res.loc[sus, "resid_std"].dropna(), bins=np.linspace(0, 40, 40), density=True,
        alpha=0.55, color="C3", label="逸脱疑惑")
ax.set_xlabel("同TVTでの GR 残差 std (API) — ズレ量"); ax.set_ylabel("密度")
ax.set_title(f"同TVTでの GR ズレ量: 非疑惑 {res.loc[nonsus,'resid_std'].median():.1f} "
             f"vs 疑惑 {res.loc[sus,'resid_std'].median():.1f} API(僅差)")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_match_dist.png"), dpi=130)
plt.close(fig)

# ---- Fig2: corr_assigned vs corr_nearest(疑惑のみ)----
fig, ax = plt.subplots(figsize=(8, 7.5))
s = res[sus]
ax.scatter(s.corr_nearest, s.corr_assigned_bl, s=28, alpha=0.7, color="C3")
ax.plot([0, 1], [0, 1], "k--", lw=1)
better = (s.corr_assigned_bl > s.corr_nearest).mean()
ax.set_xlabel("幾何最近傍 typewell との corr (best-lag)")
ax.set_ylabel("割当 typewell との corr (best-lag)")
ax.set_title(f"逸脱疑惑坑道 (n={sus.sum()}): 割当 typewell の方が良くマッチ\n"
             f"対角線より上 = 割当が最近傍に勝つ = {100*better:.0f}%\n"
             f"(データ作成者は『最も近い』でなく『最も地質的に合う』typewellを選んでいる)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_assigned_vs_nearest.png"), dpi=130)
plt.close(fig)

# ---- Fig3: 代表的な深逸脱坑道の GR-TVT 重ね描き ----
deep = res[res.deep_suspect].copy().sort_values("margin", ascending=False)
# 良マッチ例3 + 悪マッチ例3
good = deep[deep.corr_assigned > 0.8].head(3)
bad = deep.sort_values("corr_assigned").head(3)
examples = pd.concat([good, bad])
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, (_, r) in zip(axes.flat, examples.iterrows()):
    case = r.case
    wt, wg = well_prof[case]
    gt, gg = grp_prof[int(r.grp)]
    nt, ng = grp_prof[int(r.grp_nearest)]
    ax.scatter(wg, wt, s=6, color="black", alpha=0.5, label="坑道GR(真TVT)")
    ax.plot(gg, gt, "-", color="C0", lw=1.4, label=f"割当typewell grp{int(r.grp)}")
    ax.plot(ng, nt, "-", color="C3", lw=1.0, alpha=0.7, label=f"最近傍typewell grp{int(r.grp_nearest)}")
    ax.invert_yaxis()
    ax.set_xlabel("GR (API)"); ax.set_ylabel("TVT (ft)")
    ax.set_title(f"{case} margin={r.margin:.0f}ft\ncorr割当={r.corr_assigned:.2f} corr近傍={r.corr_nearest:.2f}",
                 fontsize=9)
    ax.legend(fontsize=7)
fig.suptitle("深く逸脱した坑道の GR-TVT: 上段=良マッチ(割当typewellが坑道GRを再現) / 下段=最悪マッチ", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_gr_tvt_overlay.png"), dpi=130)
plt.close(fig)

# ---- 真の mislink 候補: 割当が低corr かつ 他候補が +0.1 以上上回る ----
res["gap_vs_best_other"] = res.others_best_corr - res.corr_assigned_bl
mislink = res[(res.corr_assigned < 0.6) & (res.gap_vs_best_other > 0.1)].sort_values("gap_vs_best_other", ascending=False)
mislink.to_csv(os.path.join(HERE, "mislink_candidates.csv"), index=False)

print("=== マッチ度 統計 ===")
print(f"corr 割当: 非疑惑 {res.loc[nonsus,'corr_assigned'].median():.3f} / 疑惑 {res.loc[sus,'corr_assigned'].median():.3f} "
      f"(Mann-Whitney p={p:.3f})")
print(f"逸脱坑道で割当>最近傍: {100*better:.0f}%")
print(f"\n=== 真の mislink 候補(corr_assigned<0.6 かつ 他候補が+0.1超)===")
print(f"該当 {len(mislink)}/773 ({100*len(mislink)/773:.1f}%)")
if len(mislink):
    print(mislink[["case", "grp", "grp_nearest", "margin", "corr_assigned", "corr_nearest",
                   "others_best_corr", "gap_vs_best_other"]].head(10).to_string(index=False))
print("\nsaved fig_match_dist.png, fig_assigned_vs_nearest.png, fig_gr_tvt_overlay.png, mislink_candidates.csv")
