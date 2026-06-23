"""
exp115 / viz_intent.py
データ作成意図の可視化:
  Fig1: 空間逸脱坑道の分類マップ(compartment/administrative/mislink)
  Fig2: 相互ペアの地質的区別性(self vs other typewell corr)
  Fig3: 空間 exclave group(20,32)の検証 — 分離塊が同じ typewell にマッチするか
  Fig4: mislink 候補の GR-TVT 深掘り
"""
import numpy as np, pandas as pd, os, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
dev = pd.read_csv(os.path.join(HERE, "deviating_wells.csv"))
recip = pd.read_csv(os.path.join(HERE, "reciprocal_pairs.csv"))
mr = pd.read_csv(os.path.join(HERE, "..", "exp114", "match_results.csv"))
with open(os.path.join(HERE, "..", "exp114", "profiles.pkl"), "rb") as fh:
    well_prof, grp_prof = pickle.load(fh)


def match_bestlag(case, g, lag_max=450.0, step=2.0):
    wt, wg = well_prof[case]; gt, gg = grp_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan, np.nan
    best = (-2, np.nan)
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = np.interp(wt + lag, gt, gg, left=np.nan, right=np.nan)
        m = ~np.isnan(yt)
        if m.sum() < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best[0]:
            best = (c, lag)
    return (best[0] if best[0] > -2 else np.nan), best[1]


# ---- Fig1: 逸脱坑道分類マップ ----
fig, ax = plt.subplots(figsize=(12, 10))
ax.scatter(master.x_mid, master.y_mid, s=8, color="lightgray", label="全坑道")
cmap = {"compartment": "C0", "administrative": "C1", "mislink_suspect": "C3"}
dv = dev.merge(master[["case", "x_mid", "y_mid"]], on="case")
for cls, col in cmap.items():
    s = dv[dv.cls == cls]
    ax.scatter(s.x_mid, s.y_mid, s=70, color=col, edgecolor="k", linewidth=0.4,
               label=f"{cls} (n={len(s)})", zorder=5)
ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)"); ax.set_aspect("equal")
ax.set_title("空間逸脱坑道(最近傍坑井が別group)の分類\n"
             "compartment=同位置でも地質が違い遠い割当typewellが合う(飛地/区画的) / "
             "administrative=同一地質をlease分割 / mislink=局所が良い")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_deviating_map.png"), dpi=130)
plt.close(fig)

# ---- Fig2: 相互ペアの地質区別性 ----
fig, ax = plt.subplots(figsize=(12, 6))
recip["lbl"] = recip.apply(lambda r: f"grp{int(r.self)}→自{int(r.self)}/相手{int(r.other)}", axis=1)
recip2 = recip.sort_values("mean_self_minus_other")
colors = ["C3" if v < 0.03 else "C0" for v in recip2.mean_self_minus_other]
ax.barh(range(len(recip2)), recip2.mean_self_minus_other, color=colors)
ax.set_yticks(range(len(recip2))); ax.set_yticklabels(recip2.lbl, fontsize=8)
ax.axvline(0, color="k", lw=1)
ax.axvline(0.03, color="gray", ls=":", label="≈0付近=administrative")
ax.set_xlabel("自group typewell corr − 相手group typewell corr (best-lag)")
ax.set_title("相互(reciprocal)ペアの地質的区別性\n"
             "正=自分の typewell の方が良くマッチ=地質コンパートメント(同位置でも別地質)\n"
             "ほぼ全ペアで正=exp113の『operator/lease 残差』は実は地質区画")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_reciprocal_geology.png"), dpi=130)
plt.close(fig)

# ---- Fig3: 空間 exclave group(20, 32)検証 ----
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, g in zip(axes, [20, 32]):
    sub = master[master.grp == g].reset_index(drop=True)
    P = sub[["x_mid", "y_mid"]].values
    A = (cdist(P, P) < 12000).astype(int)
    ncomp, labels = connected_components(csr_matrix(A), directed=False)
    cols = plt.get_cmap("tab10")
    for k in range(ncomp):
        idx = labels == k
        ss = sub[idx]
        # 各塊の代表坑道の typewell マッチ
        mc = [match_bestlag(c, g)[0] for c in ss.case]
        mc = np.nanmedian(mc)
        ax.scatter(ss.x_mid, ss.y_mid, s=60, color=cols(k),
                   label=f"塊{k} n={idx.sum()} corr={mc:.2f}")
        for _, r in ss.iterrows():
            ax.plot([r.x_heel, r.x_toe], [r.y_heel, r.y_toe], "-", color=cols(k), lw=1, alpha=0.6)
    ax.set_title(f"group {g}: 空間分離した {ncomp} 塊が同じ typewell にマッチ\n(飛地的に同地質が広がる例)")
    ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)"); ax.set_aspect("equal"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exclave_groups.png"), dpi=130)
plt.close(fig)

# ---- Fig4: mislink 候補 深掘り ----
ms = dev[dev.cls == "mislink_suspect"].copy()
ms = ms.merge(master[["case", "x_mid", "y_mid"]], on="case")
print("=== mislink_suspect 詳細 ===")
print(ms[["case", "grp", "local_grp", "nn_dist", "margin", "corr_assigned", "corr_local", "gap"]]
      .to_string(index=False))
n = min(len(ms), 6)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, (_, r) in zip(axes.flat, ms.head(6).iterrows()):
    case = r.case
    wt, wg = well_prof[case]
    gt, gg = grp_prof[int(r.grp)]
    lt, lg = grp_prof[int(r.local_grp)]
    ax.scatter(wg, wt, s=6, color="black", alpha=0.5, label="坑道GR")
    ax.plot(gg, gt, "-", color="C0", lw=1.4, label=f"割当 grp{int(r.grp)} c={r.corr_assigned:.2f}")
    ax.plot(lg, lt, "-", color="C3", lw=1.2, alpha=0.8, label=f"局所 grp{int(r.local_grp)} c={r.corr_local:.2f}")
    ax.invert_yaxis(); ax.set_xlabel("GR"); ax.set_ylabel("TVT")
    ax.set_title(f"{case} margin={r.margin:.0f} nn={r.nn_dist:.0f}ft", fontsize=9)
    ax.legend(fontsize=7)
for ax in axes.flat[n:]:
    ax.axis("off")
fig.suptitle("mislink 候補: 割当(青)より局所(赤)typewellの方が GR-TVT に合う坑道", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_mislink_detail.png"), dpi=130)
plt.close(fig)

print("\nsaved fig_deviating_map, fig_reciprocal_geology, fig_exclave_groups, fig_mislink_detail")
print(f"\n逸脱分類: compartment {len(dev[dev.cls=='compartment'])} / "
      f"administrative {len(dev[dev.cls=='administrative'])} / mislink {len(dev[dev.cls=='mislink_suspect'])}")
print(f"相互ペア self>other 率: {100*(recip.mean_self_minus_other>0.03).mean():.0f}% のペア方向で地質的に区別可")
