"""exp105 master図 — 何が good/bad坑道を分けるか(検証済の統合)
①機序: 悪い坑道=レベルオフセット(誤差タイプの遷移) ②leak-free判別子: max_absdrift_pred が筆頭・天井はoracle
③knerr較正は緩い+ゲートは非転移の蜃気楼 ④2Dの"UK信頼ポケット"(low knerr × low predicted drift)"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
W = pd.read_pickle(HERE / "exp105_well.pkl").copy()
W["absdip"] = W.dip_pred.abs()
n = W.n_eval.values
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# ① 誤差タイプ遷移(good→catastrophic)
q1, q2 = W.rmse_fin.quantile([1/3, 2/3])
def bucket(r): return "good" if r <= q1 else ("mid" if r <= q2 else ("bad" if r <= 20 else "catastrophic"))
W["bk"] = W.rmse_fin.apply(bucket)
order = ["good", "mid", "bad", "catastrophic"]
lev = [W[W.bk == b].level_frac.mean() for b in order]
dri = [W[W.bk == b].drift_frac.mean() for b in order]
sca = [W[W.bk == b].scatter_frac.mean() for b in order]
a = ax[0, 0]; x = np.arange(4)
a.bar(x, lev, label="level offset(一定ズレ)", color="tab:red")
a.bar(x, dri, bottom=lev, label="drift(dip傾き誤り)", color="tab:orange")
a.bar(x, sca, bottom=np.array(lev) + np.array(dri), label="scatter(ノイズ)", color="tab:gray")
a.set_xticks(x); a.set_xticklabels([f"{b}\n(n={int((W.bk==b).sum())})" for b in order])
a.set(title="① 悪い坑道ほど誤差は『レベルオフセット』が支配\n(level 0.31→0.45→0.61→0.75 / scatter 0.52→0.09)",
      ylabel="坑井MSEに占める割合"); a.legend(loc="lower left", fontsize=9)

# ② leak-free 判別子 + oracle 天井
LEAK = ["knerr_min", "knerr_wmean", "frac_extrap", "max_h", "absdip", "max_absdrift_pred",
        "mean_drift_pred", "nbR", "align", "nbdist_mean", "nb_maxgap_deg", "reach_ratio",
        "gr_tw_rmse_known", "group_size", "md_len", "well_len"]
g = W.tw_group.fillna(-1).astype(int).values; gkf = GroupKFold(5); yt = W.rmse_fin.values
def oos_sp(cols):
    pred = np.zeros(len(yt))
    for tr, te in gkf.split(W[cols].values, yt, g):
        m = HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05)
        m.fit(W[cols].values[tr], yt[tr]); pred[te] = m.predict(W[cols].values[te])
    return spearmanr(pred, yt).statistic
sps = sorted([(f, oos_sp([f])) for f in LEAK], key=lambda t: t[1])
a = ax[0, 1]
cols = ["tab:red" if f == "max_absdrift_pred" else ("tab:blue" if "knerr" in f else "tab:gray") for f, _ in sps]
a.barh([f for f, _ in sps], [s for _, s in sps], color=cols)
a.axvline(0, color="k", lw=.6)
a.set(title="② leak-free 単独 OOS 判別力(GroupKFold rank skill)\n★max_absdrift_pred が筆頭・frac_extrap≈0",
      xlabel="OOS Spearman(pred, rmse_fin)")

# ③ knerr較正 + ゲート蜃気楼
a = ax[1, 0]
dec = pd.qcut(W.knerr_min, 10, labels=False, duplicates="drop")
mn = [W[dec == d].rmse_fin.median() for d in range(dec.max() + 1)]
sd = [W[dec == d].rmse_fin.std() for d in range(dec.max() + 1)]
xc = [W[dec == d].knerr_min.median() for d in range(dec.max() + 1)]
a.errorbar(xc, mn, yerr=sd, fmt="o-", color="tab:blue", capsize=3, label="median rmse_fin ± 帯内std")
a.set(title="③ knerr は方向は合うが緩い confidence(Sp 0.28・帯内std大)\n→ ゲートで UK→persistence は非転移(下注)",
      xlabel="knerr_min(既知ゾーンUKフィット誤差, ft)", ylabel="eval rmse_fin (ft)")
a.legend(fontsize=8)
pooled = lambda r: np.sqrt(np.sum(r**2 * n) / n.sum())
txt = (f"ゲート蜃気楼:\n fixed UK={pooled(yt):.3f}\n oracle min(UK,flat)={pooled(np.minimum(W.rmse_fin,W.rmse_flat).values):.3f}"
       f"\n  → headroom僅か0.47ft\n leak-free gate全て悪化(10.65-10.87)\n UKは83%の井でflatに勝つ")
a.text(0.97, 0.05, txt, transform=a.transAxes, ha="right", va="bottom", fontsize=8.5,
       bbox=dict(boxstyle="round", fc="wheat", alpha=.6))

# ④ 2D 信頼ポケット
a = ax[1, 1]
good = W.rmse_fin <= W.rmse_fin.median()
km, dm = W.knerr_min.median(), W.max_absdrift_pred.median()
a.scatter(W[good].knerr_min, W[good].max_absdrift_pred, s=10, c="tab:green", alpha=.5, label="good(rmse≤中央)")
a.scatter(W[~good].knerr_min, W[~good].max_absdrift_pred, s=10, c="tab:red", alpha=.5, label="bad")
a.axvline(km, color="k", ls=":", lw=.8); a.axhline(dm, color="k", ls=":", lw=.8)
a.add_patch(plt.Rectangle((W.knerr_min.min(), W.max_absdrift_pred.min()),
            km - W.knerr_min.min(), dm - W.max_absdrift_pred.min(),
            fill=False, ec="green", lw=2))
a.text(km * .55, dm * .5, "UK信頼ポケット\nOOS precision 0.67\n(全井の25%・残2/3のgoodは外)", fontsize=8.5, color="green")
a.set(title="④ leak-free 2D規則: low knerr × low 予測drift = 信頼域\nだが good の2/3は事前に旗を立てられない",
      xlabel="knerr_min (UK信頼)", ylabel="max_absdrift_pred (UKが予測した構造変化ft)",
      xlim=(0, 40), ylim=(0, 90)); a.legend(fontsize=8, loc="upper right")

fig.suptitle("exp105 — good/bad坑道を分けるもの: 機序=レベルオフセット / leak-free判別子=『UKが予測する構造変化量(難易度の代理)』 / だが大半は予測不能・ゲート不可",
             fontsize=12.5, y=1.005)
fig.tight_layout()
fig.savefig(HERE / "fig_master_summary.png", dpi=115, bbox_inches="tight")
print("[done] fig_master_summary.png")
print(f"  top leak-free OOS discriminators: {[f for f,_ in sps[-3:]][::-1]}")
print(f"  leak-free OOS R2 vs oracle ceiling printed earlier (0.16 vs 0.43)")
