import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
wid = P["wid"]; err_fin = P["err_fin"]; err_flat = P["err_flat"]
N = len(wid)
print("n_wells=", len(W), " n_points=", N)

hurt = W["rmse_fin"] > W["rmse_flat"]
n_hurt = int(hurt.sum())
print("\n[A] well-level: hurt wells =", n_hurt, "/", len(W),
      "=", round(100*n_hurt/len(W),1), "%")

hurt_map = hurt.to_dict()
pt_hurt = np.array([hurt_map[w] for w in wid])
pt_share = pt_hurt.sum()/N
print("[B] point-share in hurt wells =", int(pt_hurt.sum()), "/", N,
      "=", round(100*pt_share,1), "%")

alt_share = W.loc[hurt,"n"].sum()/W["n"].sum()
print("[B2] alt point-share via W.n =", round(100*alt_share,1),
      "% (sum n =", int(W['n'].sum()), "vs N =", N, ")")

def med(col):
    return W.loc[hurt,col].median(), W.loc[~hurt,col].median()
for c in ["rmse_flat","rmse_fin","frac_extrap","mean_h","knerr_min","n","md_len","dip_true","dip_pred"]:
    mh, mw = med(c)
    print(f"[C] median {c:12s}: hurt={mh:.4f}  win={mw:.4f}")

print("\n--- CONFOUND: is rmse_flat the real driver, or proxy? ---")
from scipy.stats import spearmanr
feats = ["rmse_flat","frac_extrap","mean_h","knerr_min","n","md_len",
         "dip_true","dip_pred","max_h","p90_h"]
h01 = hurt.astype(float).values
print("Spearman corr of hurt with feature:")
for c in feats:
    x = W[c].values.astype(float)
    m = np.isfinite(x)
    r,p = spearmanr(x[m], h01[m])
    print(f"  {c:12s} rho={r:+.3f}  p={p:.2e}")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
Xcols = ["rmse_flat","frac_extrap","knerr_min","mean_h","n"]
sub = W[Xcols].copy().replace([np.inf,-np.inf],np.nan).dropna()
yy = hurt.loc[sub.index].astype(int).values
Xs = StandardScaler().fit_transform(sub.values)
lr = LogisticRegression(max_iter=1000).fit(Xs, yy)
print("\nLogistic (standardized) coefs predicting hurt:")
for c,co in zip(Xcols, lr.coef_[0]):
    print(f"  {c:12s} coef={co:+.3f}")

print("\n--- STRATIFY by frac_extrap tertiles: median rmse_flat hurt vs win ---")
W2 = W.copy(); W2["hurt"] = hurt
W2["fe_bin"] = pd.qcut(W2["frac_extrap"], 3, labels=["lo","mid","hi"], duplicates="drop")
for b in W2["fe_bin"].cat.categories:
    g = W2[W2["fe_bin"]==b]
    gh = g[g["hurt"]]; gw = g[~g["hurt"]]
    print(f"  fe={b}: n={len(g)} hurt%={100*g['hurt'].mean():.1f}  "
          f"med rmse_flat hurt={gh['rmse_flat'].median():.2f} win={gw['rmse_flat'].median():.2f}")

print("\n--- STRATIFY by knerr_min tertiles: hurt% & med rmse_flat ---")
W2["kn_bin"] = pd.qcut(W2["knerr_min"], 3, labels=["lo","mid","hi"], duplicates="drop")
for b in W2["kn_bin"].cat.categories:
    g = W2[W2["kn_bin"]==b]
    gh = g[g["hurt"]]; gw = g[~g["hurt"]]
    print(f"  knerr={b}: n={len(g)} hurt%={100*g['hurt'].mean():.1f}  "
          f"med rmse_flat hurt={gh['rmse_flat'].median():.2f} win={gw['rmse_flat'].median():.2f}")

print("\n--- magnitude of harm ---")
dmg = (W.loc[hurt,"rmse_fin"] - W.loc[hurt,"rmse_flat"])
print("hurt wells: median harm=", round(dmg.median(),3),
      " p90=", round(dmg.quantile(.9),3), " max=", round(dmg.max(),3))
gain = (W.loc[~hurt,"rmse_flat"] - W.loc[~hurt,"rmse_fin"])
print("win wells:  median gain=", round(gain.median(),3),
      " p90=", round(gain.quantile(.9),3), " max=", round(gain.max(),3))

fig, ax = plt.subplots(1,3, figsize=(15,4.5))
ax[0].scatter(W["rmse_flat"], W["rmse_fin"], s=8, c=hurt.map({True:"crimson",False:"steelblue"}), alpha=.5)
lim=[0,float(W[["rmse_flat","rmse_fin"]].max().max())]
ax[0].plot(lim,lim,"k--",lw=1); ax[0].set_xlabel("rmse_flat"); ax[0].set_ylabel("rmse_fin")
ax[0].set_title(f"hurt(red)={n_hurt}/{len(W)} ({100*n_hurt/len(W):.1f}%)")
for c,a in [("rmse_flat",ax[1]),("frac_extrap",ax[2])]:
    a.boxplot([W.loc[hurt,c].dropna(), W.loc[~hurt,c].dropna()], labels=["hurt","win"], showfliers=False)
    a.set_title(f"median {c}\nhurt={W.loc[hurt,c].median():.3f} win={W.loc[~hurt,c].median():.3f}")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_hurt_claim.png", dpi=110)
print("\nsaved fig")
