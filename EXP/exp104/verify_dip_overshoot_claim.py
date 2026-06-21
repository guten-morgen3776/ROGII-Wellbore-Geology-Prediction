import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_point.npz", allow_pickle=True)
err_raw   = P["err_raw"]
drift_raw = P["drift_raw"]
drift_true= P["drift_true"]
h         = P["h"]
wid       = P["wid"]

ex = h > 0
print("=== EXTRAP subset size ===")
print("n_extrap =", ex.sum(), " / total", len(h), f"({100*ex.mean():.1f}%)")

# ---- (A) Reproduce analyst's EXACT recipe (point-pooled corr) ----
r_pool = np.corrcoef(err_raw[ex], drift_raw[ex])[0,1]
print("\n[A] analyst recipe point-pooled corr(err_raw,drift_raw)|extrap =", round(r_pool,4))

# ---- (B) DIFFERENT METHOD 1: per-well-weighted correlation ----
# Compute corr within each well (with enough extrap pts), then average weighted by n.
w_ex = wid[ex]; e = err_raw[ex]; d = drift_raw[ex]
order = np.argsort(w_ex, kind="stable")
w_s, e_s, d_s = w_ex[order], e[order], d[order]
uniq, starts = np.unique(w_s, return_index=True)
ends = np.r_[starts[1:], len(w_s)]
rs=[]; ns=[]
for s,t in zip(starts, ends):
    ee=e_s[s:t]; dd=d_s[s:t]
    if t-s >= 20 and ee.std()>1e-9 and dd.std()>1e-9:
        rr=np.corrcoef(ee,dd)[0,1]
        rs.append(rr); ns.append(t-s)
rs=np.array(rs); ns=np.array(ns)
print("\n[B] per-well corr distribution (>=20 extrap pts,", len(rs),"wells)")
print("   n-weighted mean =", round(np.average(rs, weights=ns),4))
print("   unweighted mean =", round(rs.mean(),4), " median =", round(np.median(rs),4))
print("   frac wells r>0  =", round((rs>0).mean(),4))

# ---- (C) DIFFERENT METHOD 2: Spearman rank corr (robust to outliers/tails) ----
from scipy.stats import spearmanr
rho,_ = spearmanr(e, d)
print("\n[C] Spearman rank corr (point-pooled) =", round(rho,4))

# ---- (D) Same-sign overshoot fraction, recomputed two ways ----
# Analyst: 41.3% same-sign overshoot. "Overshoot" = err and drift_raw same sign.
ss = np.sign(e)==np.sign(d)
print("\n[D] same-sign(err_raw, drift_raw) frac |extrap =", round(ss.mean(),4))
# stricter overshoot: prediction moved in drift direction MORE than truth did -> |drift_raw|>|drift_true| AND same sign as error contribution
# overshoot mechanism: err_raw = drift_raw - drift_true ; overshoot if drift_raw and drift_true same sign but |drift_raw|>|drift_true|
dt = drift_true[ex]
same_dir = np.sign(d)==np.sign(dt)
overshoot = same_dir & (np.abs(d) > np.abs(dt))
undershoot= same_dir & (np.abs(d) < np.abs(dt))
wrongdir  = np.sign(d)!=np.sign(dt)
print("    decomposition of extrap pts by drift_raw vs drift_true:")
print("      true overshoot (same dir, |pred|>|true|) =", round(overshoot.mean(),4))
print("      undershoot     (same dir, |pred|<|true|) =", round(undershoot.mean(),4))
print("      wrong dir                                =", round(wrongdir.mean(),4))

# ---- (E) BAD subset: the analyst said +0.441 on BAD. Define BAD = extrap pts where final loses to flat (worst).
# Use a clean BAD definition: extrap pts with |err_raw| in top 50% (large error)  -> different from analyst unknown def
absE = np.abs(e)
bad = absE >= np.median(absE)
r_bad = np.corrcoef(e[bad], d[bad])[0,1]
print("\n[E] BAD subset (|err_raw|>=median): corr =", round(r_bad,4), " n=", bad.sum())

# ---- (F) variance decomposition: how much of err_raw variance is explained by drift_raw ----
# err_raw = drift_raw - drift_true. Var(err)=Var(drift_raw)+Var(drift_true)-2cov
ve=e.var(); vdr=d.var(); vdt=dt.var(); cov=np.cov(d,dt)[0,1]
print("\n[F] variance decomp on extrap:")
print("   Var(err_raw)=",round(ve,2)," Var(drift_raw)=",round(vdr,2)," Var(drift_true)=",round(vdt,2)," cov(dr,dt)=",round(cov,2))
print("   corr(err_raw,drift_raw)^2 (R2 of overshoot signal) =", round(r_pool**2,4))
print("   corr(err_raw, -drift_true) =", round(np.corrcoef(e,-dt)[0,1],4), " (level/true-structure component)")
print("   corr(drift_raw, drift_true)=", round(np.corrcoef(d,dt)[0,1],4))

# ---- figure ----
fig, ax = plt.subplots(1,3, figsize=(15,4.5))
idx = np.random.RandomState(0).choice(np.where(ex)[0], size=min(40000, ex.sum()), replace=False)
ax[0].scatter(drift_raw[idx], err_raw[idx], s=2, alpha=0.15)
ax[0].set_xlabel("drift_raw (予測した構造変化)"); ax[0].set_ylabel("err_raw (符号付き誤差)")
ax[0].set_title(f"全extrap: pooled r={r_pool:.3f}, spearman={rho:.3f}")
ax[0].axhline(0,c="k",lw=.5); ax[0].axvline(0,c="k",lw=.5)
ax[0].set_xlim(-100,100); ax[0].set_ylim(-100,100)

ax[1].hist(rs, bins=40, weights=ns)
ax[1].axvline(np.average(rs,weights=ns), c="r", label=f"n加重平均={np.average(rs,weights=ns):.3f}")
ax[1].set_xlabel("井ごとのcorr(err_raw,drift_raw)"); ax[1].set_title("[B] 井別corr分布(n加重)")
ax[1].legend()

labels=["overshoot\n(同方向過剰)","undershoot\n(同方向不足)","wrong dir\n(逆方向)"]
ax[2].bar(labels, [overshoot.mean(),undershoot.mean(),wrongdir.mean()], color=["crimson","orange","gray"])
ax[2].set_title("[D] drift_raw vs drift_true 分類"); ax[2].set_ylabel("fraction")
for i,v in enumerate([overshoot.mean(),undershoot.mean(),wrongdir.mean()]):
    ax[2].text(i,v+0.005,f"{v:.3f}",ha="center")
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/verify_dip_overshoot_claim.png", dpi=110)
print("\nsaved fig")
