import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")

def pear(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5: return np.nan, m.sum()
    return np.corrcoef(a[m], b[m])[0, 1], int(m.sum())

def spear(a, b):
    a = pd.Series(a); b = pd.Series(b)
    m = a.notna() & b.notna()
    return a[m].rank().corr(b[m].rank()), int(m.sum())

# partial correlation of x,y controlling for set of controls C
def partial(df, x, y, ctrls):
    cols = [x, y] + ctrls
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    Y = d[y].values
    def resid(target):
        A = np.column_stack([np.ones(len(d))] + [d[c].values for c in ctrls])
        beta, *_ = np.linalg.lstsq(A, target, rcond=None)
        return target - A @ beta
    rx = resid(d[x].values); ry = resid(Y)
    return np.corrcoef(rx, ry)[0, 1], len(d)

# ---- 1. Reproduce analyst numbers exactly ----
EW = W[W.frac_extrap > 0.3].copy()
print("=== Reproduce analyst (frac_extrap>0.3) ===")
print("n =", len(EW))
for name, col in [("|dip_pred|", EW["dip_pred"].abs()),
                  ("knerr_min", EW["knerr_min"]),
                  ("align", EW["align"])]:
    r, nn = pear(col, EW["rmse_fin"])
    rs, _ = spear(col, EW["rmse_fin"])
    print(f"  corr(rmse_fin, {name}) = {r:+.3f}  (spearman {rs:+.3f})  n={nn}")

# ---- 2. The obvious confound: extrapolation severity ----
# claim is about rmse_fin LEVEL. But rmse_flat (persistence baseline) already big for hard wells.
# Also frac_extrap / mean_h drive everything. Control for them.
print("\n=== Candidate confounders correlate with rmse_fin (in EW) ===")
for c in ["frac_extrap","mean_h","p90_h","max_h","rmse_flat","n","md_len"]:
    r,_=pear(EW[c], EW["rmse_fin"]); print(f"  {c:12s} {r:+.3f}")

print("\n=== And confounders correlate with the 3 claimed drivers (in EW) ===")
EW["abs_dip"]=EW["dip_pred"].abs()
for drv in ["abs_dip","knerr_min","align"]:
    print(f"  -- {drv} --")
    for c in ["frac_extrap","mean_h","rmse_flat","dip_true"]:
        r,_=pear(EW[drv], EW[c]); print(f"     {c:12s} {r:+.3f}")

# ---- 3. Partial correlations controlling for extrapolation severity + baseline difficulty ----
ctrl_sets = {
    "raw (none)": [],
    "ctrl frac_extrap": ["frac_extrap"],
    "ctrl mean_h": ["mean_h"],
    "ctrl rmse_flat": ["rmse_flat"],
    "ctrl extrap+flat": ["frac_extrap","mean_h","rmse_flat"],
}
print("\n=== Partial corr with rmse_fin (EW, frac_extrap>0.3) ===")
for drv, name in [("abs_dip","|dip_pred|"),("knerr_min","knerr_min"),("align","align")]:
    row=[]
    for label, cs in ctrl_sets.items():
        # skip controlling a var by itself
        cs2=[c for c in cs if c!=drv]
        r,nn=partial(EW, drv, "rmse_fin", cs2) if cs2 else pear(EW[drv],EW["rmse_fin"])[::-1][::-1]
        if not cs2:
            r,_=pear(EW[drv],EW["rmse_fin"])
        row.append((label,r))
    print(f"  {name:12s} " + "  ".join(f"{l}={r:+.3f}" for l,r in row))

# ---- 4. Critical confound check: is the dip-pred effect just dip_TRUE (real structure), or overshoot? ----
print("\n=== |dip_pred| decomposition ===")
r,_=pear(EW["dip_pred"].abs(), EW["dip_true"].abs()); print(f"  corr(|dip_pred|,|dip_true|) = {r:+.3f}")
# dip error = pred - true
EW["dip_err"]=(EW["dip_pred"]-EW["dip_true"]).abs()
r,_=pear(EW["dip_err"], EW["rmse_fin"]); print(f"  corr(|dip_pred-dip_true|, rmse_fin) = {r:+.3f}")
r,_=pear(EW["dip_true"].abs(), EW["rmse_fin"]); print(f"  corr(|dip_true|, rmse_fin) = {r:+.3f}")
# does |dip_pred| beat |dip_true| ? if |dip_true| explains as much, dip is just real-structure proxy
rp,_=partial(EW,"abs_dip","rmse_fin",["dip_true"]);
EW["abs_dt"]=EW["dip_true"].abs()
rp2,_=partial(EW,"abs_dip","rmse_fin",["abs_dt"]); print(f"  partial(|dip_pred|,rmse_fin | |dip_true|) = {rp2:+.3f}")

# ---- 5. Does the claim hold on FULL 773, not just the EW subset? ----
print("\n=== Full 773 (no frac_extrap filter) ===")
W["abs_dip"]=W["dip_pred"].abs()
for drv,name in [("abs_dip","|dip_pred|"),("knerr_min","knerr_min"),("align","align")]:
    r,_=pear(W[drv],W["rmse_fin"]); rs,_=spear(W[drv],W["rmse_fin"])
    print(f"  corr(rmse_fin,{name})={r:+.3f} (spear {rs:+.3f})")

# ---- 6. Multiple regression: do all 3 survive jointly + with confounders? ----
print("\n=== Joint OLS standardized betas (EW) on rmse_fin ===")
def zscore(s):
    s=pd.to_numeric(s,errors="coerce"); return (s-s.mean())/s.std()
def ols(df, ycol, xcols):
    d=df[[ycol]+xcols].apply(pd.to_numeric,errors="coerce").dropna()
    Y=zscore(d[ycol]).values
    X=np.column_stack([np.ones(len(d))]+[zscore(d[c]).values for c in xcols])
    beta,*_=np.linalg.lstsq(X,Y,rcond=None)
    yhat=X@beta; ss=1-np.sum((Y-yhat)**2)/np.sum((Y-Y.mean())**2)
    return dict(zip(["int"]+xcols,beta)), ss, len(d)
b,r2,nn=ols(EW,"rmse_fin",["abs_dip","knerr_min","align"])
print(f"  drivers only: R2={r2:.3f} n={nn} betas:", {k:round(v,3) for k,v in b.items() if k!='int'})
b,r2,nn=ols(EW,"rmse_fin",["abs_dip","knerr_min","align","frac_extrap","mean_h","rmse_flat"])
print(f"  +confounders: R2={r2:.3f} betas:", {k:round(v,3) for k,v in b.items() if k!='int'})

# ---- figure ----
fig,axs=plt.subplots(2,2,figsize=(11,8))
ax=axs[0,0]
sc=ax.scatter(EW["abs_dip"],EW["rmse_fin"],c=EW["mean_h"],s=14,cmap="viridis")
ax.set_xlabel("|dip_pred|"); ax.set_ylabel("rmse_fin"); ax.set_title("|dip_pred| vs rmse_fin (色=mean_h)")
plt.colorbar(sc,ax=ax,label="mean_h")
ax=axs[0,1]
ax.scatter(EW["knerr_min"],EW["rmse_fin"],c=EW["frac_extrap"],s=14,cmap="plasma")
ax.set_xlabel("knerr_min"); ax.set_ylabel("rmse_fin"); ax.set_title("型井fit不良 vs rmse_fin (色=frac_extrap)")
ax=axs[1,0]
ax.scatter(EW["align"],EW["rmse_fin"],c=EW["mean_h"],s=14,cmap="viridis")
ax.set_xlabel("align"); ax.set_ylabel("rmse_fin"); ax.set_title("eval→隣接井 vs rmse_fin")
ax=axs[1,1]
labels=["|dip_pred|","knerr_min","align"]
raw=[pear(EW["abs_dip"],EW["rmse_fin"])[0],pear(EW["knerr_min"],EW["rmse_fin"])[0],pear(EW["align"],EW["rmse_fin"])[0]]
part=[partial(EW,"abs_dip","rmse_fin",["frac_extrap","mean_h","rmse_flat"])[0],
      partial(EW,"knerr_min","rmse_fin",["frac_extrap","mean_h","rmse_flat"])[0],
      partial(EW,"align","rmse_fin",["frac_extrap","mean_h","rmse_flat"])[0]]
x=np.arange(3); w=0.35
ax.bar(x-w/2,raw,w,label="raw corr")
ax.bar(x+w/2,part,w,label="partial (ctrl 外挿+flat)")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.axhline(0,c="k",lw=.5)
ax.set_title("交絡統制で効果は残るか"); ax.legend()
plt.tight_layout()
plt.savefig("EXP/exp104/verify_claim_confound.png",dpi=110)
print("\nsaved fig")
