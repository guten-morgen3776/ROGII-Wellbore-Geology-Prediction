import numpy as np, pandas as pd
W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
hurt = W["rmse_fin"] > W["rmse_flat"]
W2 = W.copy(); W2["hurt"]=hurt

def bin3(s):
    r = s.rank(method="first")
    return pd.cut(r, 3, labels=["lo","mid","hi"])

print("frac_extrap distribution:", W["frac_extrap"].describe()[["min","25%","50%","75%","max"]].to_dict())
print("frac=0 wells:", int((W['frac_extrap']==0).sum()))

print("\n--- STRATIFY by frac_extrap (rank tertiles) ---")
W2["fe_bin"]=bin3(W2["frac_extrap"])
for b in ["lo","mid","hi"]:
    g=W2[W2["fe_bin"]==b]; gh=g[g.hurt]; gw=g[~g.hurt]
    print(f"  fe={b}: n={len(g)} hurt%={100*g.hurt.mean():.1f} "
          f"med rmse_flat hurt={gh.rmse_flat.median():.2f} win={gw.rmse_flat.median():.2f} "
          f"med frac_extrap={g.frac_extrap.median():.4f}")

print("\n--- STRATIFY by rmse_flat (rank tertiles): does frac_extrap separate hurt/win WITHIN? ---")
W2["rf_bin"]=bin3(W2["rmse_flat"])
for b in ["lo","mid","hi"]:
    g=W2[W2["rf_bin"]==b]; gh=g[g.hurt]; gw=g[~g.hurt]
    print(f"  rmse_flat={b}: n={len(g)} hurt%={100*g.hurt.mean():.1f} "
          f"med frac_extrap hurt={gh.frac_extrap.median():.4f} win={gw.frac_extrap.median():.4f}")

# Key confound test: within LOW rmse_flat stratum, is hurt% high regardless of extrap?
print("\n--- 2D: hurt% by rmse_flat-tertile x frac_extrap-tertile ---")
tab = W2.groupby(["rf_bin","fe_bin"],observed=True)["hurt"].agg(["mean","size"])
print((tab["mean"]*100).round(1).unstack())
print("counts:"); print(tab["size"].unstack())
