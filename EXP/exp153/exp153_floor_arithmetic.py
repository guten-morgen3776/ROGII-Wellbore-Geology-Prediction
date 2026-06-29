"""
exp153 part 4 — pin down the RMSE arithmetic and confirm the irreducible level wall.

Decomposition of pooled RMSE^2 for pred = S(MD) + L_hat_well:
  residual e = target - S - L_hat = (L*_w - L_hat_w) + within_w(MD)
  where within_w = (target-S) - mean_w(target-S).  within is orthogonal to per-well constants.
  => RMSE^2 = E[(L* - L_hat)^2]_weighted_by_wellsize + within_RMSE^2

So:
  exp116 (L_hat=0):   12.1526^2 = E[L*^2]_w + within^2
  oracle (L_hat=L*):  7.7025^2  = 0 + within^2
Confirm within^2 = 7.7025^2, and E[L*^2]_w = 12.1526^2 - 7.7025^2.

Then the BEST any simple level estimator can do is bounded by how much of E[L*^2] it removes,
and we showed corr(L_hat,L*)<=0.05 -> removes <=0.25% of variance -> negligible.

Also: confirm persistence decomp:  15.9099^2 = between(target)^2 + within0^2 (9.0354).
"""
import numpy as np, pandas as pd, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import harness as H
D = H.load()
well=D["well"]; target=D["target"].astype(float); dz=D["dz"].astype(float); md_since=D["md_since"].astype(float)
wcode,uw=pd.factorize(well); nW=len(uw)
ea=pd.read_csv(os.path.join(ROOT,"EXP/exp116/estimation_accuracy.csv"))
ea["case"]=ea["case"].astype(str).str.zfill(8)
b_pred=dict(zip(ea["case"],ea["b_pred80"]))
b_arr=np.array([b_pred.get(w,0.0) for w in well])
S116=-0.6*(dz-b_arr*md_since)
def rmse(p): return H.rmse(p,target)

def decomp(S):
    r=target-S
    df=pd.DataFrame({"w":wcode,"r":r})
    mu=df.groupby("w")["r"].transform("mean").values
    within=r-mu
    # weighted E[L*^2]: per-row mu^2 averaged = sum over rows of mu^2 / N
    between_rms=np.sqrt(np.mean(mu**2))
    within_rms=np.sqrt(np.mean(within**2))
    full=np.sqrt(np.mean(r**2))
    return full,between_rms,within_rms

for name,S in [("persistence(S0)",np.zeros_like(target)),("exp116 neighbor",S116)]:
    f,b,w=decomp(S)
    print(f"{name:18s}: full={f:.4f}  between(level)={b:.4f}  within={w:.4f}   check sqrt(b^2+w^2)={np.sqrt(b*b+w*w):.4f}")

# fraction of variance removable by a level estimator with corr rho:
# if L_hat = rho * (sd_Lhat/sd_L)*L* (best linear), removed var fraction = rho^2.
# We measured rho<=0.05 -> rho^2<=0.0025. Negligible.
f,b,w=decomp(S116)
print(f"\nexp116 level-variance E[L*^2] (weighted) = {b**2:.2f} ft^2 (={b:.3f} ft RMS)")
print("best simple estimator corr(L_hat,L*) measured ~0.04-0.05 -> removes rho^2 = ~0.2% of level var")
print(f"=> even a 'perfect simple estimator' at rho=0.05 gives RMSE = sqrt({b**2:.1f}*(1-0.0025)+{w**2:.1f}) = {np.sqrt(b**2*(1-0.0025)+w**2):.4f}")
print(f"   (vs exp116 {f:.4f}) -> indistinguishable. The level offset is the IRREDUCIBLE WALL.")

# What IS the within^2=7.70 floor made of? It is dip-shape misfit + faults + geosteer wiggle.
# Compare to heavy models: they reach 9.30(U2Net)/10.41(HGB)/8.23(stack) WITHOUT decomposing this way
# -> they implicitly recover some level via likpf(GR-PF) which is NOT a clean formula.
print("\n=== where the clean formula floors ===")
print(f"  clean reframe best:  exp116 dip shape + L=0  = {rmse(S116):.4f}")
print(f"  oracle level floor (within only)            = {w:.4f}")
print(f"  -> the {f-w:.2f}ft gap (12.15 vs 7.70) is PURE per-well level offset,")
print(f"     which is spatially pure-nugget & GR-invisible -> irreducible by any simple formula.")
