"""
exp153 part 2 — BEST SIMPLE leak-free LEVEL estimator.

Problem reframed: pred_delta = L_well + S(MD), S = exp116 neighbor dip shape.
exp116 itself sets L_well = 0 (persistence level). Oracle L*_w = mean_w(target - S)
gives floor 7.70. How much of L* can a SIMPLE leak-free estimator predict?

Level estimators (all leak-free: never use target-well eval TVT):
  (A) persistence:           L=0                                (exp116 baseline 12.15)
  (B) neighbor-IDW level:    IDW of neighbor train wells' L* (their oracle level), by PS xy distance
  (C) typewell-GR-level:     shift typewell GR-vs-TVT to match own pre-PS GR -> level
  (D) group-mean level:      mean L* of same typewell-group wells (leave-self-out)
  (E) combos

L* of a TRAIN well = mean over its eval rows of (target - S116). This is leak-free to
estimate for OTHER wells (it uses the train well's own known... wait target is only
train. But for CV we predict held well using OTHER wells' L*, which are train -> their
true target IS available in CV training. So L* of neighbor wells = legit feature.)

We estimate L_held via a leak-free rule from neighbor/group/typewell, then
pred = S116 + L_hat. Honest pooled RMSE.
"""
import numpy as np, pandas as pd, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import harness as H

D = H.load()
well = D["well"]; target = D["target"].astype(np.float64); group = D["group"]
dz = D["dz"].astype(np.float64); md_since = D["md_since"].astype(np.float64)
N = len(target)
wcode, uw = pd.factorize(well)
nW = len(uw)

# exp116 shape
ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"] = ea["case"].astype(str).str.zfill(8)
b_pred = dict(zip(ea["case"], ea["b_pred80"]))
psx = dict(zip(ea["case"], ea["psx"])); psy = dict(zip(ea["case"], ea["psy"]))
C = 0.6
b_arr = np.array([b_pred.get(w, 0.0) for w in well])
S116 = -C * (dz - b_arr * md_since)

def rmse(p): return H.rmse(p, target)

# per-well oracle level L* on top of S116
r = target - S116
Ldf = pd.DataFrame({"w": wcode, "r": r}).groupby("w")["r"].mean()
Lstar = Ldf.values  # index = wcode order 0..nW-1
wid_of_code = pd.Series(well).groupby(wcode).first().values  # well id per code

# per-well PS xy and group (one per well)
PSX = np.array([psx.get(w, np.nan) for w in wid_of_code])
PSY = np.array([psy.get(w, np.nan) for w in wid_of_code])
GRP = pd.Series(group).groupby(wcode).first().values

# helper: broadcast per-well L to per-row pred and rmse
def pred_with_level(Lvec_percode):
    Lrow = Lvec_percode[wcode]
    return rmse(S116 + Lrow)

print("baseline exp116 (L=0):", round(rmse(S116),4))
print("oracle level floor   :", round(pred_with_level(Lstar),4))
print("Lstar std (between)  :", round(np.std(Lstar),4))

# ============ (D) group-mean level, leave-self-out ============
gdf = pd.DataFrame({"g": GRP, "L": Lstar})
gsum = gdf.groupby("g")["L"].sum(); gcnt = gdf.groupby("g")["L"].count()
Lgroup = np.zeros(nW)
for i in range(nW):
    g = GRP[i]; s = gsum[g]; c = gcnt[g]
    Lgroup[i] = (s - Lstar[i])/(c-1) if c>1 else 0.0
print("\n(D) group-mean LOO level:", round(pred_with_level(Lgroup),4),
      " corr(Lhat,L*)=", round(np.corrcoef(Lgroup,Lstar)[0,1],3))

# ============ (B) neighbor-IDW level by PS xy ============
def idw_level(power=1.0, k=8, exclude_self=True):
    Lhat = np.zeros(nW)
    for i in range(nW):
        d = np.sqrt((PSX-PSX[i])**2 + (PSY-PSY[i])**2)
        mask = np.ones(nW, bool);
        if exclude_self: mask[i]=False
        idx = np.where(mask)[0]
        dd = d[idx]
        ord_ = np.argsort(dd)[:k]
        sel = idx[ord_]; ds = dd[ord_]
        w = 1.0/np.maximum(ds, 1.0)**power
        Lhat[i] = np.sum(w*Lstar[sel])/np.sum(w)
    return Lhat

for k in [4,8,16]:
    for p in [1.0,2.0]:
        Lb = idw_level(power=p,k=k)
        print(f"(B) IDW k={k} p={p}: {pred_with_level(Lb):.4f}  corr={np.corrcoef(Lb,Lstar)[0,1]:.3f}")

# best IDW
Lb_best = idw_level(power=1.0,k=8)

# ============ group-restricted IDW: nearest same-group, else nearest overall ============
def idw_group_level(k=8, power=1.0):
    Lhat = np.zeros(nW)
    for i in range(nW):
        same = (GRP==GRP[i]); same[i]=False
        idx = np.where(same)[0]
        if len(idx)==0:
            d = np.sqrt((PSX-PSX[i])**2+(PSY-PSY[i])**2); d[i]=np.inf
            idx = np.argsort(d)[:k]
        dd = np.sqrt((PSX[idx]-PSX[i])**2+(PSY[idx]-PSY[i])**2)
        ord_ = np.argsort(dd)[:k]; sel=idx[ord_]; ds=dd[ord_]
        w=1.0/np.maximum(ds,1.0)**power
        Lhat[i]=np.sum(w*Lstar[sel])/np.sum(w)
    return Lhat
Lgi = idw_group_level()
print(f"\n(B+D) group-restricted IDW k=8: {pred_with_level(Lgi):.4f}  corr={np.corrcoef(Lgi,Lstar)[0,1]:.3f}")

# ============ blend group + idw ============
for a in [0.3,0.5,0.7]:
    Lc = a*Lgroup + (1-a)*Lb_best
    print(f"blend {a}*group+{1-a}*idw: {pred_with_level(Lc):.4f}")
