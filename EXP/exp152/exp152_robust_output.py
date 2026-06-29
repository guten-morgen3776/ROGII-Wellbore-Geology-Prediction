"""exp152 — robust-output / output-shaping detours.
Seeds: (1) Huber/quantile-optimal blend weight vs RMSE-optimal.
       (2) per-well ADAPTIVE blend weight (lean on U2Net on high-uncertainty wells).
       (3) clipping/winsorizing extreme per-point predictions.
All measured on honest 773 OOF, nested-CV where a weight/threshold is fit, and screened with diffuse_screen.
Compare vs headline blend 7.977 (stack 0.65 / u2net 0.35) and deployed stack proj_aug 8.151.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load()
t = D["target"]; well = D["well"]; group = D["group"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
def r(p): return H.rmse(p, t)
W_HL = 0.65  # headline blend weight on stack
bl_hl = W_HL*stack + (1-W_HL)*u2
print(f"baselines: stack={r(stack):.4f} u2net={r(u2):.4f} headline_blend(w={W_HL})={r(bl_hl):.4f}")
print(f"           D6 all-arm NNLS reference = 7.9411\n")

folds5 = {s: H.well_folds(well, group, 5, s) for s in [0,1,2]}

def screen(pred, base, tag):
    ds = H.diffuse_screen(pred, base, t, well)
    verdict = "DIFFUSE" if (ds["median_perwell_delta"] < 0 and ds["excl50_gain"] < 0) else \
              ("THIN_TAIL" if ds["excl50_gain"] >= 0 and ds["pooled_pred"] < ds["pooled_base"] else "NEUTRAL")
    print(f"  [{tag}] median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']}/773 "
          f"excl5={ds['excl5_gain']:+.3f} excl20={ds['excl20_gain']:+.3f} excl50={ds['excl50_gain']:+.3f} -> {verdict}")
    return verdict

# ============================================================ S1: Huber/quantile-optimal blend weight
print("="*72, "\nS1. robust-loss-optimal blend weight vs RMSE-optimal")
ws = np.linspace(0,1,101)
def huber_loss(resid, delta):
    a = np.abs(resid)
    return np.mean(np.where(a<=delta, 0.5*a**2, delta*(a-0.5*delta)))
# RMSE-opt
e_rmse = [r(w*stack+(1-w)*u2) for w in ws]; w_rmse = ws[int(np.argmin(e_rmse))]
print(f"  RMSE-opt   w={w_rmse:.2f}  pooled-RMSE={min(e_rmse):.4f}")
for dlt in [3,5,10,20]:
    e_h = [huber_loss(w*stack+(1-w)*u2 - t, dlt) for w in ws]
    w_h = ws[int(np.argmin(e_h))]
    print(f"  Huber d={dlt:>2}  w={w_h:.2f}  -> pooled-RMSE@that w = {r(w_h*stack+(1-w_h)*u2):.4f}")
# MAE / quantile (median)
e_mae = [np.mean(np.abs(w*stack+(1-w)*u2 - t)) for w in ws]; w_mae=ws[int(np.argmin(e_mae))]
print(f"  MAE-opt    w={w_mae:.2f}  -> pooled-RMSE@that w = {r(w_mae*stack+(1-w_mae)*u2):.4f}")
# Note: minimizing robust loss only *moves the weight*; the deployed METRIC is RMSE.
# A robust-opt weight can only help RMSE if it differs from w_rmse AND happens to lower RMSE (it can't, by def of w_rmse).

# ============================================================ S1b: per-fold robust weight, eval RMSE (honest)
print("-"*72, "\nS1b. nested-CV: fit weight by robust loss on train, eval pooled-RMSE on held")
for lossname, lossfn in [("RMSE", lambda res: np.mean(res**2)),
                         ("Huber5", lambda res: huber_loss(res,5)),
                         ("Huber10", lambda res: huber_loss(res,10)),
                         ("MAE", lambda res: np.mean(np.abs(res)))]:
    seed_rmses=[]
    for s in [0,1,2]:
        folds=folds5[s]; pred=np.zeros_like(t)
        for k in range(5):
            tr=folds!=k; te=folds==k
            el=[lossfn(w*stack[tr]+(1-w)*u2[tr]-t[tr]) for w in ws]
            wk=ws[int(np.argmin(el))]; pred[te]=wk*stack[te]+(1-wk)*u2[te]
        seed_rmses.append(r(pred))
    print(f"  fit-by-{lossname:8s}: nested-CV pooled-RMSE = {np.mean(seed_rmses):.4f}  (seeds {np.round(seed_rmses,4)})")

# ============================================================ S2: per-well adaptive blend weight
print("="*72, "\nS2. per-well ADAPTIVE blend weight (lean on U2Net on high-uncertainty wells)")
# leak-free per-well uncertainty proxies (no target):
md_since = D["md_since"]; dz = D["dz"]
df = pd.DataFrame({"w":well})
# (a) per-well disagreement between stack & u2net (rms)
df["disag2"]=(stack-u2)**2
disag = df.groupby("w")["disag2"].mean().pow(0.5)
# (b) per-well max |stack| (predicted drift magnitude = difficulty proxy, exp105 leak-free)
df["absst"]=np.abs(stack)
maxabs = df.groupby("w")["absst"].max()
# (c) per-well eval length
df["md"]=md_since
mdlen = df.groupby("w")["md"].max()
uproxy = {"disag":disag, "maxabs_stack":maxabs, "md_len":mdlen}

# Adaptive scheme: w_stack(well) = w0 - slope * z(proxy)   (lean MORE on u2net = lower w_stack when proxy high)
# Fit (w0, slope) honestly per fold by grid, eval pooled RMSE held-out.
def zscore(s):
    return (s - s.mean())/(s.std()+1e-9)
for pname, pser in uproxy.items():
    zmap = zscore(pser)
    zpt = pd.Series(well).map(zmap).values
    # nested-CV grid over (w0, slope)
    seed_rmses=[]
    for s in [0,1,2]:
        folds=folds5[s]; pred=np.zeros_like(t)
        for k in range(5):
            tr=folds!=k; te=folds==k
            best=None
            for w0 in np.linspace(0.4,0.9,11):
                for sl in np.linspace(-0.15,0.15,13):
                    wpt = np.clip(w0 - sl*zpt[tr], 0, 1)
                    e=np.mean((wpt*stack[tr]+(1-wpt)*u2[tr]-t[tr])**2)
                    if best is None or e<best[0]: best=(e,w0,sl)
            _,w0,sl=best
            wpt=np.clip(w0 - sl*zpt[te],0,1)
            pred[te]=wpt*stack[te]+(1-wpt)*u2[te]
        seed_rmses.append(r(pred))
    print(f"  proxy={pname:14s}: adaptive-w nested-CV = {np.mean(seed_rmses):.4f}  (seeds {np.round(seed_rmses,4)})  vs const {r(bl_hl):.4f}")

# S2 fixed-w0 baseline via same nested machinery (slope forced 0) to isolate slope value
print("-"*72)
seed_rmses=[]
for s in [0,1,2]:
    folds=folds5[s]; pred=np.zeros_like(t)
    for k in range(5):
        tr=folds!=k; te=folds==k
        el=[np.mean((w*stack[tr]+(1-w)*u2[tr]-t[tr])**2) for w in ws]
        wk=ws[int(np.argmin(el))]; pred[te]=wk*stack[te]+(1-wk)*u2[te]
    seed_rmses.append(r(pred))
print(f"  const-w nested-CV (slope=0 reference) = {np.mean(seed_rmses):.4f}")

# screen the best adaptive (disag, full-data fit) if it beat const
zmap=zscore(disag); zpt=pd.Series(well).map(zmap).values
best=None
for w0 in np.linspace(0.4,0.9,11):
    for sl in np.linspace(-0.15,0.15,13):
        wpt=np.clip(w0-sl*zpt,0,1); e=r(wpt*stack+(1-wpt)*u2)
        if best is None or e<best[0]: best=(e,w0,sl,wpt)
print(f"  in-sample best adaptive(disag): RMSE={best[0]:.4f} w0={best[1]:.2f} slope={best[2]:.3f}")
screen(best[3]*stack+(1-best[3])*u2, bl_hl, "adaptive_disag vs headline")

# ============================================================ S3: clip / winsorize extreme per-point preds
print("="*72, "\nS3. clip/winsorize extreme per-point predictions (delta space; eval TVT plateau -> small delta)")
# The eval-zone TVT is ~flat (persistence baseline); large |delta| preds are likely overshoot.
# Clip blended delta to symmetric cap C; honest: choose C by nested-CV.
bl = bl_hl
def clip_pred(p, C): return np.clip(p, -C, C)
for C in [10,15,20,30,40,60,1e9]:
    print(f"  clip |delta|<={C:>5}: pooled-RMSE = {r(clip_pred(bl, C)):.4f}")
# nested-CV choose C
print("-"*72, "\nS3b. nested-CV choose clip cap C")
Cs=[8,10,12,15,20,25,30,40,60,1e9]
seed_rmses=[]
for s in [0,1,2]:
    folds=folds5[s]; pred=np.zeros_like(t)
    for k in range(5):
        tr=folds!=k; te=folds==k
        el=[r(clip_pred(bl[tr],C)) if False else np.mean((np.clip(bl[tr],-C,C)-t[tr])**2) for C in Cs]
        Ck=Cs[int(np.argmin(el))]; pred[te]=np.clip(bl[te],-Ck,Ck)
    seed_rmses.append(r(pred))
print(f"  nested-CV clip = {np.mean(seed_rmses):.4f} (seeds {np.round(seed_rmses,4)})  vs unclipped {r(bl):.4f}")
# best in-sample clip screen
ei=[r(clip_pred(bl,C)) for C in Cs]; Cbest=Cs[int(np.argmin(ei))]
print(f"  in-sample best C={Cbest} RMSE={min(ei):.4f}")
screen(clip_pred(bl,Cbest), bl, f"clip C={Cbest} vs unclipped blend")

# ============================================================ S3c: winsorize within-well (toward per-well median)
print("-"*72, "\nS3c. winsorize within-well: pull extreme points toward per-well median (robust plateau)")
wmed = pd.DataFrame({"w":well,"p":bl}).groupby("w")["p"].transform("median").values
for q in [0.90,0.95,0.98,0.99]:
    # cap per-point deviation from per-well median at the q-quantile of |dev|
    dev = bl - wmed
    cap = np.quantile(np.abs(dev), q)
    pred = wmed + np.clip(dev, -cap, cap)
    print(f"  winsor dev@q{q}: cap={cap:.2f}  RMSE={r(pred):.4f}")
dev=bl-wmed; cap=np.quantile(np.abs(dev),0.95); pred=wmed+np.clip(dev,-cap,cap)
screen(pred, bl, "winsor q0.95 vs blend")

# ============================================================ S4: tail-RMSE-aware blend (down-weight on worst)
print("="*72, "\nS4. (control) what does the RMSE-opt blend already do to the tail?")
rp=H.perwell_rmse(bl_hl,t,well); rs=H.perwell_rmse(stack,t,well); ru=H.perwell_rmse(u2,t,well)
worst=rs.sort_values(ascending=False).index[:50]
print(f"  on worst-50 stack wells: stack={np.sqrt((rs[worst]**2).mean()):.2f} u2={np.sqrt((ru[worst]**2).mean()):.2f} blend={np.sqrt((rp[worst]**2).mean()):.2f}")
print("done.")
