"""
Adversarial leak audit for exp211 winner honest-CV pipeline.
Independent of blend_lib8 for the core checks. Recomputes everything from per_well8.csv.

Winner = anchor selector_decorr(r=0.35) + gate dis_decorr_combined + UK rescue (alpha=1,tau=1),
grouped-tw 5-fold OOF. Claim: honest CV 9.5710, leak-free.
"""
import os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
df = pd.read_csv(os.path.join(HERE, 'per_well8.csv'))
ARMS = ['base','combined','beam','selector','pers','uk','stiff','selector_decorr']
IDX = {a:i for i,a in enumerate(ARMS)}; NA=8
W=len(df); n=df['n'].to_numpy(np.int64); Ntot=int(n.sum())

# Gram
G=np.zeros((W,NA,NA))
for i in range(NA):
    for j in range(i,NA):
        v=df[f'g_{i}_{j}'].to_numpy(float); G[:,i,j]=v; G[:,j,i]=v
# stored sumerr (per-arm sum of residuals over eval points): se_a = sum_p (pred_a - true)
SE=np.stack([df[f'se_{a}'].to_numpy(float) for a in ARMS],axis=1)  # (W,NA)

def vec(**kw):
    v=np.zeros(NA)
    for a,x in kw.items(): v[IDX[a]]=x
    return v

def sse_of(w, Gmat=G):
    if w.ndim==1: return np.einsum('a,wab,b->w', w, Gmat, w)
    return np.einsum('wa,wab,wb->w', w, Gmat, w)

def pooled(w, Gmat=G):
    return float(np.sqrt(max(sse_of(w,Gmat).sum(),0.0)/Ntot))

# ------------------------------------------------------------------ folds (tw)
grp=pd.read_csv(os.path.join(ROOT,'EXP','exp019','cache_well_stats.csv'))[['wid','typewell_group']]
grp['wid']=grp['wid'].astype(str)
gmap=dict(zip(grp.wid,grp.typewell_group.fillna(-1).astype(int)))
group=np.array([gmap.get(str(w_),-1) for w_ in df['wid'].astype(str)])
groups=sorted(set(int(x) for x in group))
gfold={gg:i%5 for i,gg in enumerate(groups)}
folds=np.array([gfold[int(x)] for x in group],np.int64)

# ------------------------------------------------------------------ gate signal (leak-free RMS between two affine preds)
def dis_sig(dvec, Gmat=G):
    Dab=np.einsum('a,wab,b->w', dvec, Gmat, dvec)
    return np.sqrt(np.maximum(Dab,0)/np.maximum(n,1))

def rescue(sig, anchor, alpha=1.0, tau=1.0, Gmat=G, return_w=False):
    uk=vec(uk=1.0); Wm=np.zeros((W,NA)); gall=np.zeros(W)
    for te in sorted(set(folds.tolist())):
        tr=folds!=te; teM=folds==te
        mu=sig[tr].mean(); sd=sig[tr].std()+1e-9
        z=(sig[teM]-mu)/sd; g=np.clip(alpha*(z-tau),0,1)
        Wm[teM]=(1-g)[:,None]*anchor[None,:]+g[:,None]*uk[None,:]; gall[teM]=g
    p=pooled(Wm,Gmat)
    return (p,Wm,gall) if return_w else p

# ============================================================ (a) Sum(d)=0
decorr=vec(base=0.65,stiff=0.35)
comb=vec(combined=1.0)
d_bc=vec(base=1.0)-comb
d_dc=decorr-comb
print("=== (a) gate direction sums (must be exactly 0 for truth to cancel) ===")
print(f"  decorr_vec sum          = {decorr.sum():+.17g}")
print(f"  combined_onehot sum     = {comb.sum():+.17g}")
print(f"  Sum(d) base-combined    = {d_bc.sum():+.3e}")
print(f"  Sum(d) decorr-combined  = {d_dc.sum():+.3e}")
print(f"  d_dc components         = {dict(zip(ARMS, np.round(d_dc,4)))}")

# ============================================================ (d) algebraic linearity of selector_decorr_vec
DECORR_R=0.35
def selector_decorr_vec(r):
    t=r/DECORR_R; w=np.zeros(NA)
    w[IDX['selector']]=1.0-t; w[IDX['selector_decorr']]=t; return w
print("\n=== (d) selector_decorr_vec linearity ===")
v0=selector_decorr_vec(0.0); v35=selector_decorr_vec(0.35)
print(f"  vec(0.0)  == onehot(selector)         : {np.array_equal(v0, vec(selector=1.0))}  -> {np.round(v0,6)}")
print(f"  vec(0.35) == onehot(selector_decorr)  : {np.array_equal(v35, vec(selector_decorr=1.0))}  -> {np.round(v35,6)}")
# both must be affine (sum to 1)
for r in [0.0,0.1,0.2,0.35,0.5]:
    print(f"    r={r:.2f}  sum(vec)={selector_decorr_vec(r).sum():.12f}")

# ============================================================ reproduce winner & Blend C
sig_bc=dis_sig(d_bc); sig_dc=dis_sig(d_dc)
sel=vec(selector=1.0); sd035=vec(selector_decorr=1.0)
p_sel=pooled(sel)
p_bc=rescue(sig_bc, sel)
p_useronly=rescue(sig_bc, sd035)
p_win,Wwin,gwin=rescue(sig_dc, sd035, return_w=True)
print("\n=== reproduce headline numbers ===")
print(f"  selector standalone      = {p_sel:.4f}  (expect 10.1683)")
print(f"  Blend C (sel+base_comb)  = {p_bc:.4f}  (expect 9.7727)")
print(f"  user-only (sd035+base_c) = {p_useronly:.4f}")
print(f"  WINNER (sd035+decorr_c)  = {p_win:.4f}  (expect 9.5710)")
print(f"  winner - Blend C         = {p_win-p_bc:+.4f}")
print(f"  #wells gate>0 (base_c)   = {int((rescue(sig_bc,sel,return_w=True)[2]>0).sum())}")
print(f"  #wells gate>0 (decorr_c) = {int((gwin>0).sum())}")

# ============================================================ (b)/leak: PER-WELL TRUTH-SHIFT INVARIANCE
# Simulate adversarial truth perturbation: new_true_w = true_w + c_w (constant within well w).
# Then residual R'_a = R_a - c_w  =>  G'[a,b] = G[a,b] - c_w*(se_a+se_b) + n_w*c_w^2 ;  se'_a = se_a - n_w*c_w
# This uses ONLY stored G + se (se_a = sum_p R_a). It lets us MOVE THE TRUTH and watch the pipeline.
def shifted_G(c):  # c: (W,) per-well shift
    Gp=G.copy()
    for a in range(NA):
        for b in range(NA):
            Gp[:,a,b]=G[:,a,b]-c*(SE[:,a]+SE[:,b])+n*c*c
    return Gp

rng=np.random.default_rng(7)
print("\n=== (leak test) per-well truth-shift invariance of gate & OOF weights ===")
print("  If ANY test well's own truth leaked into its blend weight, shifting that")
print("  well's truth would change its gate/weight. We shift ALL wells' truth and check.")
max_gate_delta=0.0; max_w_delta=0.0; metric_moves=[]
for trial in range(5):
    c=rng.normal(0, 20.0, size=W)          # arbitrary per-well truth shifts, up to ~tens of ft
    Gp=shifted_G(c)
    # recompute gate signal on shifted truth
    sig_dc_p=dis_sig(d_dc, Gp)
    p_win_p,Wwin_p,gwin_p=rescue(sig_dc_p, sd035, Gmat=Gp, return_w=True)
    gate_delta=np.max(np.abs(sig_dc_p-sig_dc))
    w_delta=np.max(np.abs(Wwin_p-Wwin))
    metric_moves.append(p_win_p-p_win)
    max_gate_delta=max(max_gate_delta,gate_delta); max_w_delta=max(max_w_delta,w_delta)
print(f"  max |gate signal change| over 5 random truth-shifts = {max_gate_delta:.3e}  (0 => leak-free gate)")
print(f"  max |OOF weight change|   over 5 random truth-shifts = {max_w_delta:.3e}  (0 => weights carry no truth)")
print(f"  pooled RMSE change per trial (SHOULD move; metric depends on truth):")
print(f"    {np.round(metric_moves,4)}")

# sanity: verify shifted_G reproduces a legitimately truth-dependent quantity change:
# standalone selector pooled must move under truth shift (it does depend on truth)
c=rng.normal(0,20.0,size=W); Gp=shifted_G(c)
print(f"  selector pooled: base={pooled(sel):.4f}  shifted={pooled(sel,Gp):.4f}  (moves => shift is real)")

# ============================================================ prove gate cancellation algebraically on the data
# dis_sig(d) with sum(d)=0 must equal RMS of (d . preds) which contains NO true.
# Cross-check: dᵀG'd - dᵀGd should be identically 0 for sum(d)=0 (any c). Report the residual.
c=rng.normal(0,50.0,size=W); Gp=shifted_G(c)
lhs=np.einsum('a,wab,b->w', d_dc, Gp, d_dc)
rhs=np.einsum('a,wab,b->w', d_dc, G, d_dc)
print(f"\n=== algebraic cancellation on real data ===")
print(f"  max |dᵀG'd - dᵀGd| for sum(d)=0, big shift c~N(0,50): {np.max(np.abs(lhs-rhs)):.3e}")
# and confirm a NON-zero-sum direction WOULD change (control): d_bad sums to 1
d_bad=vec(base=1.0)  # sum=1
lhs2=np.einsum('a,wab,b->w', d_bad, Gp, d_bad); rhs2=np.einsum('a,wab,b->w', d_bad, G, d_bad)
print(f"  control: sum(d)=1 direction changes under shift: max|Δ| = {np.max(np.abs(lhs2-rhs2)):.3e} (nonzero => test is live)")
