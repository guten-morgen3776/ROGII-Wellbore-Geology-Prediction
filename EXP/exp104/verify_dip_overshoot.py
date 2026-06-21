import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
err_raw   = P['err_raw']
drift_raw = P['drift_raw']
drift_true= P['drift_true']
h         = P['h']
md        = P['md_from_ps']
eucl      = P['eucl']
frac      = P['frac_along']

ex = h > 0
print(f"n_total={len(h)}  n_extrap={ex.sum()}  frac_extrap={ex.mean():.4f}")

# ---- 1. reproduce analyst's headline ----
c_all = np.corrcoef(err_raw[ex], drift_raw[ex])[0,1]
print(f"\n[reproduce] corr(err_raw, drift_raw) extrap-all = {c_all:.4f}  (analyst +0.527)")

# same-sign overshoot fraction: predicted drift and error same sign
same_sign = np.mean(np.sign(err_raw[ex]) == np.sign(drift_raw[ex]))
print(f"[reproduce] same-sign(err_raw,drift_raw) frac = {same_sign:.4f}  (analyst 41.3%)")

# BAD subset: define as worst-error extrap points. Analyst said BAD +0.441.
# Try a few BAD defs.
ae = np.abs(err_raw[ex])
for q in [0.5, 0.75, 0.9]:
    thr = np.quantile(ae, q)
    bad = ae >= thr
    cb = np.corrcoef(err_raw[ex][bad], drift_raw[ex][bad])[0,1]
    print(f"[reproduce] BAD=|err|>=q{q:.2f}({thr:.1f}ft): corr={cb:.4f}  n={bad.sum()}")

# ---- 2. WHAT IS DRIFT OVERSHOOT vs LEVEL?  Decompose ----
# If dip overshoot: err_raw should track (drift_raw - drift_true) i.e. prediction
# overshot the TRUE drift. err_raw = rawuk-true = (anchor+drift_raw)-(anchor+drift_true)
#                                  = drift_raw - drift_true   EXACTLY (identity!)
ident = err_raw - (drift_raw - drift_true)
print(f"\n[identity check] err_raw == drift_raw - drift_true ?  max|diff|={np.abs(ident).max():.6e}")
# So corr(err_raw, drift_raw) = corr(drift_raw - drift_true, drift_raw).
# This is HIGH whenever var(drift_raw) >> var(drift_true) (i.e. UK moves a lot, truth flat).
print(f"  std(drift_raw)[ex]  = {drift_raw[ex].std():.3f}")
print(f"  std(drift_true)[ex] = {drift_true[ex].std():.3f}")
print(f"  std(err_raw)[ex]    = {err_raw[ex].std():.3f}")
print(f"  corr(drift_raw,drift_true)[ex] = {np.corrcoef(drift_raw[ex],drift_true[ex])[0,1]:.4f}")

# CONFOUND #1: positive corr is partly TAUTOLOGICAL. err_raw CONTAINS drift_raw.
# Decompose err_raw variance: drift_raw vs -drift_true contributions.
var_e = np.var(err_raw[ex])
cov_dr = np.cov(err_raw[ex], drift_raw[ex])[0,1]
cov_dt = np.cov(err_raw[ex], -drift_true[ex])[0,1]
print(f"  Var(err)={var_e:.2f}; Cov(err,drift_raw)={cov_dr:.2f}; Cov(err,-drift_true)={cov_dt:.2f}")
print(f"  -> share of err variance from drift_raw = {cov_dr/var_e:.3f}, from -drift_true = {cov_dt/var_e:.3f}")

# ---- 3. The REAL test of dip OVERSHOOT mechanism ----
# Overshoot = prediction moved in the SAME direction as truth but TOO FAR.
# That requires sign(drift_raw)==sign(drift_true) AND |drift_raw|>|drift_true|.
exr = drift_raw[ex]; ext = drift_true[ex]; exe = err_raw[ex]
overshoot = (np.sign(exr)==np.sign(ext)) & (np.abs(exr)>np.abs(ext)) & (np.abs(ext)>1e-6)
wrongdir  = (np.sign(exr)!=np.sign(ext)) & (np.abs(ext)>1e-6)  # predicted opposite dir
undershoot= (np.sign(exr)==np.sign(ext)) & (np.abs(exr)<=np.abs(ext)) & (np.abs(ext)>1e-6)
print(f"\n[mechanism, among extrap w/ true drift!=0]")
print(f"  TRUE overshoot (same dir, too far) = {overshoot.mean():.4f}")
print(f"  WRONG direction                    = {wrongdir.mean():.4f}")
print(f"  undershoot (same dir, not far enuf)= {undershoot.mean():.4f}")
# share of squared error from each
sse_tot = np.sum(exe**2)
print(f"  SSE share overshoot={np.sum(exe[overshoot]**2)/sse_tot:.3f}  wrongdir={np.sum(exe[wrongdir]**2)/sse_tot:.3f}  undershoot={np.sum(exe[undershoot]**2)/sse_tot:.3f}")

# ---- 4. CONFOUND: is corr(err,drift_raw) just because truth is ~flat (drift_true~0)? ----
# Stratify by |drift_true|. If overshoot is the real mechanism, corr should hold even where truth DOES move.
print(f"\n[stratify by |drift_true| -- partial out the 'truth is flat' confound]")
absdt = np.abs(ext)
edges = [0, 5, 15, 40, 1e9]
for lo,hi in zip(edges[:-1], edges[1:]):
    m = (absdt>=lo)&(absdt<hi)
    if m.sum()<100: continue
    cc = np.corrcoef(exe[m], exr[m])[0,1]
    # also corr of err vs drift_true (does pred track truth at all?)
    ct = np.corrcoef(exe[m], ext[m])[0,1]
    print(f"  |drift_true| in [{lo},{hi}): n={m.sum():8d}  corr(err,drift_raw)={cc:+.3f}  corr(err,drift_true)={ct:+.3f}  meanSSE_pt={np.mean(exe[m]**2):.1f}")

# ---- 5. partial corr controlling for drift_true ----
# corr(err_raw, drift_raw | drift_true).  err contains -drift_true, so this is informative.
def pcorr(a,b,c):
    # residualize a,b on c
    A=np.c_[np.ones_like(c),c]
    ra=a-A@np.linalg.lstsq(A,a,rcond=None)[0]
    rb=b-A@np.linalg.lstsq(A,b,rcond=None)[0]
    return np.corrcoef(ra,rb)[0,1]
pc = pcorr(exe, exr, ext)
print(f"\n[partial] corr(err_raw, drift_raw | drift_true)[ex] = {pc:.4f}")
# After removing drift_true, err_raw = drift_raw + const (identity), so this MUST -> ~1.0 (tautology exposed)

# ---- 6. linear-growth-with-distance test (dip overshoot => error grows with md) ----
print(f"\n[distance growth: dip overshoot => |err| grows linearly with md_from_ps]")
mdx = md[ex]
for lo,hi in [(0,500),(500,1000),(1000,2000),(2000,1e9)]:
    m=(mdx>=lo)&(mdx<hi)
    if m.sum()<100: continue
    print(f"  md[{lo},{hi}): n={m.sum():8d} mean|err|={np.mean(np.abs(exe[m])):.2f} mean|drift_raw|={np.mean(np.abs(exr[m])):.2f} mean|drift_true|={np.mean(np.abs(ext[m])):.2f}")

# ---- figure ----
fig,axs=plt.subplots(2,2,figsize=(13,10))
ax=axs[0,0]
idx=np.random.RandomState(0).choice(ex.sum(), 40000, replace=False)
ax.scatter(exr[idx], exe[idx], s=2, alpha=.15)
ax.set_xlabel("drift_raw (予測した構造変化)"); ax.set_ylabel("err_raw (符号付き誤差)")
ax.set_title(f"corr={c_all:.3f}  (err=drift_raw-drift_true 恒等式)")
ax.axhline(0,c='k',lw=.5); ax.axvline(0,c='k',lw=.5)
ax=axs[0,1]
ax.scatter(ext[idx], exr[idx], s=2, alpha=.15, c='C1')
lim=np.percentile(np.abs(np.r_[ext,exr]),99)
ax.plot([-lim,lim],[-lim,lim],'k--',lw=1)
ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
ax.set_xlabel("drift_true"); ax.set_ylabel("drift_raw")
ax.set_title(f"予測 vs 真の構造変化  corr={np.corrcoef(ext,exr)[0,1]:.3f}")
ax=axs[1,0]
cats=['overshoot','wrongdir','undershoot']
vals=[overshoot.mean(),wrongdir.mean(),undershoot.mean()]
sse=[np.sum(exe[overshoot]**2)/sse_tot,np.sum(exe[wrongdir]**2)/sse_tot,np.sum(exe[undershoot]**2)/sse_tot]
x=np.arange(3); w=.35
ax.bar(x-w/2,vals,w,label='点割合')
ax.bar(x+w/2,sse,w,label='SSE割合')
ax.set_xticks(x); ax.set_xticklabels(cats); ax.legend()
ax.set_title("外挿・真ドリフト≠0 での機序内訳")
ax=axs[1,1]
bins=[0,5,15,40,200]
cc=[]; lbl=[]
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(absdt>=lo)&(absdt<hi)
    if m.sum()<100: continue
    cc.append(np.corrcoef(exe[m],exr[m])[0,1]); lbl.append(f"[{lo},{hi})")
ax.bar(range(len(cc)),cc)
ax.set_xticks(range(len(cc))); ax.set_xticklabels(lbl)
ax.set_ylabel("corr(err,drift_raw)"); ax.set_title("|drift_true|層別: 真が動く所でも相関残るか")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_dip_overshoot.png", dpi=110)
print("\nsaved fig")
