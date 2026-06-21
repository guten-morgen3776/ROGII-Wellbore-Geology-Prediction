import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
md = P["md_from_ps"].astype(np.float64)
h = P["h"].astype(np.float64)
eucl = P["eucl"].astype(np.float64)
aerr = np.abs(P["err_fin"].astype(np.float64))
N = md.size
print(f"N={N}")

# --- replicate (independent code path) ---
A = np.column_stack([md, np.ones(N)])
sl, ic = np.linalg.lstsq(A, aerr, rcond=None)[0]
print(f"[uni |fin|~md] slope/1000={sl*1000:.4f} intercept={ic:.4f}")

# --- CONFOUND: md is a proxy for going outside the hull (extrapolation h>0) and for eucl ---
print("\n--- correlations ---")
print(f"corr(md,h)    ={np.corrcoef(md,h)[0,1]:.4f}")
print(f"corr(md,eucl) ={np.corrcoef(md,eucl)[0,1]:.4f}")
print(f"corr(md,|fin|)={np.corrcoef(md,aerr)[0,1]:.4f}")
print(f"corr(h,|fin|) ={np.corrcoef(h,aerr)[0,1]:.4f}")
print(f"frac extrap h>0 = {(h>0).mean():.4f}")

# --- multiple regression |fin| ~ md + h : does md slope survive controlling h? ---
A3 = np.column_stack([md, h, np.ones(N)])
c = np.linalg.lstsq(A3, aerr, rcond=None)[0]
print(f"\n[multi |fin|~md+h] md coef/1000={c[0]*1000:.4f}  h coef/1000={c[1]*1000:.4f}  int={c[2]:.4f}")
print(f"  univariate md was {sl*1000:.4f}/1000  -> md coef change after adding h")

# --- stratify by hull side ---
print("\n--- md slope stratified by hull side ---")
for nm, sel in [("interior h<=0", h<=0), ("extrap h>0", h>0)]:
    Am = np.column_stack([md[sel], np.ones(sel.sum())])
    s,i = np.linalg.lstsq(Am, aerr[sel], rcond=None)[0]
    print(f"  {nm}: n={sel.sum():>9} frac={sel.mean():.3f} slope/1000={s*1000:8.4f} int={i:7.4f} mean|fin|={aerr[sel].mean():.3f}")

# --- partial: md slope WITHIN h-strata (hold extrapolation ~fixed) ---
print("\n--- md slope within h-strata (control extrapolation) ---")
hb = [(-1e9,-200),(-200,-50),(-50,0),(0,50),(50,200),(200,1000),(1000,1e9)]
sv=[]; labs=[]; vals=[]
for lo,hi in hb:
    sel=(h>=lo)&(h<hi)
    n=sel.sum()
    if n<2000 or md[sel].std()<1e-6:
        print(f"  h[{lo:.0f},{hi:.0f}) n={n} skip"); continue
    Am=np.column_stack([md[sel],np.ones(n)])
    s,_=np.linalg.lstsq(Am,aerr[sel],rcond=None)[0]
    sv.append(s*1000); labs.append(f"{lo:.0f}~{hi:.0f}"); vals.append(s*1000)
    print(f"  h[{lo:.0f},{hi:.0f}) n={n:>9} slope/1000={s*1000:8.4f} mean|fin|={aerr[sel].mean():.3f}")
print(f"  median within-h md slope/1000 = {np.median(sv):.4f}  (vs uni {sl*1000:.4f})")
print(f"  range within-h md slope = [{min(sv):.4f}, {max(sv):.4f}]")

# fig
fig,ax=plt.subplots(1,2,figsize=(13,5))
edges=np.arange(0,md.max()+100,100); ctr=(edges[:-1]+edges[1:])/2
for nm,sel,co in [("interior h<=0",h<=0,'C0'),("extrap h>0",h>0,'C3')]:
    bm=[]; bc=[]
    for b in range(len(edges)-1):
        mk=sel&(md>=edges[b])&(md<edges[b+1])
        if mk.sum()>=30: bm.append(aerr[mk].mean()); bc.append(ctr[b])
    ax[0].plot(bc,bm,'o-',ms=3,color=co,label=nm)
ax[0].set_xlabel("md_from_ps(ft)"); ax[0].set_ylabel("mean|err_fin|")
ax[0].set_title("MD依存を hull側で層別 (交絡分離)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].axhline(sl*1000,color='r',ls='--',label=f"全体 {sl*1000:.3f}")
ax[1].bar(labs,vals); ax[1].set_xlabel("h層"); ax[1].set_ylabel("md slope /1000ft")
ax[1].set_title("h層内 md傾き (制御後も残るか)"); ax[1].legend(); ax[1].tick_params(axis='x',rotation=45)
fig.tight_layout(); fig.savefig("EXP/exp104/verify_lingrowth_confound.png",dpi=110)
print("saved fig")
