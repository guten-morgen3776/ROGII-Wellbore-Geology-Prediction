import numpy as np
import pandas as pd

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h   = P['h']
er  = P['err_raw']
ef  = P['err_fin']
eucl= P['eucl']
fl  = P['err_flat']

ex = h > 0
hh = h[ex]
er_e = er[ex]; ef_e = ef[ex]; eucl_e = eucl[ex]; fl_e = fl[ex]

# ---- 1) Reproduce analyst exactly ----
m_far = hh >= 2000
print("=== Reproduce analyst (extrapolation only, h>0) ===")
print("h>=2000: n=%d  MAE raw=%.4f  fin=%.4f" % (m_far.sum(),
      np.abs(er_e[m_far]).mean(), np.abs(ef_e[m_far]).mean()))

m_near_e = hh < 200
print("h<200 (within extrap h>0): n=%d  MAE raw=%.4f  fin=%.4f" % (m_near_e.sum(),
      np.abs(er_e[m_near_e]).mean(), np.abs(ef_e[m_near_e]).mean()))

m_near_all = h < 200
print("h<200 (ALL pts incl interior): n=%d  MAE raw=%.4f  fin=%.4f" % (m_near_all.sum(),
      np.abs(er[m_near_all]).mean(), np.abs(ef[m_near_all]).mean()))

# ---- 2) full ladder over h bins (extrapolation) ----
print("\n=== MAE ladder over h (extrapolation h>0) ===")
edges = [0,50,200,500,1000,2000,4000,1e9]
for a,b in zip(edges[:-1], edges[1:]):
    mm = (hh>=a)&(hh<b)
    if mm.sum()==0: continue
    print("h[%6g,%6g): n=%8d  raw=%7.3f fin=%7.3f flat=%7.3f  gain(raw-fin)=%+.3f"%(
        a,b,mm.sum(), np.abs(er_e[mm]).mean(), np.abs(ef_e[mm]).mean(),
        np.abs(fl_e[mm]).mean(), np.abs(er_e[mm]).mean()-np.abs(ef_e[mm]).mean()))

# ---- 3) CONFOUND: damp is driven by eucl, not h ----
print("\n=== CONFOUND: damp driven by eucl, not h. corr(h,eucl) ===")
print("Pearson corr(h, eucl) over extrap = %.4f" % np.corrcoef(hh, eucl_e)[0,1])

print("\n=== Within h>=2000, split by eucl tertiles ===")
sub_er=er_e[m_far]; sub_ef=ef_e[m_far]; sub_eu=eucl_e[m_far]
qs = np.quantile(sub_eu,[0,1/3,2/3,1.0])
for i in range(3):
    mm=(sub_eu>=qs[i])&(sub_eu<=qs[i+1]) if i==2 else (sub_eu>=qs[i])&(sub_eu<qs[i+1])
    print("eucl[%.0f,%.0f): n=%d raw=%.3f fin=%.3f gain=%+.3f"%(
        qs[i],qs[i+1],mm.sum(),np.abs(sub_er[mm]).mean(),np.abs(sub_ef[mm]).mean(),
        np.abs(sub_er[mm]).mean()-np.abs(sub_ef[mm]).mean()))

print("\n=== Cross-tab eucl x (h>=2000?) , extrapolation ===")
for ea,eb in [(0,500),(500,2000),(2000,1e9)]:
    me=(eucl_e>=ea)&(eucl_e<eb)
    for lab,mh in [("h<2000",~m_far),("h>=2000",m_far)]:
        mm=me&mh
        if mm.sum()<50:
            print("eucl[%g,%g) %s: n=%d (skip)"%(ea,eb,lab,mm.sum())); continue
        print("eucl[%5g,%6g) %-8s: n=%8d raw=%7.3f fin=%7.3f gain=%+.3f"%(
            ea,eb,lab,mm.sum(),np.abs(er_e[mm]).mean(),np.abs(ef_e[mm]).mean(),
            np.abs(er_e[mm]).mean()-np.abs(ef_e[mm]).mean()))

# ---- 4) near-distance harm distribution ----
print("\n=== Near harm detail (h<200 within extrap) ===")
diff = np.abs(ef_e[m_near_e]) - np.abs(er_e[m_near_e])  # +=fin worse
print("mean(|fin|-|raw|)=%.4f  median=%.4f  frac fin worse=%.3f"%(
    diff.mean(), np.median(diff), (diff>0).mean()))

# ---- 5) mechanism: signed errors far ----
print("\n=== Mechanism at h>=2000: signed errors ===")
print("raw signed: mean=%.3f median=%.3f   fin signed: mean=%.3f median=%.3f"%(
    er_e[m_far].mean(), np.median(er_e[m_far]), ef_e[m_far].mean(), np.median(ef_e[m_far])))

# ---- 6) tails far ----
print("\n=== |err| tails h>=2000 ===")
for q in [50,90,99]:
    print(" p%d raw=%.2f fin=%.2f"%(q, np.percentile(np.abs(er_e[m_far]),q),
                                     np.percentile(np.abs(ef_e[m_far]),q)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib

fig,ax=plt.subplots(1,2,figsize=(12,4.5))
cs=[]; rs=[]; fs=[]
for a,b in zip(edges[:-1],edges[1:]):
    mm=(hh>=a)&(hh<b)
    if mm.sum()==0: continue
    cs.append('%g-%g'%(a,b)); rs.append(np.abs(er_e[mm]).mean()); fs.append(np.abs(ef_e[mm]).mean())
x=np.arange(len(rs))
ax[0].plot(x,rs,'o-',label='raw'); ax[0].plot(x,fs,'s-',label='final(damp)')
ax[0].axhline(np.abs(fl_e).mean(),ls='--',c='gray',label='flat(extrap全体)')
ax[0].set_xticks(x); ax[0].set_xticklabels(cs,rotation=45,fontsize=7)
ax[0].set_xlabel('h bin (ft)'); ax[0].set_ylabel('MAE'); ax[0].legend()
ax[0].set_title('外挿距離hごとMAE: dampはh>2000で救出')
idx=np.random.RandomState(0).choice(hh.size,min(20000,hh.size),replace=False)
ax[1].scatter(hh[idx],eucl_e[idx],s=2,alpha=0.2)
ax[1].set_xlabel('h (凸包外距離)'); ax[1].set_ylabel('eucl (anchor距離)')
ax[1].set_title('交絡: h vs eucl corr=%.2f'%np.corrcoef(hh,eucl_e)[0,1])
plt.tight_layout()
plt.savefig("EXP/exp104/verify_damp_claim.png",dpi=110)
print("\nsaved fig")
