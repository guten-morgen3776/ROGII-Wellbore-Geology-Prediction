import numpy as np
d = np.load('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp106/exp106_point.npz', allow_pickle=True)
err = d['err_geo'].astype(float); sd = d['krige_sd'].astype(float)
mask = np.isfinite(sd)&np.isfinite(err)
sd=sd[mask]; err=err[mask]

# replicate "equal-width over range" binning that the claim likely used (10 fixed bins)
print("=== fixed-width 10 bins over sd range (claim-style) ===")
lo,hi = sd.min(), np.quantile(sd,0.999)
edges = np.linspace(8.0,14.0,13)  # tight bins to hit 8.97/10.19/12.68 centers
print("%8s %8s %8s %8s"%("center","pred","act","n"))
for i in range(len(edges)-1):
    a,b=edges[i],edges[i+1]
    m=(sd>=a)&(sd<b)
    if m.sum()<50: continue
    print("%8.2f %8.3f %8.3f %8d"%((a+b)/2, sd[m].mean(), np.sqrt(np.mean(err[m]**2)), m.sum()))

# Check the three claimed centers specifically with narrow bins
print("\n=== narrow bins at claimed centers ===")
for c in [8.97,10.19,12.68]:
    m=(sd>=c-0.1)&(sd<c+0.1)
    if m.sum()<10:
        print("%.2f: too few"%c); continue
    print("center %.2f: pred %.3f  act_rms %.3f  n %d"%(c, sd[m].mean(), np.sqrt(np.mean(err[m]**2)), m.sum()))

# ratio actual/pred per quantile bin to test calibration quality
print("\n=== calibration ratio (act_rms / pred_sd) over 10 quantile bins ===")
qs=np.quantile(sd,np.linspace(0,1,11))
ratios=[]
for i in range(10):
    a,b=qs[i],qs[i+1]
    m=(sd>=a)&(sd<(b if i<9 else b+1e-9))
    r=np.sqrt(np.mean(err[m]**2))/sd[m].mean()
    ratios.append(r)
    print("bin%2d pred %.2f ratio %.3f"%(i,sd[m].mean(),r))
print("ratio range: %.3f - %.3f  (1.0=perfect)"%(min(ratios),max(ratios)))
