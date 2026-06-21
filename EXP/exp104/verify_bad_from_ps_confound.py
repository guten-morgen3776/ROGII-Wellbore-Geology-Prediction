import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
W = pd.read_pickle("EXP/exp104/exp104_well.pkl")

wid = P["wid"]; md = P["md_from_ps"]; err_fin = P["err_fin"]
h = P["h"]; eucl = P["eucl"]

# ---------- Independent reproduction from POINT data ----------
order = np.argsort(wid, kind="stable")
sw=wid[order]; sm=md[order]; se=err_fin[order]; shh=h[order]; seu=eucl[order]
uniq, st = np.unique(sw, return_index=True)
en = np.append(st[1:], len(sw))

rows=[]
for w,a,b in zip(uniq,st,en):
    m=sm[a:b]; e=se[a:b]; hh=shh[a:b]; eu=seu[a:b]
    af = np.abs(e[m <= m.min()+100]).mean()
    al = np.abs(e[m >= m.max()-100]).mean()
    rows.append((w, b-a, af, al, np.sqrt(np.mean(e**2)),
                 np.mean(hh>0), hh.max(), eu.mean(), e.mean()))
D=pd.DataFrame(rows,columns=["wid","n","af100","al100","rmse_fin","frac_extrap","max_h","eucl_mean","mean_err"]).set_index("wid")

bad = D[D["af100"]>3.0]
print("=== INDEPENDENT REPRODUCTION (point-derived, |first100|>3ft) ===")
print("n =", len(bad))
print("mean |first100| =", round(bad["af100"].mean(),3))
print("mean |last100|  =", round(bad["al100"].mean(),3))
print("mean rmse_fin   =", round(bad["rmse_fin"].mean(),3))
mask=np.isin(wid,bad.index.values)
print("pooled rmse_fin =", round(np.sqrt(np.mean(err_fin[mask]**2)),3),"over",int(mask.sum()),"pts")

print("\nThe", len(bad), "bad-from-PS wells:")
print(bad[["n","af100","al100","rmse_fin","frac_extrap","max_h"]].round(2).to_string())

# ---------- Is "bad-from-PS" == "catastrophic tail"? ----------
print("\n=== Top-12 wells by rmse_fin (the catastrophic tail) ===")
top=D.sort_values("rmse_fin",ascending=False).head(12)
for w,r in top.iterrows():
    flag="BAD_FROM_PS" if r["af100"]>3 else "late"
    print(f"  {w}: af100={r['af100']:6.2f} al100={r['al100']:6.2f} rmse={r['rmse_fin']:6.2f} fe={r['frac_extrap']:.2f} maxh={r['max_h']:5.0f} [{flag}]")

# ---------- KEY SKEPTIC TEST: does error GROW within bad wells? ----------
print("\n=== Within bad wells: first100 vs last100 ===")
print("mean |first100| =", round(bad["af100"].mean(),3))
print("mean |last100|  =", round(bad["al100"].mean(),3))
print("mean growth (last-first) =", round((bad["al100"]-bad["af100"]).mean(),3))
print("ratio last/first =", round(bad["al100"].mean()/bad["af100"].mean(),2))

# SSE split first100 vs rest within bad wells
badset=set(bad.index.values)
ssf=0;nf=0;ssr=0;nr=0
for w,a,b in zip(uniq,st,en):
    if w not in badset: continue
    m=sm[a:b]; e=se[a:b]; fm=m<=m.min()+100
    ssf+=np.sum(e[fm]**2);nf+=fm.sum(); ssr+=np.sum(e[~fm]**2);nr+=(~fm).sum()
print("\nSSE split within bad wells:")
print("  first100: rmse=%.2f n=%d" % (np.sqrt(ssf/nf),nf))
print("  rest    : rmse=%.2f n=%d" % (np.sqrt(ssr/nr),nr))
print("  first100 share of total SSE = %.1f%%" % (100*ssf/(ssf+ssr)))

# ---------- CONFOUND: is bad-from-PS just extrapolation? ----------
print("\n=== CONFOUND: extrapolation profile ===")
good=D[D["af100"]<=3.0]
print("bad : frac_extrap=%.3f max_h=%5.0f eucl_mean=%.0f" % (bad["frac_extrap"].mean(),bad["max_h"].mean(),bad["eucl_mean"].mean()))
print("good: frac_extrap=%.3f max_h=%5.0f eucl_mean=%.0f" % (good["frac_extrap"].mean(),good["max_h"].mean(),good["eucl_mean"].mean()))
# how many bad wells start INTERIOR (h_start<0)?  -> use point: h at first md pt
print("\nbad wells: h at the very first eval pt (h_start) vs whether already wrong:")
for w,a,b in zip(uniq,st,en):
    if w not in badset: continue
    m=sm[a:b]; hh=shh[a:b]; e=se[a:b]
    fi=np.argmin(m)
    print(f"  {w}: h_start={hh[fi]:+7.1f} err_at_start={e[fi]:+7.2f} frac_extrap={np.mean(hh>0):.2f}")

# ---------- Confound control: do bad-from-PS wells stay bad even at interior pts? ----------
# restrict bad-well points to INTERIOR (h<0) only and measure rmse there
print("\n=== Control: bad-well error on INTERIOR (h<0) pts only ===")
bm = mask & (h<0)
if bm.sum()>0:
    print("interior pts in bad wells: n=%d rmse_fin=%.2f" % (bm.sum(), np.sqrt(np.mean(err_fin[bm]**2))))
else:
    print("no interior pts in bad wells")
bm2 = mask & (h>0)
print("extrap pts in bad wells:   n=%d rmse_fin=%.2f" % (bm2.sum(), np.sqrt(np.mean(err_fin[bm2]**2)) if bm2.sum() else float('nan')))

# ---------- FIGURE ----------
fig,axs=plt.subplots(1,2,figsize=(13,5))
ax=axs[0]
ax.scatter(D["af100"],D["al100"],s=8,alpha=.3,c="gray",label="all wells")
ax.scatter(bad["af100"],bad["al100"],s=40,c="red",label="bad-from-PS (|first100|>3)")
ax.axvline(3,ls="--",c="k"); ax.plot([0,40],[0,40],ls=":",c="b")
ax.set_xlabel("|err_fin| first100 (ft)"); ax.set_ylabel("|err_fin| last100 (ft)")
ax.set_title("first100 vs last100：尾は最初から悪いか後で離れるか")
ax.legend()
ax=axs[1]
# err vs md_from_ps for bad wells
for w,a,b in zip(uniq,st,en):
    if w not in badset: continue
    m=sm[a:b]; e=se[a:b]
    o=np.argsort(m)
    ax.plot(m[o],e[o],alpha=.7,lw=1)
ax.axhline(0,c="k",lw=.5)
ax.set_xlabel("md_from_ps (ft)"); ax.set_ylabel("err_fin signed (ft)")
ax.set_title("bad-from-PS各井の符号付き誤差プロファイル")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_bad_from_ps_confound.png",dpi=110)
print("\nsaved figure")
