import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
md = P["md_from_ps"].astype(float)
ef = np.abs(P["err_fin"].astype(float))
fl = np.abs(P["err_flat"].astype(float))
wid = P["wid"]

# bands 0..3000 by 100ft (same edges as analyst) for direct comparability
edges = np.arange(0, 3001, 100)
nb = len(edges) - 1
bidx = np.digitize(md, edges) - 1
mask = (bidx >= 0) & (bidx < nb)

print("=== METHOD A: point-pooled mean(abs) per band (reproduce analyst) ===")
loses_A = []
for b in range(nb):
    m = mask & (bidx == b)
    if m.sum() == 0:
        continue
    mfin = ef[m].mean(); mflat = fl[m].mean()
    flag = mfin > mflat
    if flag:
        loses_A.append((edges[b], edges[b+1], mfin, mflat, m.sum()))
    if edges[b] in (900, 2900):
        print(f"  band {edges[b]}-{edges[b+1]}: fin={mfin:.2f} flat={mflat:.2f} n={m.sum()} loses={flag}")
print("  bands where fin LOSES (pooled mean):", len(loses_A))
for x in loses_A: print("    ", x)

print()
print("=== METHOD B: per-well-weighted band mean(abs) (DIFFERENT slicing) ===")
# for each band, compute each well's mean|err| then average across wells (equal well weight)
df = pd.DataFrame({"b": bidx, "wid": wid, "ef": ef, "fl": fl})
df = df[mask].copy()
loses_B = []
for b in range(nb):
    sub = df[df.b == b]
    if len(sub) == 0:
        continue
    g = sub.groupby("wid").agg(ef=("ef","mean"), fl=("fl","mean"))
    mfin = g.ef.mean(); mflat = g.fl.mean()
    flag = mfin > mflat
    if flag:
        loses_B.append((edges[b], edges[b+1], mfin, mflat, len(g)))
    if edges[b] in (900, 2900):
        print(f"  band {edges[b]}-{edges[b+1]}: fin={mfin:.2f} flat={mflat:.2f} nwells={len(g)} loses={flag}")
print("  bands where fin LOSES (per-well-weighted):", len(loses_B))
for x in loses_B: print("    ", x)

print()
print("=== METHOD C: per-band RMSE (the actual competition metric), pooled ===")
loses_C = []
for b in range(nb):
    m = mask & (bidx == b)
    if m.sum() == 0:
        continue
    rfin = np.sqrt((P["err_fin"][m].astype(float)**2).mean())
    rflat = np.sqrt((P["err_flat"][m].astype(float)**2).mean())
    flag = rfin > rflat
    if flag:
        loses_C.append((edges[b], edges[b+1], rfin, rflat, m.sum()))
    if edges[b] in (900, 2900):
        print(f"  band {edges[b]}-{edges[b+1]}: RMSEfin={rfin:.2f} RMSEflat={rflat:.2f} n={m.sum()} loses={flag}")
print("  bands where fin LOSES (RMSE):", len(loses_C))
for x in loses_C: print("    ", x)

print()
print("=== METHOD D: tail of distribution (p90, p99) per band, pooled ===")
loses_D = []
for b in range(nb):
    m = mask & (bidx == b)
    if m.sum() < 50:
        continue
    p90f = np.percentile(ef[m], 90); p90fl = np.percentile(fl[m], 90)
    p99f = np.percentile(ef[m], 99); p99fl = np.percentile(fl[m], 99)
    if p90f > p90fl:
        loses_D.append((edges[b], edges[b+1], "p90", p90f, p90fl, m.sum()))
    if p99f > p99fl:
        loses_D.append((edges[b], edges[b+1], "p99", p99f, p99fl, m.sum()))
print("  band/percentile instances where fin LOSES (tail):", len(loses_D))
for x in loses_D[:20]: print("    ", x)

print()
print("=== METHOD E: median |err| per band, pooled ===")
loses_E = []
for b in range(nb):
    m = mask & (bidx == b)
    if m.sum() < 50:
        continue
    medf = np.median(ef[m]); medfl = np.median(fl[m])
    if medf > medfl:
        loses_E.append((edges[b], edges[b+1], medf, medfl, m.sum()))
print("  bands where fin LOSES (median):", len(loses_E))
for x in loses_E: print("    ", x)

# also note: how many bands have data beyond 3000?
beyond = (md >= 3000).sum()
print()
print(f"  eval points with md_from_ps >= 3000ft (outside claim range): {beyond} ({100*beyond/len(md):.2f}%)")
print(f"  max md_from_ps: {md.max():.0f}ft")

# figure: per-band mean|err| fin vs flat, both methods
centers = (edges[:-1]+edges[1:])/2
finA=[]; flatA=[]; finC=[]; flatC=[]
for b in range(nb):
    m = mask & (bidx==b)
    if m.sum()==0:
        finA.append(np.nan); flatA.append(np.nan); finC.append(np.nan); flatC.append(np.nan); continue
    finA.append(ef[m].mean()); flatA.append(fl[m].mean())
    finC.append(np.sqrt((P["err_fin"][m].astype(float)**2).mean()))
    flatC.append(np.sqrt((P["err_flat"][m].astype(float)**2).mean()))
fig,ax=plt.subplots(1,2,figsize=(13,5))
ax[0].plot(centers,finA,'-o',label="final mean|err|",ms=3)
ax[0].plot(centers,flatA,'-s',label="flat mean|err|",ms=3)
ax[0].set_title("mean|err| per 100ft band (pooled)"); ax[0].set_xlabel("md_from_ps (ft)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(centers,finC,'-o',label="final RMSE",ms=3)
ax[1].plot(centers,flatC,'-s',label="flat RMSE",ms=3)
ax[1].set_title("RMSE per 100ft band (pooled, comp metric)"); ax[1].set_xlabel("md_from_ps (ft)"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig("EXP/exp104/verify_neverloses_band.png", dpi=110)
print("saved figure")
