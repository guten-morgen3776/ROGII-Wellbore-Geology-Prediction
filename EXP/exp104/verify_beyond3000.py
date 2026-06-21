import numpy as np

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
md = P["md_from_ps"].astype(float)
ef = np.abs(P["err_fin"].astype(float))
fl = np.abs(P["err_flat"].astype(float))

# Extend bands all the way to max, 100ft bands
mx = md.max()
edges = np.arange(0, mx+100, 100)
nb = len(edges)-1
bidx = np.digitize(md, edges)-1
mask = (bidx>=0)&(bidx<nb)

print("=== Bands BEYOND 3000ft (outside claim range) ===")
loses_mean=[]; loses_rmse=[]
for b in range(nb):
    if edges[b] < 3000:
        continue
    m = mask & (bidx==b)
    if m.sum()<50:
        continue
    mfin=ef[m].mean(); mflat=fl[m].mean()
    rfin=np.sqrt((P["err_fin"][m].astype(float)**2).mean())
    rflat=np.sqrt((P["err_flat"][m].astype(float)**2).mean())
    if mfin>mflat: loses_mean.append((int(edges[b]),int(edges[b+1]),round(mfin,2),round(mflat,2),int(m.sum())))
    if rfin>rflat: loses_rmse.append((int(edges[b]),int(edges[b+1]),round(rfin,2),round(rflat,2),int(m.sum())))
print("bands>=3000 where fin loses by MEAN|err|:", len(loses_mean))
for x in loses_mean: print("   ", x)
print("bands>=3000 where fin loses by RMSE:", len(loses_rmse))
for x in loses_rmse: print("   ", x)

# overall pooled beyond 3000
m=md>=3000
print()
print(f"pooled md>=3000: n={m.sum()} mean|fin|={ef[m].mean():.2f} mean|flat|={fl[m].mean():.2f} "
      f"RMSEfin={np.sqrt((P['err_fin'][m].astype(float)**2).mean()):.2f} RMSEflat={np.sqrt((P['err_flat'][m].astype(float)**2).mean()):.2f}")
# very far tail
for thr in [3000,4000,5000,6000]:
    m=md>=thr
    if m.sum()<50: continue
    print(f"  md>={thr}: n={m.sum()} meanfin={ef[m].mean():.2f} meanflat={fl[m].mean():.2f} winfin={ef[m].mean()<fl[m].mean()}")
