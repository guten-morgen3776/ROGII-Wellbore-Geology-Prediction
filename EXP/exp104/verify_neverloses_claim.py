import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
md = P["md_from_ps"].astype(float)
ef = np.abs(P["err_fin"].astype(float))
fl = np.abs(P["err_flat"].astype(float))
sef = P["err_fin"].astype(float)
N = len(md)
print(f"N points = {N}")
print(f"pooled RMSE fin  = {np.sqrt(np.mean(P['err_fin']**2)):.3f}")
print(f"pooled RMSE flat = {np.sqrt(np.mean(P['err_flat']**2)):.3f}")
print(f"max md_from_ps = {md.max():.0f}ft")

# ---- 1) Reproduce analyst recipe: 100ft bands, mean(abs), check fin<flat ----
print("\n=== ANALYST RECIPE (100ft bands, mean abs) up to 3000 ===")
edges = np.arange(0, 3001, 100)
loses_mean = []
for i in range(len(edges)-1):
    lo, hi = edges[i], edges[i+1]
    m = (md >= lo) & (md < hi)
    if m.sum() == 0:
        continue
    mf, ml = ef[m].mean(), fl[m].mean()
    if mf >= ml:
        loses_mean.append((lo, hi, mf, ml, m.sum()))
print("bands 0-3000 where mean|fin|>=mean|flat|:", loses_mean if loses_mean else "NONE")
# spot-check analyst's cited bands
for lo, hi in [(900,1000),(2900,3000)]:
    m=(md>=lo)&(md<hi)
    print(f"  band {lo}-{hi}: mean|fin|={ef[m].mean():.2f}  mean|flat|={fl[m].mean():.2f}  n={m.sum()}")

# ---- 2) EXTEND beyond 3000 (claim says 'up to 3000' but data goes to 10052) ----
print("\n=== EXTENDED (100ft bands, mean abs) 3000-10100 ===")
edges2 = np.arange(3000, md.max()+100, 100)
loses_ext=[]
for i in range(len(edges2)-1):
    lo, hi = edges2[i], edges2[i+1]
    m = (md >= lo) & (md < hi)
    if m.sum() < 30:  # skip thin bands
        continue
    mf, ml = ef[m].mean(), fl[m].mean()
    if mf >= ml:
        loses_ext.append((int(lo), int(hi), round(mf,2), round(ml,2), int(m.sum())))
print("bands >3000 where mean|fin|>=mean|flat| (n>=30):")
for r in loses_ext: print("   ", r)
print("count =", len(loses_ext))

# ---- 3) CONFOUND #1: mean vs RMSE per band. Claim is about RMSE metric. ----
print("\n=== CONFOUND: per-band RMSE (the actual scored metric) 0-3000 ===")
loses_rmse=[]
for i in range(len(edges)-1):
    lo, hi = edges[i], edges[i+1]
    m = (md >= lo) & (md < hi)
    if m.sum()==0: continue
    rf = np.sqrt(np.mean(P['err_fin'][m]**2))
    rl = np.sqrt(np.mean(P['err_flat'][m]**2))
    if rf >= rl:
        loses_rmse.append((int(lo),int(hi),round(rf,2),round(rl,2),int(m.sum())))
print("bands 0-3000 where RMSE fin>=RMSE flat:", loses_rmse if loses_rmse else "NONE")

print("\n=== per-band RMSE EXTENDED >3000 ===")
loses_rmse_ext=[]
for i in range(len(edges2)-1):
    lo, hi = edges2[i], edges2[i+1]
    m = (md >= lo) & (md < hi)
    if m.sum()<30: continue
    rf = np.sqrt(np.mean(P['err_fin'][m]**2))
    rl = np.sqrt(np.mean(P['err_flat'][m]**2))
    if rf >= rl:
        loses_rmse_ext.append((int(lo),int(hi),round(rf,2),round(rl,2),int(m.sum())))
for r in loses_rmse_ext: print("   ", r)
print("count RMSE-loss bands >3000 =", len(loses_rmse_ext))

# ---- 4) CONFOUND #2: pooled mean masks per-well. Stratify by well ----
W = __import__("pandas").read_pickle("EXP/exp104/exp104_well.pkl")
n_fin_worse = (W["rmse_fin"] >= W["rmse_flat"]).sum()
print(f"\n=== per-WELL: fin RMSE >= flat RMSE in {n_fin_worse}/{len(W)} wells "
      f"({100*n_fin_worse/len(W):.1f}%) ===")
print("worst fin-flat gaps (fin loses most):")
gap = (W["rmse_fin"]-W["rmse_flat"]).sort_values(ascending=False)
print(gap.head(8).round(2).to_string())

# ---- plot ----
fig, ax = plt.subplots(1,2, figsize=(13,4.5))
allcent=[]; mf_all=[]; ml_all=[]; rf_all=[]; rl_all=[]
fulledges=np.arange(0, md.max()+100, 100)
for i in range(len(fulledges)-1):
    lo,hi=fulledges[i],fulledges[i+1]; m=(md>=lo)&(md<hi)
    if m.sum()<30: continue
    allcent.append((lo+hi)/2)
    mf_all.append(ef[m].mean()); ml_all.append(fl[m].mean())
    rf_all.append(np.sqrt(np.mean(P['err_fin'][m]**2)))
    rl_all.append(np.sqrt(np.mean(P['err_flat'][m]**2)))
ax[0].plot(allcent, mf_all, label="mean|fin|", color="C0")
ax[0].plot(allcent, ml_all, label="mean|flat|", color="C3")
ax[0].axvline(3000, ls=":", color="k", label="claim limit 3000ft")
ax[0].set_title("mean abs error per 100ft band (analyst metric)")
ax[0].set_xlabel("md_from_ps"); ax[0].legend()
ax[1].plot(allcent, rf_all, label="RMSE fin", color="C0")
ax[1].plot(allcent, rl_all, label="RMSE flat", color="C3")
ax[1].axvline(3000, ls=":", color="k")
ax[1].set_title("RMSE per band (scored metric)")
ax[1].set_xlabel("md_from_ps"); ax[1].legend()
plt.tight_layout()
plt.savefig("EXP/exp104/verify_neverloses_claim.png", dpi=110)
print("\nsaved fig")
