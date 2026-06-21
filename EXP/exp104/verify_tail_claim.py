import numpy as np, pandas as pd, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
print("n_wells", len(W), "n_points", len(P["wid"]))

# ---- METHOD A: analyst's EXACT recipe ----
sse_well = W["rmse_fin"].values**2 * W["n"].values
order = np.argsort(-W["rmse_fin"].values)
sse_sorted = sse_well[order]; n_sorted = W["n"].values[order]
cum_sse = np.cumsum(sse_sorted)/sse_well.sum()
idx = math.ceil(0.05*len(W))-1
print("\n=== METHOD A: analyst recipe (sort by rmse_fin desc) ===")
print("  idx", idx, " n wells in 5pct =", idx+1)
print("  worst5pct SSE frac =", round(cum_sse[idx]*100,2), "%")
print("  worst5pct point frac =", round(np.cumsum(n_sorted)[idx]/n_sorted.sum()*100,2), "%")

# ---- METHOD B: INDEPENDENT, point-level from raw err_fin (ignore rmse_fin col) ----
wid = P["wid"]; err = P["err_fin"].astype(np.float64)
df = pd.DataFrame({"wid": wid, "se": err**2})
g = df.groupby("wid"); well_sse = g["se"].sum(); well_n = g["se"].count()
tot_sse = well_sse.sum(); tot_n = well_n.sum()
ord2 = np.argsort(-(well_sse/well_n).values)            # sort by MSE desc (== rmse desc)
cum2 = np.cumsum(well_sse.values[ord2])/tot_sse
n2 = np.cumsum(well_n.values[ord2])/tot_n
print("\n=== METHOD B: point-level recompute, sort by MSE desc ===")
print("  worst5pct SSE frac =", round(cum2[idx]*100,2), "% holding", round(n2[idx]*100,2),"% pts")
print("  pooled rmse_fin (point-level) =", round(np.sqrt(tot_sse/tot_n),3))

# sort by ABSOLUTE SSE (the honest 'who contributes most error' question)
ord3 = np.argsort(-well_sse.values)
cum3 = np.cumsum(well_sse.values[ord3])/tot_sse
n3 = np.cumsum(well_n.values[ord3])/tot_n
print("  [sort by absolute SSE] worst5pct SSE =", round(cum3[idx]*100,2),"% pts", round(n3[idx]*100,2),"%")

# ---- CONFOUND LENS ----
Wm = W.copy(); Wm["is_tail"]=False
Wm.iloc[order[:idx+1], Wm.columns.get_loc("is_tail")] = True
tail = Wm[Wm.is_tail]
print("\n=== CONFOUND: is 'tail well' a proxy for extrapolation? ===")
for col in ["frac_extrap","max_h","mean_h","p90_h","knerr_min","dip_pred","md_len","rmse_flat"]:
    if col in Wm.columns:
        print(f"  {col}: tail med={Wm.loc[Wm.is_tail,col].median():.3f}  rest med={Wm.loc[~Wm.is_tail,col].median():.3f}")
for col in ["frac_extrap","max_h","knerr_min","dip_pred","md_len","rmse_flat"]:
    if col in Wm.columns:
        r,p = spearmanr(Wm["rmse_fin"], Wm[col]); print(f"  spearman rmse_fin vs {col}: r={r:.3f} p={p:.1e}")

print("\n=== Does tail concentration SURVIVE controlling extrapolation? ===")
for thresh,label in [(0.05,"frac_extrap<0.05 (interior)"),(0.5,"frac_extrap<0.5")]:
    sub = Wm[Wm.frac_extrap < thresh]
    if len(sub)<20: print("  ",label,"too few",len(sub)); continue
    s_sse = sub["rmse_fin"].values**2*sub["n"].values
    o = np.argsort(-sub["rmse_fin"].values)
    cs = np.cumsum(s_sse[o])/s_sse.sum(); ns = np.cumsum(sub["n"].values[o])/sub["n"].sum()
    kk = math.ceil(0.05*len(sub))-1
    print(f"  [{label}] nwells={len(sub)} worst5% SSE={cs[kk]*100:.1f}% pts={ns[kk]*100:.1f}%")

print("\n=== composition of the worst-39 ===")
print("  frac with frac_extrap>0.5 =", round((tail.frac_extrap>0.5).mean()*100,1),"%")
print("  frac with frac_extrap>0.05 =", round((tail.frac_extrap>0.05).mean()*100,1),"%")
print("  frac with frac_extrap==0 (pure interior) =", round((tail.frac_extrap==0).mean()*100,1),"%")
# how much of tail SSE comes from extrapolation-heavy tail wells
tail_sse = tail["rmse_fin"].values**2*tail["n"].values
heavy = (tail.frac_extrap>0.5).values
print("  share of tail-SSE from frac_extrap>0.5 wells =", round(tail_sse[heavy].sum()/tail_sse.sum()*100,1),"%")

# CONTROL: rank wells by frac_extrap, take worst-5% by EXTRAPOLATION. Compare overlap & SSE share.
oe = np.argsort(-Wm.frac_extrap.values)
ext_top = set(Wm.index[oe[:idx+1]]); tail_set = set(tail.index)
print("  overlap(worst5%RMSE, worst5%extrap) =", len(tail_set & ext_top), "of", idx+1)
ext_sse = (Wm.loc[Wm.index[oe[:idx+1]],"rmse_fin"]**2*Wm.loc[Wm.index[oe[:idx+1]],"n"]).sum()/sse_well.sum()
print("  worst5%-by-extrap SSE frac =", round(ext_sse*100,1),"%")

# ---- FIGURE ----
fig,axs = plt.subplots(1,2,figsize=(12,5))
ax=axs[0]
xs=np.arange(1,len(W)+1)/len(W)*100
ax.plot(xs, cum_sse*100, label="累積SSE (RMSE降順)")
ax.plot(xs, np.cumsum(n_sorted)/n_sorted.sum()*100,"--",label="累積点数")
ax.axvline(5,color="r",ls=":"); ax.axhline(cum_sse[idx]*100,color="r",ls=":")
ax.set_xlabel("井の割合 (%)"); ax.set_ylabel("累積 (%)"); ax.legend()
ax.set_title(f"worst5%井(={idx+1}井) = SSE {cum_sse[idx]*100:.1f}%, 点 {np.cumsum(n_sorted)[idx]/n_sorted.sum()*100:.1f}%")
ax=axs[1]
ax.scatter(Wm.frac_extrap, Wm.rmse_fin, s=8, alpha=0.35, label="全井")
ax.scatter(tail.frac_extrap, tail.rmse_fin, s=16, color="r", label="worst39")
ax.set_xlabel("frac_extrap"); ax.set_ylabel("rmse_fin"); ax.legend()
ax.set_title("tail vs 外挿率 (交絡チェック)")
plt.tight_layout(); plt.savefig("EXP/exp104/verify_tail_claim.png", dpi=110)
print("\nsaved fig")
