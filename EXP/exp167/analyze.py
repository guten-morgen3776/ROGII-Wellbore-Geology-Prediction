"""exp167 — Is the LB-7295 NB's honest-CV 9.14 -> public-LB 7.24 (-1.9 ft) gap achievable by a
favorable 52-well public draw, and what test distribution would produce it?

Uses the ACTUAL per-well predictions from exp162 (leak-free 773-well reconstruction):
  persistence(base) / sub1(GBDT stack) / sub2(PF+beam+selector) / sp45(proj) / fleongg / final.
Pooled RMSE is POINT-weighted: sqrt(sum SSE / sum n). The public LB pools ~52 of 200 test wells.

Parts:
  A  per-well error structure + tail concentration (heavy-tail = big draw variance)
  B  subsample bootstrap: distribution of a K-well pooled RMSE; where does 7.244 fall? reachable?
  C  JOINT draw: in draws giving final~7.24, what do persistence/sub1 give? (reproduce the
     observed cross-method LB pattern: persistence LB~CV, PF/blend LB<<CV)
  D  what test distribution -> 7.24 (exclude worst-k% tail; easy-feature subsets)
"""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp167"
LB_NB = 7.244          # measured public LB of the (override-removed) NB
CV_NB = 9.136          # honest 773 CV
NPUB = 52              # ~public wells (26% of 200 test)
RNG = np.random.default_rng(20260630)

# ---- load per-id predictions, align by id ----
A = np.load(f"{SCRATCH}/sp45_full_oof.npz", allow_pickle=True)
idA = A["id"].astype(str); well = A["well"].astype(str)
ytrue = A["ytrue"].astype(float); base = A["base"].astype(float)
sub1 = A["sub1"].astype(float); sub2 = A["sub2"].astype(float); proj = A["proj"].astype(float)
B = np.load(f"{SCRATCH}/fleongg_oof.npz", allow_pickle=True)
mB = dict(zip(B["id"].astype(str), B["pred"].astype(float)))
fle = np.array([mB[i] for i in idA])
final = 0.55*proj + 0.45*fle
S1 = np.load(f"{SCRATCH}/sp45_sub1_oof.npz", allow_pickle=True)
md_map = dict(zip(S1["id"].astype(str), S1["md_since"].astype(float)))
md_since = np.array([md_map[i] for i in idA])
G = np.load(f"{SCRATCH}/geom_cache.npz", allow_pickle=True)
zmap = dict(zip(G["id"].astype(str), G["Z"].astype(float)))
Zev = np.array([zmap[i] for i in idA])

methods = {"persistence": base, "sub1(GBDT)": sub1, "sub2(PF)": sub2,
           "sp45(proj)": proj, "fleongg": fle, "final": final}

def pooled(pred, mask=None):
    e = pred - ytrue
    if mask is not None: e = e[mask]
    return float(np.sqrt(np.mean(e*e)))

print("=== full-773 pooled RMSE (check) ===")
for k,v in methods.items(): print(f"  {k:14s} {pooled(v):.4f}")

# ---- per-well SSE_w, n_w for each method ----
wells, inv = np.unique(well, return_inverse=True)
W = len(wells)
n_w = np.bincount(inv)
def sse_per_well(pred):
    e2 = (pred - ytrue)**2
    return np.bincount(inv, weights=e2)
sse = {k: sse_per_well(v) for k,v in methods.items()}
rmse_w = {k: np.sqrt(sse[k]/n_w) for k in methods}  # per-well RMSE

print(f"\nwells={W} total_points={n_w.sum()}  pts/well median={np.median(n_w):.0f}")

# ================= Part A: tail concentration =================
def tail_share(sse_w, fracs=(0.01,0.05,0.10,0.20)):
    order = np.argsort(sse_w)[::-1]            # worst first
    cs = np.cumsum(sse_w[order]); tot = cs[-1]
    out = {}
    for f in fracs:
        k = max(1,int(round(f*W)))
        out[f] = float(cs[k-1]/tot)
    return out
print("\n=== Part A: SSE concentration (worst-k% wells' share of total SSE) ===")
print(f"{'method':14s} {'w1%':>6s} {'w5%':>6s} {'w10%':>6s} {'w20%':>6s}  medRMSE  p95RMSE  maxRMSE")
A_tbl={}
for k in methods:
    ts=tail_share(sse[k]); rw=rmse_w[k]
    A_tbl[k]=dict(tail=ts, med=float(np.median(rw)), p95=float(np.percentile(rw,95)), mx=float(rw.max()))
    print(f"{k:14s} {ts[0.01]*100:5.1f}% {ts[0.05]*100:5.1f}% {ts[0.10]*100:5.1f}% {ts[0.20]*100:5.1f}%  "
          f"{np.median(rw):6.2f}  {np.percentile(rw,95):6.2f}  {rw.max():6.1f}")

# ================= Part B: subsample bootstrap =================
def boot_pooled(sse_w, n_w, K, Bn=120000, chunk=8000):
    out=np.empty(Bn)
    for s in range(0,Bn,chunk):
        b=min(chunk,Bn-s)
        idx=np.argsort(RNG.random((b,W)),axis=1)[:,:K]   # K wells w/o replacement
        out[s:s+b]=np.sqrt(sse_w[idx].sum(1)/n_w[idx].sum(1))
    return out

print(f"\n=== Part B: bootstrap K={NPUB}-well pooled RMSE distribution (vs full-773) ===")
B_RES={}
boot={}
for k in methods:
    d=boot_pooled(sse[k],n_w,NPUB); boot[k]=d
    full=pooled(methods[k])
    p_le = float(np.mean(d<=LB_NB))
    # near-best case: 52 lowest-RMSE wells (point-weighted)
    order=np.argsort(rmse_w[k]); lo=order[:NPUB]
    best=float(np.sqrt(sse[k][lo].sum()/n_w[lo].sum()))
    B_RES[k]=dict(full=full, mean=float(d.mean()), std=float(d.std()),
                  p50=float(np.percentile(d,50)), p05=float(np.percentile(d,5)),
                  p01=float(np.percentile(d,1)), p001=float(np.percentile(d,0.1)),
                  mn=float(d.min()), best52=best, p_le_724=p_le,
                  pctile_of_724=float((d<LB_NB).mean()*100))
    print(f"{k:14s} full={full:6.3f} draw[mean {d.mean():6.3f} std {d.std():.3f}] "
          f"p5={np.percentile(d,5):6.3f} p1={np.percentile(d,1):6.3f} min={d.min():6.3f} "
          f"best52={best:6.3f}  P(<=7.244)={p_le*100:5.2f}%")

# subset-size sweep for 'final'
print("\n--- final: pooled vs draw size K (gap shrinks as K->200=full test) ---")
size_sweep={}
for K in (30,40,52,75,100,150,200):
    d=boot_pooled(sse["final"],n_w,K,Bn=40000)
    size_sweep[K]=dict(mean=float(d.mean()),p05=float(np.percentile(d,5)),p01=float(np.percentile(d,1)),mn=float(d.min()))
    print(f"  K={K:3d}: mean {d.mean():.3f}  p5 {np.percentile(d,5):.3f}  p1 {np.percentile(d,1):.3f}  min {d.min():.3f}")

# ================= Part C: JOINT draw (cross-method) =================
# one draw -> pooled for every method simultaneously; do blend-favorable draws leave persistence neutral?
print(f"\n=== Part C: joint {NPUB}-well draws (same wells, all methods) ===")
Bn=120000; chunk=8000
J={k:np.empty(Bn) for k in methods}
for s in range(0,Bn,chunk):
    b=min(chunk,Bn-s)
    idx=np.argsort(RNG.random((b,W)),axis=1)[:,:NPUB]
    den=n_w[idx].sum(1)
    for k in methods:
        J[k][s:s+b]=np.sqrt(sse[k][idx].sum(1)/den)
fav = J["final"]<=LB_NB+0.05   # draws as good as the public LB for the blend
print(f"draws with final<=7.29: {fav.sum()} ({fav.mean()*100:.2f}%)")
if fav.sum()>30:
    print("  in those blend-favorable draws, other methods' pooled (mean):")
    for k in methods:
        print(f"    {k:14s} {J[k][fav].mean():6.3f}  (full {pooled(methods[k]):6.3f}, gap {J[k][fav].mean()-pooled(methods[k]):+.3f})")
# correlation of per-draw gap: persistence vs final
gp_pers=J["persistence"]-pooled(base); gp_fin=J["final"]-pooled(final)
corr_pf=float(np.corrcoef(gp_pers,gp_fin)[0,1])
print(f"  corr(per-draw gap: persistence, final) = {corr_pf:.3f}")
# CONDITIONAL: the OBSERVED public draw is persistence-NEUTRAL (LB 15.88 ~ CV 15.91, gap -0.03)
# but blend-EASY (LB 7.24, gap -1.9). Does a random draw reproduce that JOINT pattern?
pers_full=pooled(base)
neutral=np.abs(J["persistence"]-pers_full)<=0.3
p_neutral=float(neutral.mean())
p_fin_uncond=float(np.mean(J["final"]<=LB_NB))
p_fin_given_neutral=float(np.mean(J["final"][neutral]<=LB_NB)) if neutral.any() else 0.0
print(f"  P(persistence neutral |gap|<=0.3) = {p_neutral*100:.1f}%")
print(f"  P(final<=7.244)                    = {p_fin_uncond*100:.2f}%")
print(f"  P(final<=7.244 | persistence neutral)= {p_fin_given_neutral*100:.2f}%  <-- matches observed joint pattern")
# are blend-failure wells blend-SPECIFIC or universally-hard? (does avoiding them spare persistence?)
kk=int(0.05*W)
wb=np.argsort(rmse_w["final"])[::-1][:kk]      # blend worst 5% wells
wp=np.argsort(rmse_w["persistence"])[::-1][:kk]
overlap=len(set(wb.tolist())&set(wp.tolist()))/kk
bl_on_wb=float(np.sqrt(sse["final"][wb].sum()/n_w[wb].sum()))
pe_on_wb=float(np.sqrt(sse["persistence"][wb].sum()/n_w[wb].sum()))
print(f"  blend worst5% wells: blend pooled {bl_on_wb:.1f} vs persistence pooled {pe_on_wb:.1f} "
      f"(tail overlap blend∩pers={overlap*100:.0f}%)")
C_RES={"fav_count":int(fav.sum()),"fav_frac":float(fav.mean()),
       "pers_in_fav":float(J['persistence'][fav].mean()) if fav.sum() else None,
       "corr_pers_final":corr_pf,"p_neutral":p_neutral,
       "p_final_le_724":p_fin_uncond,"p_final_le_724_given_neutral":p_fin_given_neutral,
       "blend_worst5_blendpool":bl_on_wb,"blend_worst5_perspool":pe_on_wb,"tail_overlap":overlap}

# observed cross-method LB gaps (from docs/cv_lb_scores.md) for context
OBS=[("persistence",15.9099,15.883),("exp075 blend(GBDT)",8.311,8.640),("exp094 blend+proj",8.236,8.545),
     ("exp011 PF",11.0791,9.15),("exp023 selector-PF",10.368,8.777),("exp160 PF",10.7248,8.929),
     ("THIS NB (final)",9.136,7.244)]
print("\n=== observed cross-method LB-CV gaps (thin-tail~0, heavy-tail PF<<0) ===")
for nm,cv,lb in OBS: print(f"  {nm:20s} CV {cv:7.3f}  LB {lb:6.3f}  gap {lb-cv:+.3f}")

# ================= Part D: what test distribution -> 7.24 =================
print("\n=== Part D: what test distribution yields pooled 7.24? ===")
# D1: exclude worst-k% wells (by final per-well RMSE) -> pooled as fn of tail exclusion
rw=rmse_w["final"]; order=np.argsort(rw)  # easy->hard
def pooled_subset_wells(widx):
    return float(np.sqrt(sse["final"][widx].sum()/n_w[widx].sum()))
print(" D1 keep easiest fraction f of wells -> pooled:")
D1={}
for f in (1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60,0.50):
    keep=order[:max(1,int(round(f*W)))]; D1[f]=pooled_subset_wells(keep)
    print(f"   keep easiest {f*100:3.0f}% wells -> pooled {D1[f]:.3f}")
# threshold of per-well RMSE that yields 7.24 if test only had wells below it
thr_grid=np.linspace(2,20,181); pl=[]
for t in thr_grid:
    m=rw<=t
    pl.append(np.sqrt(sse['final'][m].sum()/n_w[m].sum()) if m.any() else np.nan)
pl=np.array(pl); k724=int(np.nanargmin(np.abs(pl-LB_NB)))
print(f" D2 if test wells all have per-well RMSE <= {thr_grid[k724]:.1f} ft -> pooled {pl[k724]:.3f} "
      f"(such wells = {np.mean(rw<=thr_grid[k724])*100:.0f}% of train wells)")

# D3: feature correlates of per-well error (what makes a well easy/hard) -- vectorized via reduceat
evlen = np.bincount(inv, weights=md_since)/n_w    # mean md_since (eval-zone reach)
order_w = np.argsort(inv, kind="stable")
inv_sorted=inv[order_w]; md_sorted=md_since[order_w]; z_sorted=Zev[order_w]
starts=np.searchsorted(inv_sorted, np.arange(W), side="left")   # strictly increasing, group starts
evmaxv=np.maximum.reduceat(md_sorted, starts)
zmaxv=np.maximum.reduceat(z_sorted, starts); zminv=np.minimum.reduceat(z_sorted, starts)
zspan=zmaxv-zminv
feats={"n_points":n_w,"evalzone_len(maxMDsince)":evmaxv,"z_span":zspan,"mean_md_since":evlen}
print(" D3 Spearman corr of well features with per-well RMSE(final):")
from scipy.stats import spearmanr
D3={}
for fn,fv in feats.items():
    rho=float(spearmanr(fv, rw).correlation); D3[fn]=rho
    print(f"   {fn:26s} rho={rho:+.3f}")

# ---- save results json ----
RES=dict(LB_NB=LB_NB, CV_NB=CV_NB, NPUB=NPUB, W=int(W), points=int(n_w.sum()),
         full_pooled={k:pooled(v) for k,v in methods.items()},
         A_tail=A_tbl, B_boot=B_RES, size_sweep=size_sweep, C=C_RES,
         D1_keep_easy=D1, D2_thr=float(thr_grid[k724]), D3_spearman=D3,
         observed=[{"name":n,"cv":cv,"lb":lb,"gap":lb-cv} for n,cv,lb in OBS])
json.dump(RES, open(f"{HERE}/results.json","w"), indent=1, ensure_ascii=False)
print("\nsaved results.json")

# =================== FIGURES ===================
# Fig1: bootstrap distributions (persistence vs sub1 vs final) with 7.244 line
fig,ax=plt.subplots(figsize=(10,5.6))
colors={"persistence":"#999999","sub1(GBDT)":"#6baed6","sub2(PF)":"#fdae6b","final":"#e6550d"}
for k in ["persistence","sub1(GBDT)","sub2(PF)","final"]:
    ax.hist(boot[k],bins=120,alpha=0.55,color=colors[k],density=True,
            label=f"{k}: full {pooled(methods[k]):.2f}, draw {boot[k].mean():.2f}±{boot[k].std():.2f}")
    ax.axvline(pooled(methods[k]),color=colors[k],ls=":",lw=1.5)
ax.axvline(LB_NB,color="red",ls="--",lw=2.2); ax.text(LB_NB,ax.get_ylim()[1]*0.92,f" public LB {LB_NB}",color="red",fontweight="bold")
ax.set_xlabel(f"{NPUB}-well subsample pooled RMSE (ft)"); ax.set_ylabel("density")
ax.set_title(f"Part B/C: {NPUB}井ランダムドローの pooled RMSE 分布(773井から)\n"
             f"点線=full-773値. 重テール手法(final/PF)はドロー分散大→7.244 到達可、persistence は不可")
ax.legend(fontsize=8.5,loc="upper left"); ax.set_xlim(5,20); plt.tight_layout()
plt.savefig(f"{HERE}/fig_bootstrap.png",dpi=130); plt.close()

# Fig2: SSE Lorenz (tail concentration) + gap-vs-K
fig,axs=plt.subplots(1,2,figsize=(13,5.2))
for k in ["persistence","sub1(GBDT)","final"]:
    s=np.sort(sse[k])[::-1]; cs=np.cumsum(s)/sse[k].sum(); x=np.arange(1,W+1)/W
    axs[0].plot(x*100,cs*100,label=f"{k} (worst5%={tail_share(sse[k])[0.05]*100:.0f}% SSE)",color=colors.get(k,"k"))
axs[0].plot([0,100],[0,100],"k:",alpha=0.4,label="均一(no tail)")
axs[0].set_xlabel("井の割合(誤差大→小, %)"); axs[0].set_ylabel("累積SSE割合(%)")
axs[0].set_title("Part A: SSE集中度(Lorenz)\n重テールほど左上に張り出す=少数井がSSE支配"); axs[0].legend(fontsize=9); axs[0].grid(alpha=0.3)
Ks=sorted(size_sweep); axs[1].plot(Ks,[size_sweep[K]["mean"] for K in Ks],"o-",label="draw平均")
axs[1].fill_between(Ks,[size_sweep[K]["p01"] for K in Ks],[size_sweep[K]["mean"] for K in Ks],alpha=0.2,label="平均↔p1帯")
axs[1].plot(Ks,[size_sweep[K]["mn"] for K in Ks],"v--",color="green",label="min(最良ドロー)")
axs[1].axhline(CV_NB,color="blue",ls=":",label=f"honest CV {CV_NB}")
axs[1].axhline(LB_NB,color="red",ls="--",label=f"public LB {LB_NB}")
axs[1].set_xlabel("ドロー井数 K"); axs[1].set_ylabel("final pooled RMSE")
axs[1].set_title("ドロー数 K と gap\nK=200(full test)で honest に収束、小Kほど分散大"); axs[1].legend(fontsize=8.5); axs[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{HERE}/fig_tail_and_size.png",dpi=130); plt.close()
print("saved fig_bootstrap.png, fig_tail_and_size.png")
