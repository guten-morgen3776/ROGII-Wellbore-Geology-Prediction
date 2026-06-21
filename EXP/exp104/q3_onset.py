#!/usr/bin/env python
"""Q3: WHERE along the well does the prediction start to deviate?
Exploit md_from_ps / frac_along. Full 773 train wells.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

np.set_printoptions(suppress=True)

PT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_point.npz"
WL = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_well.pkl"
FIG = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/q3_onset.png"

P = np.load(PT, allow_pickle=True)
md   = P["md_from_ps"].astype(np.float64)
frac = P["frac_along"].astype(np.float64)
h    = P["h"].astype(np.float64)
e_fin  = P["err_fin"].astype(np.float64)
e_raw  = P["err_raw"].astype(np.float64)
e_flat = P["err_flat"].astype(np.float64)
wid    = P["wid"]
W = pd.read_pickle(WL)

N = len(md)
print(f"=== DATA: {N:,} eval points, {W.shape[0]} wells ===")
print(f"pooled RMSE check: flat={np.sqrt(np.mean(e_flat**2)):.3f} "
      f"raw={np.sqrt(np.mean(e_raw**2)):.3f} fin={np.sqrt(np.mean(e_fin**2)):.3f}")

# ---------------------------------------------------------------------------
# PART 1: Error vs distance into eval zone (md_from_ps bands of 100ft)
# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("PART 1: |err| and signed err_fin by md_from_ps band (100ft bins)")
print("="*78)
edges = np.arange(0, 3001, 100)
band = np.digitize(md, edges) - 1  # 0-based band index
hdr = f"{'band(ft)':>12} {'n':>9} {'|fin|':>7} {'|raw|':>7} {'|flat|':>7} {'sgn_fin':>8} {'sgn_raw':>8} {'frcExt':>7}"
print(hdr)
rows1 = []
for b in range(len(edges)-1):
    m = band == b
    nb = m.sum()
    if nb == 0: continue
    lo, hi = edges[b], edges[b+1]
    af, ar, al = np.mean(np.abs(e_fin[m])), np.mean(np.abs(e_raw[m])), np.mean(np.abs(e_flat[m]))
    sf, sr = np.mean(e_fin[m]), np.mean(e_raw[m])
    fe = np.mean(h[m] > 0)
    rows1.append((lo, hi, nb, af, ar, al, sf, sr, fe))
    if b < 30 or b % 2 == 0:
        print(f"{lo:5.0f}-{hi:<6.0f} {nb:>9,} {af:7.2f} {ar:7.2f} {al:7.2f} {sf:8.2f} {sr:8.2f} {fe:7.2f}")
rows1 = np.array(rows1)

# at PS (first 10ft, first 50ft)
for cut in (10, 50, 100):
    m = md <= cut
    print(f"  near PS (md<= {cut:3d}ft): |fin|={np.mean(np.abs(e_fin[m])):.3f} "
          f"|flat|={np.mean(np.abs(e_flat[m])):.3f} sgn_fin={np.mean(e_fin[m]):+.3f} n={m.sum():,}")

# crossover band where fin starts beating / losing to flat
cross_beat = None; cross_lose = None
for lo, hi, nb, af, ar, al, sf, sr, fe in rows1:
    if cross_beat is None and af < al:
        cross_beat = lo
for lo, hi, nb, af, ar, al, sf, sr, fe in rows1:
    if af > al:
        cross_lose = lo
print(f"  fin first BEATS flat at band starting md={cross_beat}ft")
print(f"  fin first LOSES to flat at band starting md={cross_lose}ft (last such, deepest)")
# raw vs flat crossover (raw loses at far extrap)
raw_lose = None
for lo, hi, nb, af, ar, al, sf, sr, fe in rows1:
    if ar > al and lo > 200:
        raw_lose = lo; break
print(f"  RAW first LOSES to flat (md>200) at band starting md={raw_lose}ft")

# ---------------------------------------------------------------------------
# PART 2: Growth shape - linear vs knee. Global + per-well growth rate.
# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("PART 2: Growth shape of |err_fin| vs md_from_ps")
print("="*78)
# global linear fit |err_fin| ~ md
A = np.vstack([md, np.ones_like(md)]).T
slope_g, icpt_g = np.linalg.lstsq(A, np.abs(e_fin), rcond=None)[0]
print(f"global |err_fin| ~ md: slope={slope_g*1000:.3f} ft-err per 1000ft-MD, intercept={icpt_g:.3f} ft")
# signed slope (dip overshoot indicator)
sslope, sic = np.linalg.lstsq(A, e_fin, rcond=None)[0]
print(f"global SIGNED err_fin ~ md: slope={sslope*1000:+.3f} ft/1000ft, intercept={sic:+.3f}")
# linear vs quadratic to detect knee/breakaway
A2 = np.vstack([md**2, md, np.ones_like(md)]).T
q2, q1, q0 = np.linalg.lstsq(A2, np.abs(e_fin), rcond=None)[0]
print(f"global quadratic |err_fin|: a*md^2={q2*1e6:.4f}(x1e-6) b*md={q1*1000:.3f}/1000 c={q0:.3f}")
print(f"  -> positive a ({q2*1e6:.4f}e-6) => CONVEX/accelerating (breakaway), not pure linear")

# per-well growth rate: slope of |err_fin| vs md within each well
print("\nPer-well growth rate (ft-err per 1000ft-MD), |err_fin| ~ md:")
order = np.argsort(wid, kind="stable")
wid_s = wid[order]; md_s = md[order]; ef_s = e_fin[order]
uniq, starts = np.unique(wid_s, return_index=True)
starts = list(starts) + [len(wid_s)]
grates = {}; sgrates = {}
for i, w in enumerate(uniq):
    s, t = starts[i], starts[i+1]
    if t - s < 30: continue
    x = md_s[s:t]; y = np.abs(ef_s[s:t])
    if x.max() - x.min() < 50: continue
    sl = np.polyfit(x, y, 1)[0]
    grates[w] = sl*1000
    sl2 = np.polyfit(x, ef_s[s:t], 1)[0]
    sgrates[w] = sl2*1000
gr = np.array(list(grates.values()))
print(f"  n wells fit={len(gr)} | median={np.median(gr):.3f} mean={np.mean(gr):.3f} "
      f"p10={np.percentile(gr,10):.3f} p90={np.percentile(gr,90):.3f} p99={np.percentile(gr,99):.3f} max={gr.max():.3f}")
print(f"  frac wells with growth>1ft/1000ft: {np.mean(gr>1):.3f}; >5: {np.mean(gr>5):.3f}; >10: {np.mean(gr>10):.3f}")
sgr = np.array(list(sgrates.values()))
print(f"  SIGNED slope per well: median={np.median(sgr):+.3f} frac negative(deeper-overshoot trend)={np.mean(sgr<0):.3f} frac positive={np.mean(sgr>0):.3f}")

# ---------------------------------------------------------------------------
# PART 3: Onset vs leaving the convex hull
# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("PART 3: Breakaway MD vs hull-exit MD (md_cross0)")
print("="*78)
# breakaway MD per well: first md where rolling(~75ft) mean |err_fin| exceeds
#   max(5ft, 1.5*first100 level). Use the per-well sorted arrays.
THR_ABS = 5.0
THR_MULT = 1.5
ROLL = 75
breakaway = {}
first_lvl = {}
for i, w in enumerate(uniq):
    s, t = starts[i], starts[i+1]
    x = md_s[s:t]; y = np.abs(ef_s[s:t])
    # sort by md within well
    o = np.argsort(x)
    x = x[o]; y = y[o]
    if len(x) < ROLL: continue
    base = y[:min(100, len(x))].mean()
    first_lvl[w] = base
    thr = max(THR_ABS, THR_MULT*base)
    # rolling mean
    csum = np.cumsum(np.insert(y, 0, 0))
    rm = (csum[ROLL:] - csum[:-ROLL]) / ROLL  # length len-ROLL+1 offset
    rm_md = x[ROLL-1:]
    idx = np.where(rm > thr)[0]
    breakaway[w] = rm_md[idx[0]] if len(idx) else np.nan  # nan = never breaks away

W2 = W.copy()
W2["breakaway_md"] = pd.Series(breakaway)
W2["first_lvl"] = pd.Series(first_lvl)
W2["grate"] = pd.Series(grates)

never = W2["breakaway_md"].isna().sum()
print(f"wells that NEVER break away (stay accurate): {never} / {len(W2)} ({never/len(W2):.1%})")
bk = W2.dropna(subset=["breakaway_md"])
print(f"wells that DO break away: {len(bk)}; median breakaway_md={bk['breakaway_md'].median():.0f}ft "
      f"p10={bk['breakaway_md'].quantile(.1):.0f} p90={bk['breakaway_md'].quantile(.9):.0f}")

# Compare to hull exit. md_cross0 = -1 means never exits hull (stays interior)
exits = W2[W2["md_cross0"] > 0].copy()
print(f"\nwells that EXIT hull (md_cross0>0): {len(exits)}; never-exit (interior whole way): {(W2['md_cross0']<=0).sum()}")
# among wells that both break away and exit hull, correlate
both = W2[(W2["md_cross0"] > 0) & W2["breakaway_md"].notna()].copy()
print(f"wells that BOTH exit hull AND break away: {len(both)}")
if len(both) > 5:
    r = np.corrcoef(both["md_cross0"], both["breakaway_md"])[0,1]
    print(f"  corr(md_cross0, breakaway_md) = {r:.3f}")
    rs = both[["md_cross0","breakaway_md"]].corr(method="spearman").iloc[0,1]
    print(f"  spearman = {rs:.3f}")
    diff = both["breakaway_md"] - both["md_cross0"]  # >0 breakaway AFTER exit; <0 before
    print(f"  breakaway - hull_exit: median={diff.median():+.0f}ft mean={diff.mean():+.0f}ft")
    print(f"  frac break away BEFORE exiting hull (diff<0): {np.mean(diff<0):.3f}")
    print(f"  frac break away AFTER  exiting hull (diff>0): {np.mean(diff>0):.3f}")
    print(f"  frac roughly coincident (|diff|<=200ft): {np.mean(np.abs(diff)<=200):.3f}")

# Does breaking-away well tend to be one that exits hull? (contingency)
W2["does_break"] = W2["breakaway_md"].notna()
W2["does_exit"]  = W2["md_cross0"] > 0
ct = pd.crosstab(W2["does_exit"], W2["does_break"])
print("\nContingency (rows=exits hull, cols=breaks away):")
print(ct)
# of wells that break away, what frac exit the hull?
br = W2[W2["does_break"]]
print(f"  of breaking-away wells, frac that exit hull: {br['does_exit'].mean():.3f}")
nb_ = W2[~W2["does_break"]]
print(f"  of NON-breaking wells, frac that exit hull: {nb_['does_exit'].mean():.3f}")

# ---------------------------------------------------------------------------
# PART 4: Archetypes by onset
# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("PART 4: Archetypes by onset")
print("="*78)
a_first = W2["err_fin_first100"].abs()
a_last  = W2["err_fin_last100"].abs()
GOOD = 3.0   # |err| <= 3ft considered good
def classify(row):
    f = abs(row["err_fin_first100"]); l = abs(row["err_fin_last100"])
    bk = row["breakaway_md"]
    if f <= GOOD and l <= GOOD and pd.isna(bk):
        return "a_flat_good"
    if f > GOOD:
        return "d_bad_from_PS"
    # f<=GOOD (starts good)
    if pd.isna(bk):
        # never broke away but last100 may be moderately worse -> gradual
        if l > GOOD:
            return "b_gradual_drift"
        return "a_flat_good"
    # broke away at some md
    return "c_good_then_breakaway"
W2["arch"] = W2.apply(classify, axis=1)
print("Counts per archetype:")
print(W2["arch"].value_counts())
print("\nPer-archetype stats:")
hdr = f"{'arch':>22} {'n':>4} {'|first100|':>10} {'|last100|':>10} {'rmse_fin':>9} {'rmse_flat':>10} {'grate':>7} {'frcExt':>7}"
print(hdr)
for a, g in W2.groupby("arch"):
    print(f"{a:>22} {len(g):>4} {g['err_fin_first100'].abs().mean():10.2f} "
          f"{g['err_fin_last100'].abs().mean():10.2f} {g['rmse_fin'].mean():9.2f} "
          f"{g['rmse_flat'].mean():10.2f} {g['grate'].mean():7.2f} {g['frac_extrap'].mean():7.2f}")

# good-then-breakaway: typical breakaway location
gtb = W2[W2["arch"] == "c_good_then_breakaway"].copy()
print(f"\nGOOD-THEN-BREAKAWAY ({len(gtb)} wells):")
print(f"  breakaway_md: median={gtb['breakaway_md'].median():.0f}ft "
      f"p25={gtb['breakaway_md'].quantile(.25):.0f} p75={gtb['breakaway_md'].quantile(.75):.0f}")
# frac_along at breakaway: need per-well. compute frac at breakaway md
gtb_fa = []
for w in gtb.index:
    i = np.where(uniq == w)[0]
    if not len(i): continue
    i = i[0]; s,t = starts[i], starts[i+1]
    x = md_s[s:t]; o = np.argsort(x); x=x[o]
    fa_s = frac[order][s:t][o]
    bkmd = gtb.loc[w,"breakaway_md"]
    j = np.searchsorted(x, bkmd)
    if j < len(fa_s): gtb_fa.append(fa_s[j])
gtb_fa = np.array(gtb_fa)
if len(gtb_fa):
    print(f"  frac_along at breakaway: median={np.median(gtb_fa):.3f} "
          f"p25={np.percentile(gtb_fa,25):.3f} p75={np.percentile(gtb_fa,75):.3f}")
print(f"  of GTB wells, frac that exit hull: {(gtb['md_cross0']>0).mean():.3f}")

# rmse summary by archetype (pooled point-weighted within archetype)
print("\nPooled (point-weighted) RMSE fin/flat per archetype:")
arch_of_w = dict(zip(W2.index, W2["arch"]))
arch_pt = np.array([arch_of_w.get(w, "?") for w in wid])
for a in ["a_flat_good","b_gradual_drift","c_good_then_breakaway","d_bad_from_PS"]:
    m = arch_pt == a
    if m.sum()==0: continue
    print(f"  {a:>22}: n_pts={m.sum():>9,} rmse_fin={np.sqrt(np.mean(e_fin[m]**2)):6.2f} "
          f"rmse_flat={np.sqrt(np.mean(e_flat[m]**2)):6.2f}")

# ---------------------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# (a) error vs md band: |fin|,|raw|,|flat|, signed fin
ax = axes[0,0]
mid = (rows1[:,0]+rows1[:,1])/2
ax.plot(mid, rows1[:,3], "-o", ms=3, label="|err_fin| (production)", color="C0")
ax.plot(mid, rows1[:,4], "-s", ms=3, label="|err_raw| (UK)", color="C1")
ax.plot(mid, rows1[:,5], "-^", ms=3, label="|err_flat| (persistence)", color="C2")
ax.plot(mid, rows1[:,6], "--", lw=1.5, label="signed err_fin", color="C3")
ax.axhline(0, color="k", lw=.5)
ax.set_xlabel("md_from_ps (ft into eval zone)"); ax.set_ylabel("error (ft)")
ax.set_title("(a) 誤差 vs 評価ゾーンへの進入距離 (100ft bin)")
ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_xlim(0, 3000)

# (b) archetype example wells: |err_fin| vs md
ax = axes[0,1]
def well_curve(w):
    i = np.where(uniq==w)[0][0]; s,t=starts[i],starts[i+1]
    x=md_s[s:t]; y=np.abs(ef_s[s:t]); o=np.argsort(x)
    return x[o], y[o]
examples = {}
for a in ["a_flat_good","b_gradual_drift","c_good_then_breakaway","d_bad_from_PS"]:
    g = W2[W2["arch"]==a]
    if len(g):
        # pick a representative: median rmse_fin
        wpick = (g["rmse_fin"]-g["rmse_fin"].median()).abs().idxmin()
        examples[a]=wpick
colmap={"a_flat_good":"C2","b_gradual_drift":"C4","c_good_then_breakaway":"C0","d_bad_from_PS":"C3"}
for a,w in examples.items():
    x,y = well_curve(w)
    # smooth rolling 50
    if len(y)>=50:
        c=np.cumsum(np.insert(y,0,0)); ys=(c[50:]-c[:-50])/50; xs=x[49:]
    else: xs,ys=x,y
    ax.plot(xs, ys, label=f"{a} ({w})", color=colmap[a], lw=1.5)
    if a=="c_good_then_breakaway" and pd.notna(W2.loc[w,"breakaway_md"]):
        ax.axvline(W2.loc[w,"breakaway_md"], color="C0", ls=":", lw=1)
ax.set_xlabel("md_from_ps (ft)"); ax.set_ylabel("|err_fin| rolling50 (ft)")
ax.set_title("(b) アーキタイプ別 代表井の誤差成長")
ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set_xlim(0,3000)

# (c) breakaway vs hull-exit scatter
ax = axes[1,0]
sc = both
ax.scatter(sc["md_cross0"], sc["breakaway_md"], s=14, alpha=.5,
           c=sc["frac_extrap"], cmap="viridis")
lim = max(sc["md_cross0"].max(), sc["breakaway_md"].max())*1.05
ax.plot([0,lim],[0,lim],"k--",lw=1,label="y=x (一致)")
ax.set_xlabel("md_cross0 = hull退出MD (ft)")
ax.set_ylabel("breakaway_md = 誤差急増MD (ft)")
ax.set_title(f"(c) 誤差急増 vs hull退出 (r={np.corrcoef(both['md_cross0'],both['breakaway_md'])[0,1]:.2f})")
ax.legend(fontsize=8); ax.grid(alpha=.3)
cb=plt.colorbar(ax.collections[0], ax=ax); cb.set_label("frac_extrap", fontsize=8)

# (d) per-well growth rate distribution + archetype counts
ax = axes[1,1]
ax.hist(np.clip(gr,-2,20), bins=60, color="C0", alpha=.7)
ax.axvline(np.median(gr), color="r", ls="--", label=f"median={np.median(gr):.2f}")
ax.set_xlabel("成長率 |err_fin|/MD (ft-err / 1000ft-MD, clip20)")
ax.set_ylabel("井数"); ax.set_title("(d) 井別 誤差成長率の分布")
ax.legend(fontsize=8); ax.grid(alpha=.3)
# inset text: archetype counts
vc = W2["arch"].value_counts()
txt = "\n".join([f"{k}: {v}" for k,v in vc.items()])
ax.text(0.97,0.95, txt, transform=ax.transAxes, ha="right", va="top",
        fontsize=8, bbox=dict(boxstyle="round", fc="white", alpha=.8))

plt.suptitle("Q3: 予測はどこからずれ始めるか (full 773 train wells)", fontsize=14, y=1.0)
plt.tight_layout()
plt.savefig(FIG, dpi=110, bbox_inches="tight")
print(f"\nfigure saved -> {FIG}")
