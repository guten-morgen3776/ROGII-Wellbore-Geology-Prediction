"""
SKEPTIC verification of CLAIM:
"UK has PF-style confidently-wrong failures: low-knerr (confident) wells that
are nonetheless badly wrong, including UK doubling the persistence error."

Independent recompute with DIFFERENT slicing than analyst:
- analyst used knerr_min<=Q25 fixed-quantile, counted thresholds.
- I (a) reproduce that, (b) use a sharper confidence def (BOTH knerr_min low AND
  knerr_spread low = internally-consistent good fit), (c) compare the
  confidently-wrong rate to the rate in OTHER knerr bands (is it really worse at
  the confident end, or just the global tail?), (d) verify well d543916f,
  (e) measure "UK doubles persistence" specifically (rmse_fin >= 2*rmse_flat).
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]
N = len(w)
ne = w["n_eval"].values
print("N wells", N, " groups", w["tw_group"].nunique())

# ------------------------------------------------------------------
# (a) reproduce analyst's exact numbers (my own independent slicing)
# ------------------------------------------------------------------
print("\n=== (a) reproduce analyst Q25 knerr_min confident subset ===")
q25 = w["knerr_min"].quantile(0.25)
conf = w[w["knerr_min"] <= q25]
print(f"Q25 thr={q25:.4f}  n_conf={len(conf)}")
for thr in [10, 15]:
    r = (conf["rmse_fin"] > thr).mean()
    print(f"  conf rmse_fin>{thr}ft : {100*r:.1f}%  (n={int((conf['rmse_fin']>thr).sum())})")
worse = (conf["rmse_fin"] > conf["rmse_flat"]).mean()
print(f"  conf UK worse than persistence: {100*worse:.1f}%")

# ------------------------------------------------------------------
# (b) sharper confidence: knerr_min low AND knerr_spread low (consistent fit)
# ------------------------------------------------------------------
print("\n=== (b) sharper confidence: knerr_min<=Q25 AND knerr_spread<=median ===")
spr_med = w["knerr_spread"].median()
conf2 = w[(w["knerr_min"] <= q25) & (w["knerr_spread"] <= spr_med)]
print(f"n_conf2={len(conf2)}")
for thr in [10, 15]:
    print(f"  conf2 rmse_fin>{thr}ft : {100*(conf2['rmse_fin']>thr).mean():.1f}%")
print(f"  conf2 UK worse than persistence: {100*(conf2['rmse_fin']>conf2['rmse_flat']).mean():.1f}%")

# ------------------------------------------------------------------
# (c) SKEPTIC LENS: is confidently-wrong worse at confident end, or just
#     the universal background tail rate? Compare across knerr quartiles.
# ------------------------------------------------------------------
print("\n=== (c) bad-rate by knerr_min quartile (skeptic: is Q1 special?) ===")
w["kq"] = pd.qcut(w["knerr_min"], 4, labels=["Q1(conf)", "Q2", "Q3", "Q4(unsure)"])
tab = w.groupby("kq", observed=True).agg(
    n=("rmse_fin", "size"),
    pct_gt10=("rmse_fin", lambda s: 100*(s > 10).mean()),
    pct_gt15=("rmse_fin", lambda s: 100*(s > 15).mean()),
    med_fin=("rmse_fin", "median"),
)
# worse-than-flat per quartile
w["worse"] = (w["rmse_fin"] > w["rmse_flat"]).astype(int)
w["dbl"] = (w["rmse_fin"] >= 2*w["rmse_flat"]).astype(int)
tab["pct_worse"] = w.groupby("kq", observed=True)["worse"].mean()*100
tab["pct_double"] = w.groupby("kq", observed=True)["dbl"].mean()*100
print(tab.round(2).to_string())

# ------------------------------------------------------------------
# (d) verify the egregious example well d543916f
# ------------------------------------------------------------------
print("\n=== (d) egregious well d543916f ===")
# index may be wid string
hit = None
for ix in w.index:
    if str(ix).startswith("d543916f") or str(ix) == "d543916f":
        hit = ix; break
if hit is None and "wid" in w.columns:
    m = w[w["wid"].astype(str).str.startswith("d543916f")]
    hit = m.index[0] if len(m) else None
if hit is not None:
    r = w.loc[hit]
    print(f"  wid={hit}  knerr_min={r['knerr_min']:.2f}  rmse_fin={r['rmse_fin']:.2f}  rmse_flat={r['rmse_flat']:.2f}")
else:
    print("  d543916f NOT FOUND by prefix; showing global worst confident well:")
    eg = conf.sort_values("rmse_fin", ascending=False).head(3)
    print(eg[["knerr_min", "rmse_fin", "rmse_flat"]].round(2).to_string())

# ------------------------------------------------------------------
# (e) "UK doubling persistence" among confident wells, explicitly
# ------------------------------------------------------------------
print("\n=== (e) UK doubles persistence (rmse_fin>=2*rmse_flat) ===")
dbl_conf = (conf["rmse_fin"] >= 2*conf["rmse_flat"]).sum()
print(f"  confident wells with rmse_fin>=2*rmse_flat: {dbl_conf} ({100*dbl_conf/len(conf):.1f}%)")
print(f"  all wells with rmse_fin>=2*rmse_flat: {int(w['dbl'].sum())} ({100*w['dbl'].mean():.1f}%)")
# worst confident doublers
cd = conf[conf["rmse_fin"] >= 2*conf["rmse_flat"]].sort_values("rmse_fin", ascending=False)
print("  worst confident doublers:")
print(cd[["knerr_min", "rmse_fin", "rmse_flat"]].head(5).round(2).to_string())

# ------------------------------------------------------------------
# FIGURE
# ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
a = ax[0]
sc = a.scatter(w["knerr_min"], w["rmse_fin"], c=w["worse"], cmap="coolwarm", s=12, alpha=0.6)
a.axvline(q25, color="k", ls=":", label=f"knerr Q25={q25:.1f}")
a.plot([0, 40], [0, 40], "gray", lw=0.8)
a.axhline(15, color="purple", ls="--", lw=0.8, label="rmse_fin=15")
a.set_xlim(0, 40); a.set_ylim(0, 40)
a.set_xlabel("knerr_min (low=confident)"); a.set_ylabel("rmse_fin")
a.set_title("confident(left) + bad(top) = confidently-wrong\nred=worse than persistence")
a.legend(fontsize=8); a.grid(alpha=0.3)

a = ax[1]
x = np.arange(4)
a.bar(x-0.2, tab["pct_gt10"], 0.2, label="%>10ft")
a.bar(x, tab["pct_gt15"], 0.2, label="%>15ft")
a.bar(x+0.2, tab["pct_worse"], 0.2, label="%worse than flat")
a.set_xticks(x); a.set_xticklabels(tab.index)
a.set_ylabel("%"); a.set_title("(c) bad-rate by knerr quartile\nskeptic: monotone with knerr?")
a.legend(fontsize=8); a.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("EXP/exp105/v_skeptic_confwrong.png", dpi=110)
print("\nsaved EXP/exp105/v_skeptic_confwrong.png")
