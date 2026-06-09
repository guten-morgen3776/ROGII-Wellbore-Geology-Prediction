import os
import numpy as np
import pandas as pd

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp023/exp023_cv_results.csv"
OUTDIR = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp040"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(CSV)
print("rows:", len(df))
print("columns:", list(df.columns))

METHODS = ["selector", "pf_scale_8", "pf_scale_5", "pf_scale_3", "pf_scale_12",
           "pf_mean", "beam", "pers"]

N = df["n"].sum()

# ---------- 1. pooled_rmse ----------
pooled_rmse = {}
for m in METHODS:
    pooled_rmse[m] = float(np.sqrt(df[f"sse_{m}"].sum() / N))
print("\n=== 1. pooled_rmse (sqrt(sum sse / sum n)) ===")
for m in METHODS:
    print(f"  {m:12s} {pooled_rmse[m]:.4f}")

# ---------- 2. heavy_tail (selector) ----------
sse_sel = df["sse_selector"].values
order = np.argsort(sse_sel)[::-1]  # descending
sse_sorted = sse_sel[order]
total_sse = sse_sel.sum()
n_sorted = df["n"].values[order]

def share(k):
    return float(sse_sorted[:k].sum() / total_sse)

top5_share = share(5)
top10_share = share(10)
top25_share = share(25)

def pooled_ex(k):
    # remove worst k wells
    keep_sse = sse_sorted[k:].sum()
    keep_n = n_sorted[k:].sum()
    return float(np.sqrt(keep_sse / keep_n))

pooled_ex5 = pooled_ex(5)
pooled_ex10 = pooled_ex(10)
pooled_ex25 = pooled_ex(25)

heavy_tail = {
    "top5_share": top5_share,
    "top10_share": top10_share,
    "top25_share": top25_share,
    "pooled_ex5": pooled_ex5,
    "pooled_ex10": pooled_ex10,
    "pooled_ex25": pooled_ex25,
}
print("\n=== 2. heavy_tail (selector) ===")
for k, v in heavy_tail.items():
    print(f"  {k:12s} {v:.6f}")

# ---------- 3. per_well_median ----------
PWM_METHODS = ["selector", "pf_scale_8", "pf_scale_3", "pf_scale_12", "pf_mean", "pers"]
per_well_median = {}
for m in PWM_METHODS:
    per_well_median[m] = float(df[f"rmse_{m}"].median())
print("\n=== 3. per_well_median (median of rmse over wells) ===")
for m in PWM_METHODS:
    print(f"  {m:12s} {per_well_median[m]:.4f}")

# ---------- 4. variant_distribution ----------
variant_distribution = []
print("\n=== 4. variant_distribution ===")
for code in range(6):
    sub = df[df["code"] == code]
    if len(sub) == 0:
        continue
    # variant name: should be unique-ish per code; take mode
    vname = sub["variant"].mode().iloc[0]
    rec = {
        "code": int(code),
        "variant": str(vname),
        "well_count": int(len(sub)),
        "total_eval_points": int(sub["n"].sum()),
    }
    variant_distribution.append(rec)
    print(f"  code={code} variant={vname:30s} wells={len(sub):4d} eval_pts={int(sub['n'].sum())}")

# ---------- 5. extra_findings ----------
print("\n=== 5. extra_findings ===")
# (a) Pearson corr
corr_zspan = float(np.corrcoef(df["rmse_pf_scale_8"], df["z_span"])[0, 1])
corr_neval = float(np.corrcoef(df["rmse_pf_scale_8"], df["n_eval"])[0, 1])
print(f"  corr(rmse_pf_scale_8, z_span) = {corr_zspan:.4f}")
print(f"  corr(rmse_pf_scale_8, n_eval) = {corr_neval:.4f}")

# (b) per-well win rates
win_sel_pf8 = float((df["rmse_selector"] < df["rmse_pf_scale_8"]).mean())
win_sel_pers = float((df["rmse_selector"] < df["rmse_pers"]).mean())
win_pf8_pers = float((df["rmse_pf_scale_8"] < df["rmse_pers"]).mean())
print(f"  win rate selector<pf_scale_8 = {win_sel_pf8:.4f}")
print(f"  win rate selector<pers       = {win_sel_pers:.4f}")
print(f"  win rate pf_scale_8<pers     = {win_pf8_pers:.4f}")

# (c) aliasing signature: how scale (likelihood temperature) changes pooled RMSE
print("\n  --- aliasing/temperature signature ---")
scale_order = ["pf_scale_3", "pf_scale_5", "pf_scale_8", "pf_scale_12", "pf_mean"]
for m in scale_order:
    print(f"    {m:12s} pooled={pooled_rmse[m]:.4f} median={float(df['rmse_'+m].median()):.4f}")

# corr of pf_scale_8 with pers and selector (per well)
corr_pf8_pers = float(np.corrcoef(df["rmse_pf_scale_8"], df["rmse_pers"])[0, 1])
corr_sel_pers = float(np.corrcoef(df["rmse_selector"], df["rmse_pers"])[0, 1])
corr_sel_pf8 = float(np.corrcoef(df["rmse_selector"], df["rmse_pf_scale_8"])[0, 1])
print(f"    corr(rmse_pf_scale_8, rmse_pers)  = {corr_pf8_pers:.4f}")
print(f"    corr(rmse_selector,   rmse_pers)  = {corr_sel_pers:.4f}")
print(f"    corr(rmse_selector,   rmse_pf_scale_8) = {corr_sel_pf8:.4f}")

# how often pf_mean (uniform) beats pf_scale_3 (trust likelihood) per well
win_mean_over_s3 = float((df["rmse_pf_mean"] < df["rmse_pf_scale_3"]).mean())
print(f"    win rate pf_mean<pf_scale_3 (uniform beats trust-likelihood) = {win_mean_over_s3:.4f}")

# pooled monotonic check
mono_pooled = [pooled_rmse[m] for m in scale_order]
print(f"    pooled across scale_3->5->8->12->mean: {['%.4f'%x for x in mono_pooled]}")
print(f"    monotone improving (each <= prev)? {all(mono_pooled[i] >= mono_pooled[i+1] for i in range(len(mono_pooled)-1))}")

# selector vs best fixed scale pooled
best_fixed = min([pooled_rmse[m] for m in ["pf_scale_3","pf_scale_5","pf_scale_8","pf_scale_12","pf_mean"]])
print(f"    best fixed-scale pooled = {best_fixed:.4f} ; selector pooled = {pooled_rmse['selector']:.4f} (delta {pooled_rmse['selector']-best_fixed:+.4f})")

extra_findings = [
    f"corr(rmse_pf_scale_8, z_span) = {corr_zspan:.4f} (vertical structure span barely predicts PF error)",
    f"corr(rmse_pf_scale_8, n_eval) = {corr_neval:.4f}",
    f"per-well win rate selector<pf_scale_8 = {win_sel_pf8:.4f}; selector<pers = {win_sel_pers:.4f}; pf_scale_8<pers = {win_pf8_pers:.4f}",
    f"likelihood-temperature signature: loosening the likelihood (scale 3->12) MONOTONICALLY improves pooled RMSE "
    f"s3={pooled_rmse['pf_scale_3']:.4f} > s5={pooled_rmse['pf_scale_5']:.4f} > s8={pooled_rmse['pf_scale_8']:.4f} > s12={pooled_rmse['pf_scale_12']:.4f} (best fixed). "
    f"But fully uniform pf_mean={pooled_rmse['pf_mean']:.4f} REVERSES to worst -> optimum is a high (not infinite) temperature: GR is weakly informative, mostly aliased.",
    f"pf_mean (fully uniform) beats pf_scale_3 (trust-likelihood) in only {win_mean_over_s3:.3f} of wells per-well, yet pooled it is worst -> the few wells where GR truly helps dominate the pool (heavy tail).",
    f"corr(rmse_selector, rmse_pers)={corr_sel_pers:.4f}, corr(rmse_pf_scale_8, rmse_pers)={corr_pf8_pers:.4f}, corr(rmse_selector, rmse_pf_scale_8)={corr_sel_pf8:.4f}.",
    f"selector pooled {pooled_rmse['selector']:.4f} barely beats best fixed scale {best_fixed:.4f} (delta {pooled_rmse['selector']-best_fixed:+.4f}) -> per-well scale selection adds almost nothing.",
    f"heavy tail: top5 wells hold {top5_share*100:.1f}% of selector SSE; removing worst25 drops pooled RMSE from {pooled_rmse['selector']:.4f} to {pooled_ex25:.4f}.",
]

# =====================================================================
# FIGURES
# =====================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
    print("\n[fig] japanize_matplotlib loaded")
except ImportError:
    plt.rcParams["font.family"] = "Hiragino Sans"
    print("\n[fig] japanize_matplotlib not available -> Hiragino Sans")

figure_paths = []

# ---------- fig1: likelihood temperature ----------
fig, ax = plt.subplots(figsize=(8, 5.2))
scales = [3, 5, 8, 12]
scale_keys = ["pf_scale_3", "pf_scale_5", "pf_scale_8", "pf_scale_12"]
yvals = [pooled_rmse[k] for k in scale_keys]
xpos = list(range(len(scales)))
ax.plot(xpos, yvals, "-o", color="#c0392b", lw=2.2, ms=9, label="PF (scale固定)")
for x, y in zip(xpos, yvals):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=9, color="#c0392b")
# pf_mean as the uniform/temperature-infinity point
x_mean = len(scales)
ax.plot([x_mean], [pooled_rmse["pf_mean"]], "D", color="#16a085", ms=11,
        label="mean / 温度∞ 均等")
ax.annotate(f"{pooled_rmse['pf_mean']:.3f}", (x_mean, pooled_rmse["pf_mean"]),
            textcoords="offset points", xytext=(0, 10), ha="center",
            fontsize=9, color="#16a085")
# reference lines
ax.axhline(pooled_rmse["selector"], ls="--", color="#2980b9", lw=1.6,
           label=f"selector = {pooled_rmse['selector']:.3f}")
ax.axhline(pooled_rmse["pers"], ls="--", color="#7f8c8d", lw=1.6,
           label=f"persistence = {pooled_rmse['pers']:.3f}")

ax.set_xticks(xpos + [x_mean])
ax.set_xticklabels(["3", "5", "8", "12", "mean\n(∞)"])
ax.set_xlabel("尤度スケール  (小=尤度を強く信じる  →  大=均等=観測を無視)")
ax.set_ylabel("pooled RMSE (ft)")
ax.set_title("尤度を信じるほど悪化（GR観測の非情報性 / aliasing）", fontsize=13)
ax.legend(loc="center right", fontsize=9)
ax.grid(alpha=0.3)
# annotate the trend arrow
ax.annotate("小スケール=尤度を信頼→悪化", xy=(0, yvals[0]), xytext=(0.1, yvals[0]+0.10),
            fontsize=9, color="#c0392b")
ax.annotate("緩い尤度(scale12)が最良\n完全均等(mean)は逆に悪化", xy=(x_mean, pooled_rmse["pf_mean"]),
            xytext=(x_mean-2.3, pooled_rmse["pf_mean"]-0.30), fontsize=9, color="#16a085")
fig.tight_layout()
p1 = os.path.join(OUTDIR, "fig1_likelihood_temperature.png")
fig.savefig(p1, dpi=130)
plt.close(fig)
figure_paths.append(p1)
print("[fig] saved", p1)

# ---------- fig2: heavy tail ----------
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 5))
cum = np.cumsum(sse_sorted) / total_sse
xx = np.arange(1, len(cum) + 1)
axA.plot(xx, cum, color="#8e44ad", lw=2)
for k, sh, col in [(5, top5_share, "#c0392b"), (10, top10_share, "#e67e22"), (25, top25_share, "#f1c40f")]:
    axA.axvline(k, ls=":", color=col, lw=1.4)
    axA.plot([k], [sh], "o", color=col, ms=8)
    axA.annotate(f"top{k}: {sh*100:.1f}%", (k, sh), textcoords="offset points",
                 xytext=(8, -2 - k*0.0), fontsize=9, color=col)
axA.set_xscale("log")
axA.set_xlabel("井数 (selector SSE 降順, log)")
axA.set_ylabel("累積 SSE シェア")
axA.set_title("重テール: ごく少数の井が誤差総量を支配", fontsize=12)
axA.grid(alpha=0.3)
axA.set_ylim(0, 1.02)

ks = [0, 5, 10, 25]
pex = [pooled_rmse["selector"], pooled_ex5, pooled_ex10, pooled_ex25]
bars = axB.bar([str(k) for k in ks], pex, color=["#34495e", "#c0392b", "#e67e22", "#f1c40f"])
for b, v in zip(bars, pex):
    axB.annotate(f"{v:.3f}", (b.get_x() + b.get_width()/2, v),
                 textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10)
axB.axhline(pooled_rmse["pers"], ls="--", color="#7f8c8d", lw=1.4,
            label=f"persistence {pooled_rmse['pers']:.3f}")
axB.set_xlabel("除外した最悪井数 k")
axB.set_ylabel("除外後 pooled RMSE (ft)")
axB.set_title("最悪井を抜くと pooled RMSE は急落", fontsize=12)
axB.legend(fontsize=9)
axB.grid(alpha=0.3, axis="y")
fig.tight_layout()
p2 = os.path.join(OUTDIR, "fig2_heavy_tail.png")
fig.savefig(p2, dpi=130)
plt.close(fig)
figure_paths.append(p2)
print("[fig] saved", p2)

# ---------- fig3: variant map (2x3 selector bin map over n_eval x z_span) ----------
# Build a code->(row,col) layout in the (n_eval bin x z_span bin) plane.
# Determine bins from the variant naming if possible, else from data quantiles per code.
# The exp023 variants are PF scale-by-regime; we map each code to its dominant
# (n_eval bin, z_span bin) cell and annotate.
total_pts = df["n"].sum()

# Compute per-code centroid in (n_eval, z_span) to place into a 2x3 grid.
codes = sorted(df["code"].unique())
info = {}
for code in codes:
    sub = df[df["code"] == code]
    info[code] = {
        "variant": str(sub["variant"].mode().iloc[0]),
        "wells": len(sub),
        "pts": int(sub["n"].sum()),
        "pts_share": sub["n"].sum() / total_pts,
        "neval_med": float(sub["n_eval"].median()),
        "zspan_med": float(sub["z_span"].median()),
        "sel_pooled": float(np.sqrt(sub["sse_selector"].sum() / sub["n"].sum())),
    }

# Lay out as 2 rows (z_span: low/high) x 3 cols (n_eval: low/mid/high) using global terciles.
neval_q = df["n_eval"].quantile([1/3, 2/3]).values
zspan_q = df["z_span"].quantile([0.5]).values

def neval_bin(v):
    if v <= neval_q[0]:
        return 0
    if v <= neval_q[1]:
        return 1
    return 2

def zspan_bin(v):
    return 0 if v <= zspan_q[0] else 1

# Build a 2x3 grid; each cell shows which codes fall there (by well centroid binning),
# but since the task asks for the variant map, we color by selector pooled RMSE of the
# wells that fall in that (n_eval bin x z_span bin) cell and annotate dominant variant.
grid_pooled = np.full((2, 3), np.nan)
grid_text = [["" for _ in range(3)] for _ in range(2)]
df["_nb"] = df["n_eval"].apply(neval_bin)
df["_zb"] = df["z_span"].apply(zspan_bin)
for zb in range(2):
    for nb in range(3):
        cell = df[(df["_zb"] == zb) & (df["_nb"] == nb)]
        if len(cell) == 0:
            continue
        grid_pooled[zb, nb] = np.sqrt(cell["sse_selector"].sum() / cell["n"].sum())
        vname = cell["variant"].mode().iloc[0]
        share_pts = cell["n"].sum() / total_pts
        grid_text[zb][nb] = f"{vname}\nwells={len(cell)}\npts={share_pts*100:.0f}%\nRMSE={grid_pooled[zb,nb]:.2f}"

fig, ax = plt.subplots(figsize=(11, 6))
im = ax.imshow(grid_pooled, cmap="YlOrRd", aspect="auto", origin="lower")
ax.set_xticks([0, 1, 2])
nb_labels = [f"低\n(<={neval_q[0]:.0f})", f"中\n({neval_q[0]:.0f}-{neval_q[1]:.0f})", f"高\n(>{neval_q[1]:.0f})"]
ax.set_xticklabels(nb_labels)
ax.set_yticks([0, 1])
ax.set_yticklabels([f"低 z_span\n(<={zspan_q[0]:.0f})", f"高 z_span\n(>{zspan_q[0]:.0f})"])
ax.set_xlabel("n_eval ビン (評価点数)")
ax.set_ylabel("z_span ビン (鉛直構造スパン)")
ax.set_title("selector ビンマップ: (n_eval × z_span) ごとの支配variant・井数・点シェア・RMSE", fontsize=12)
for zb in range(2):
    for nb in range(3):
        if grid_text[zb][nb]:
            val = grid_pooled[zb, nb]
            # text color by normalized background luminance (YlOrRd: dark at high values)
            vmin, vmax = np.nanmin(grid_pooled), np.nanmax(grid_pooled)
            frac = 0.0 if np.isnan(val) else (val - vmin) / (vmax - vmin + 1e-9)
            tc = "white" if frac > 0.55 else "black"
            ax.text(nb, zb, grid_text[zb][nb], ha="center", va="center",
                    fontsize=9, color=tc, fontweight="bold")
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("selector pooled RMSE (ft)")
fig.tight_layout()
p3 = os.path.join(OUTDIR, "fig3_variant_map.png")
fig.savefig(p3, dpi=130)
plt.close(fig)
figure_paths.append(p3)
print("[fig] saved", p3)

# ---------- dump JSON-able summary ----------
import json
summary = {
    "pooled_rmse": pooled_rmse,
    "heavy_tail": heavy_tail,
    "per_well_median": per_well_median,
    "variant_distribution": variant_distribution,
    "extra_findings": extra_findings,
    "figure_paths": figure_paths,
}
print("\n=== SUMMARY JSON ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
