"""
exp157 A3 — acquisition / processing fingerprints & distributional differences
hz GR vs tw GR, full 773 train.

5 checks:
 1. Sampling exactness: hz MD step==1.0, tw TVT step==0.5 (exceptions/gaps).
 2. Quantization granularity: decimal places / smallest increment (gcd of diffs).
 3. Dynamic range / saturation / clipping: per-well min/max/p1/p99, negatives, stuck runs.
 4. Distributional shape within MATCHED GEOLOGY (known zone matched pairs, tw Geology label
    attached at matched TVT): median, robust std (MAD), skew, kurtosis, KS, Q-Q. Pooled.
 5. Tail / spike statistics within matched geology.

Leak guard: matched comparison uses known zone only (TVT_input non-NaN). True TVT in TRAIN is
used ONLY for the matched-rock interpolation axis (sensor characterization, allowed for A1-A3).
"""
import glob, os, time, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
for _f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Apple SD Gothic Neo"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = _f
        break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def decimals_of(arr, maxdec=8):
    """Count decimal places needed to represent each value exactly (cap at maxdec)."""
    out = np.zeros(len(arr), dtype=int)
    a = np.asarray(arr, float)
    for d in range(maxdec + 1):
        scaled = a * (10.0 ** d)
        ok = np.abs(scaled - np.round(scaled)) < 1e-6 * np.maximum(1.0, np.abs(scaled))
        newly = ok & (out == 0) & (d > 0)
        out[newly] = d
    # values that are integers -> 0; mark non-resolved (full float) as maxdec+1
    intmask = np.abs(a - np.round(a)) < 1e-9
    out[intmask] = 0
    unresolved = (out == 0) & (~intmask)
    out[unresolved] = maxdec + 1
    return out


hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
wells = [os.path.basename(f).split("__")[0] for f in hz_files]
log(f"wells = {len(wells)}")

# ---- accumulators ----
# (1) sampling
hz_step_mode = []; hz_step_offgrid = []; hz_n = []
tw_step_mode = []; tw_step_offgrid = []; tw_n = []
hz_gap_wells = 0; tw_gap_wells = 0  # wells with any internal gap > nominal step

# (2) quantization: smallest increment (grid) via robust gcd-like + decimal place histogram
hz_dec_counts = np.zeros(10, dtype=np.int64)
tw_dec_counts = np.zeros(10, dtype=np.int64)
hz_min_incr = []; tw_min_incr = []  # smallest positive |diff| per well

# (3) dynamic range
rows_range = []
hz_neg = 0; tw_neg = 0; hz_tot = 0; tw_tot = 0
hz_stuck = 0; tw_stuck = 0
hz_globalmax = []; tw_globalmax = []
hz_globalmin = []; tw_globalmin = []

# (4)/(5) matched-geology pairs (pooled, subsample to keep memory bounded)
GEO_PAIRS = {}   # geo -> list of (gr_hz, gr_tw) arrays
RNG = np.random.default_rng(0)
MAXP_PER_WELL = 400  # subsample per well per accumulation to bound pooled size


def stuck_count(g):
    if g.size < 5:
        return 0
    d0 = np.diff(g) == 0
    runs = np.diff(np.concatenate(([0], d0.astype(int), [0])))
    s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
    return int(np.sum([(b - a + 1) for a, b in zip(s, e) if (b - a + 1) >= 3]))


t0 = time.time()
for wi, w in enumerate(wells):
    hz = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    md = hz["MD"].to_numpy(); grh = hz["GR"].to_numpy()
    tvt = hz["TVT"].to_numpy(); tin = hz["TVT_input"].to_numpy()
    ttvt = tw["TVT"].to_numpy(); tgr = tw["GR"].to_numpy()
    tgeo = np.array([str(x) for x in tw["Geology"].tolist()], dtype=object)

    # ---- (1) sampling exactness ----
    dmd = np.diff(md)
    hz_n.append(len(md))
    if len(dmd):
        st = stats.mode(np.round(dmd, 4), keepdims=False).mode
        hz_step_mode.append(float(st))
        hz_step_offgrid.append(int(np.sum(np.abs(dmd - 1.0) > 1e-4)))
        if np.any(dmd > 1.0 + 1e-4):
            hz_gap_wells += 1
    dtt = np.diff(ttvt[np.isfinite(ttvt)])
    tw_n.append(len(ttvt))
    if len(dtt):
        st = stats.mode(np.round(dtt, 4), keepdims=False).mode
        tw_step_mode.append(float(st))
        tw_step_offgrid.append(int(np.sum(np.abs(dtt - 0.5) > 1e-4)))
        if np.any(dtt > 0.5 + 1e-4):
            tw_gap_wells += 1

    # ---- (2) quantization ----
    gh = grh[np.isfinite(grh)]; gt = tgr[np.isfinite(tgr)]
    if gh.size:
        dc = decimals_of(gh[:2000] if gh.size > 2000 else gh)
        for d in dc:
            hz_dec_counts[min(d, 9)] += 1
        dd = np.abs(np.diff(np.unique(np.round(gh, 6))))
        dd = dd[dd > 1e-9]
        if dd.size:
            hz_min_incr.append(float(np.min(dd)))
    if gt.size:
        dc = decimals_of(gt[:2000] if gt.size > 2000 else gt)
        for d in dc:
            tw_dec_counts[min(d, 9)] += 1
        dd = np.abs(np.diff(np.unique(np.round(gt, 6))))
        dd = dd[dd > 1e-9]
        if dd.size:
            tw_min_incr.append(float(np.min(dd)))

    # ---- (3) dynamic range / saturation ----
    rec = dict(well=w)
    if gh.size:
        hz_tot += gh.size; hz_neg += int(np.sum(gh < 0)); hz_stuck += stuck_count(gh)
        rec.update(hz_min=float(gh.min()), hz_max=float(gh.max()),
                   hz_p1=float(np.percentile(gh, 1)), hz_p99=float(np.percentile(gh, 99)))
        hz_globalmax.append(gh.max()); hz_globalmin.append(gh.min())
    if gt.size:
        tw_tot += gt.size; tw_neg += int(np.sum(gt < 0)); tw_stuck += stuck_count(gt)
        rec.update(tw_min=float(gt.min()), tw_max=float(gt.max()),
                   tw_p1=float(np.percentile(gt, 1)), tw_p99=float(np.percentile(gt, 99)))
        tw_globalmax.append(gt.max()); tw_globalmin.append(gt.min())
    rows_range.append(rec)

    # ---- (4)/(5) matched-geology pairs (known zone) ----
    known = np.isfinite(tin)
    tvt_h = tvt[known]; gr_h = grh[known]
    ok = np.isfinite(tvt_h) & np.isfinite(gr_h)
    tvt_h, gr_h = tvt_h[ok], gr_h[ok]
    m = np.isfinite(ttvt) & np.isfinite(tgr)
    tt2, tg2, geo2 = ttvt[m], tgr[m], tgeo[m]
    if len(tvt_h) >= 100 and len(tt2) >= 50:
        order = np.argsort(tt2); tt2, tg2, geo2 = tt2[order], tg2[order], geo2[order]
        inb = (tvt_h >= tt2.min()) & (tvt_h <= tt2.max())
        if inb.sum() >= 100:
            tvt_i, gr_i = tvt_h[inb], gr_h[inb]
            gtw = np.interp(tvt_i, tt2, tg2)
            # nearest typewell geology label (use searchsorted nearest)
            idx = np.searchsorted(tt2, tvt_i)
            idx = np.clip(idx, 0, len(tt2) - 1)
            idxm1 = np.clip(idx - 1, 0, len(tt2) - 1)
            pick = np.where(np.abs(tt2[idx] - tvt_i) <= np.abs(tt2[idxm1] - tvt_i), idx, idxm1)
            glab = geo2[pick]
            # per-well DEMEAN to remove per-well level offset (so shape comparison is offset-free)
            Lw = np.median(gr_i - gtw)
            gr_i_d = gr_i - Lw   # hz aligned to tw level for this well
            for g in np.unique(glab):
                if g in ("nan", "", "None"):
                    continue
                mm = glab == g
                if mm.sum() < 10:
                    continue
                xh = gr_i_d[mm]; xt = gtw[mm]
                if xh.size > MAXP_PER_WELL:
                    sel = RNG.choice(xh.size, MAXP_PER_WELL, replace=False)
                    xh, xt = xh[sel], xt[sel]
                GEO_PAIRS.setdefault(g, []).append((xh.astype(np.float32), xt.astype(np.float32)))

    if (wi + 1) % 200 == 0:
        log(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")

df_range = pd.DataFrame(rows_range)
df_range.to_csv(os.path.join(HERE, "a3_per_well_range.csv"), index=False)

# ================= summaries =================
def robust(arr):
    a = np.asarray(arr, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), mad=float(stats.median_abs_deviation(a)),
                mean=float(a.mean()), std=float(a.std()), n=int(a.size))

# (1) sampling
hz_step_mode = np.array(hz_step_mode); tw_step_mode = np.array(tw_step_mode)
samp = dict(
    hz_step_mode_unique=[float(x) for x in np.unique(np.round(hz_step_mode, 4))],
    hz_wells_step_ne_1=int(np.sum(np.abs(hz_step_mode - 1.0) > 1e-4)),
    hz_total_offgrid_intervals=int(np.sum(hz_step_offgrid)),
    hz_total_intervals=int(np.sum([n - 1 for n in hz_n])),
    hz_wells_with_gaps=int(hz_gap_wells),
    tw_step_mode_unique=[float(x) for x in np.unique(np.round(tw_step_mode, 4))],
    tw_per_well_dominant_step_counts={str(float(s)): int(np.sum(np.abs(tw_step_mode - s) < 1e-3))
                                      for s in np.unique(np.round(tw_step_mode, 3))},
    tw_wells_step_ne_05=int(np.sum(np.abs(tw_step_mode - 0.5) > 1e-4)),
    tw_total_offgrid_intervals=int(np.sum(tw_step_offgrid)),
    tw_total_intervals=int(np.sum([n - 1 for n in tw_n])),
    tw_wells_with_gaps=int(tw_gap_wells),
)

# (2) quantization
quant = dict(
    hz_decimal_hist={str(i): int(hz_dec_counts[i]) for i in range(10)},
    tw_decimal_hist={str(i): int(tw_dec_counts[i]) for i in range(10)},
    hz_min_incr=robust(hz_min_incr),
    tw_min_incr=robust(tw_min_incr),
    hz_frac_full_float=float(hz_dec_counts[9] / max(hz_dec_counts.sum(), 1)),
    tw_frac_2dec_or_less=float(tw_dec_counts[:3].sum() / max(tw_dec_counts.sum(), 1)),
)

# (3) dynamic range
rng = dict(
    hz_globalmin=robust(hz_globalmin), hz_globalmax=robust(hz_globalmax),
    tw_globalmin=robust(tw_globalmin), tw_globalmax=robust(tw_globalmax),
    hz_p1=robust(df_range.get("hz_p1")), hz_p99=robust(df_range.get("hz_p99")),
    tw_p1=robust(df_range.get("tw_p1")), tw_p99=robust(df_range.get("tw_p99")),
    hz_neg=int(hz_neg), tw_neg=int(tw_neg), hz_tot=int(hz_tot), tw_tot=int(tw_tot),
    hz_stuck_pct=float(hz_stuck / max(hz_tot, 1) * 100),
    tw_stuck_pct=float(tw_stuck / max(tw_tot, 1) * 100),
)

# (4)/(5) matched-geology distributional shape (pooled, per-well-demeaned hz)
geo_stats = {}
geo_order = sorted(GEO_PAIRS.keys(), key=lambda g: -sum(len(a[0]) for a in GEO_PAIRS[g]))
for g in geo_order:
    xh = np.concatenate([p[0] for p in GEO_PAIRS[g]]).astype(float)
    xt = np.concatenate([p[1] for p in GEO_PAIRS[g]]).astype(float)
    if xh.size < 500:
        continue
    # KS on shape: center both to their own median to compare SHAPE not offset
    ks = stats.ks_2samp(xh - np.median(xh), xt - np.median(xt))
    geo_stats[g] = dict(
        n=int(xh.size),
        med_hz=float(np.median(xh)), med_tw=float(np.median(xt)),
        med_shift=float(np.median(xh) - np.median(xt)),
        mad_hz=float(stats.median_abs_deviation(xh)), mad_tw=float(stats.median_abs_deviation(xt)),
        mad_ratio=float(stats.median_abs_deviation(xh) / (stats.median_abs_deviation(xt) + 1e-9)),
        skew_hz=float(stats.skew(xh)), skew_tw=float(stats.skew(xt)),
        kurt_hz=float(stats.kurtosis(xh)), kurt_tw=float(stats.kurtosis(xt)),
        ks_shape=float(ks.statistic),
        # tail/spike: fraction beyond median+3*MAD (robust outlier rate)
        spike_hz=float(np.mean(xh > np.median(xh) + 3 * stats.median_abs_deviation(xh))),
        spike_tw=float(np.mean(xt > np.median(xt) + 3 * stats.median_abs_deviation(xt))),
        # high-freq fine std proxy not here (that's A2); use p99-p1 range ratio
        iqr_hz=float(np.percentile(xh, 99) - np.percentile(xh, 1)),
        iqr_tw=float(np.percentile(xt, 99) - np.percentile(xt, 1)),
    )

# pooled-all matched (offset-removed per well already)
ALL_H = np.concatenate([np.concatenate([p[0] for p in v]) for v in GEO_PAIRS.values()]).astype(float)
ALL_T = np.concatenate([np.concatenate([p[1] for p in v]) for v in GEO_PAIRS.values()]).astype(float)
ks_all = stats.ks_2samp(ALL_H - np.median(ALL_H), ALL_T - np.median(ALL_T))
pooled = dict(
    n=int(ALL_H.size),
    mad_hz=float(stats.median_abs_deviation(ALL_H)), mad_tw=float(stats.median_abs_deviation(ALL_T)),
    mad_ratio=float(stats.median_abs_deviation(ALL_H) / (stats.median_abs_deviation(ALL_T) + 1e-9)),
    skew_hz=float(stats.skew(ALL_H)), skew_tw=float(stats.skew(ALL_T)),
    kurt_hz=float(stats.kurtosis(ALL_H)), kurt_tw=float(stats.kurtosis(ALL_T)),
    ks_shape=float(ks_all.statistic),
    spike_hz=float(np.mean(ALL_H > np.median(ALL_H) + 3 * stats.median_abs_deviation(ALL_H))),
    spike_tw=float(np.mean(ALL_T > np.median(ALL_T) + 3 * stats.median_abs_deviation(ALL_T))),
)

summary = dict(sampling=samp, quantization=quant, dynamic_range=rng,
               pooled_matched_shape=pooled, geology_shape=geo_stats)
with open(os.path.join(HERE, "a3_fingerprints.json"), "w") as f:
    json.dump(summary, f, indent=2)
log("a3_fingerprints.json written")

# ---- console ----
print("\n" + "=" * 80)
print("A3 fingerprints (train 773)")
print("=" * 80)
print("[1] SAMPLING:", json.dumps(samp))
print("[2] QUANT hz dec hist:", quant["hz_decimal_hist"])
print("    QUANT tw dec hist:", quant["tw_decimal_hist"])
print(f"    hz min incr median={quant['hz_min_incr']['median']:.2e}  tw min incr median={quant['tw_min_incr']['median']:.4f}")
print(f"    hz frac full-float={quant['hz_frac_full_float']:.3f}  tw frac<=2dec={quant['tw_frac_2dec_or_less']:.3f}")
print(f"[3] RANGE hz min med={rng['hz_globalmin']['median']:.1f} max med={rng['hz_globalmax']['median']:.1f} | "
      f"tw min med={rng['tw_globalmin']['median']:.1f} max med={rng['tw_globalmax']['median']:.1f}")
print(f"    neg hz={rng['hz_neg']}/{rng['hz_tot']}  neg tw={rng['tw_neg']}/{rng['tw_tot']}  "
      f"stuck hz={rng['hz_stuck_pct']:.3f}% tw={rng['tw_stuck_pct']:.3f}%")
print(f"[4] POOLED matched shape (offset-removed): MAD ratio hz/tw={pooled['mad_ratio']:.3f}  "
      f"skew hz={pooled['skew_hz']:.2f}/tw={pooled['skew_tw']:.2f}  "
      f"kurt hz={pooled['kurt_hz']:.2f}/tw={pooled['kurt_tw']:.2f}  KS={pooled['ks_shape']:.3f}")
print(f"[5] spike-rate hz={pooled['spike_hz']:.4f} tw={pooled['spike_tw']:.4f}")
for g in geo_order[:8]:
    if g in geo_stats:
        s = geo_stats[g]
        print(f"    geo {g:6s} n={s['n']:6d} med_shift={s['med_shift']:+.2f} MADr={s['mad_ratio']:.2f} "
              f"skew {s['skew_hz']:+.2f}/{s['skew_tw']:+.2f} kurt {s['kurt_hz']:+.1f}/{s['kurt_tw']:+.1f} "
              f"KS={s['ks_shape']:.3f} spike {s['spike_hz']:.3f}/{s['spike_tw']:.3f}")
print("=" * 80)

# ================= FIGURE =================
fig, ax = plt.subplots(2, 3, figsize=(18, 10))

# panel 0: decimal place histogram
xidx = np.arange(10); wd = 0.4
ax[0, 0].bar(xidx - wd/2, hz_dec_counts / hz_dec_counts.sum(), wd, label="horizontal", color="steelblue")
ax[0, 0].bar(xidx + wd/2, tw_dec_counts / tw_dec_counts.sum(), wd, label="typewell", color="indianred")
ax[0, 0].set_xticks(xidx); ax[0, 0].set_xticklabels([str(i) for i in range(9)] + ["full"])
ax[0, 0].set_title("(2) GR 量子化: 小数桁数の分布\n型井=2桁固定(0.01格子) / 水平=full-float")
ax[0, 0].set_xlabel("必要小数桁"); ax[0, 0].set_ylabel("点の割合"); ax[0, 0].legend()

# panel 1: per-well dynamic range (max) hz vs tw
ax[0, 1].hist(hz_globalmax, bins=50, alpha=0.6, color="steelblue", label=f"hz max (med {np.median(hz_globalmax):.0f})")
ax[0, 1].hist(tw_globalmax, bins=50, alpha=0.6, color="indianred", label=f"tw max (med {np.median(tw_globalmax):.0f})")
ax[0, 1].set_title("(3) 井別 GR 最大値 (クリップ天井検出)\n固定天井なし=連続分布")
ax[0, 1].set_xlabel("per-well max GR [API]"); ax[0, 1].legend(fontsize=8)

# panel 2: typewell per-well dominant sampling step (acquisition fingerprint)
twsm = np.array(tw_step_mode)
steps_u = sorted(np.unique(np.round(twsm, 3)))
cnts = [int(np.sum(np.abs(twsm - s) < 1e-3)) for s in steps_u]
ax[0, 2].bar([str(s) for s in steps_u], cnts, color="indianred")
for i, c in enumerate(cnts):
    ax[0, 2].text(i, c + 5, str(c), ha="center", fontsize=8)
ax[0, 2].set_title("(1) 型井 TVT サンプリング間隔 (井別最頻)\n0.5ftが大半だが0.25/0.1/1.0ftの井も=取得campaign差")
ax[0, 2].set_xlabel("dominant tw TVT step [ft]"); ax[0, 2].set_ylabel("#wells")
ax[0, 2].text(0.5, 0.7, f"hz MD step=1.0\n全{len(hz_step_mode)}井 例外0\n負GR: hz0 tw0",
              transform=ax[0, 2].transAxes, fontsize=9,
              bbox=dict(boxstyle="round", fc="lightyellow"))

# panel 3: pooled matched, offset-removed, overlaid normalized hist (shape)
b = np.linspace(-50, 80, 80)
ax[1, 0].hist(ALL_H - np.median(ALL_H), bins=b, density=True, alpha=0.55, color="steelblue", label="hz (demeaned)")
ax[1, 0].hist(ALL_T - np.median(ALL_T), bins=b, density=True, alpha=0.55, color="indianred", label="tw (demeaned)")
ax[1, 0].set_title(f"(4) 整合地質・offset除去後の形\nKS={pooled['ks_shape']:.3f} MADr={pooled['mad_ratio']:.2f} "
                   f"kurt {pooled['kurt_hz']:.1f}/{pooled['kurt_tw']:.1f}")
ax[1, 0].set_xlabel("GR - median [API]"); ax[1, 0].legend()

# panel 4: Q-Q pooled (offset+scale free shape comparison)
qs = np.linspace(0.01, 0.99, 99)
qh = np.quantile(ALL_H, qs); qt = np.quantile(ALL_T, qs)
ax[1, 1].plot(qt - np.median(ALL_T), qh - np.median(ALL_H), ".-", ms=3, color="purple")
lim = [-40, 80]
ax[1, 1].plot(lim, lim, "k:", label="y=x (同形)")
ax[1, 1].set_xlim(lim); ax[1, 1].set_ylim(lim)
ax[1, 1].set_title("(4) Q-Q (整合, demeaned)\n直線=同分布形; 傾き>1=hz裾広")
ax[1, 1].set_xlabel("tw quantile"); ax[1, 1].set_ylabel("hz quantile"); ax[1, 1].legend(fontsize=8)

# panel 5: per-geology MAD ratio + KS bar
gg = [g for g in geo_order if g in geo_stats][:10]
madr = [geo_stats[g]["mad_ratio"] for g in gg]
kss = [geo_stats[g]["ks_shape"] for g in gg]
xg = np.arange(len(gg))
ax[1, 2].bar(xg - 0.2, madr, 0.4, color="seagreen", label="MAD ratio hz/tw")
ax2 = ax[1, 2].twinx()
ax2.bar(xg + 0.2, kss, 0.4, color="orange", label="KS shape")
ax[1, 2].axhline(1.0, c="k", ls=":")
ax[1, 2].set_xticks(xg); ax[1, 2].set_xticklabels(gg, rotation=45, fontsize=8)
ax[1, 2].set_title("(4/5) 地質別: MAD比(<1=hz平滑) と KS形状差")
ax[1, 2].set_ylabel("MAD ratio"); ax2.set_ylabel("KS")
ax[1, 2].legend(loc="upper left", fontsize=7); ax2.legend(loc="upper right", fontsize=7)

plt.tight_layout()
out = os.path.join(HERE, "a3_fingerprints.png")
plt.savefig(out, dpi=120)
log(f"saved {out}")
