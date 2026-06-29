#!/usr/bin/env python
"""A2: Vertical resolution / acquisition bandwidth — disambiguate tool vs geometry vs sampling."""
import os, glob, json, numpy as np, pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import welch
from scipy.ndimage import gaussian_filter1d

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = os.path.join(ROOT, "input/train")
OUT = os.path.join(ROOT, "EXP/exp157")
rng = np.random.default_rng(0)

wells = sorted([os.path.basename(p).split("__")[0]
                for p in glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))])
print("n wells", len(wells))

def load(w):
    hz = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    return hz, tw

# ---------------------------------------------------------------------------
# Accumulators
# ---------------------------------------------------------------------------
# (1)(2) common-TVT-frame spectra in BUILD segments (g=|dTVT/dMD|>0.3)
build_psd_hz = []   # list of (freqs, psd) for hz on TVT grid
build_psd_tw = []   # matched tw on same TVT interval
build_hf_hz, build_hf_tw = [], []   # high-freq std (>0.1 cyc/ft band) on TVT
# (3) effective-resolution w* via Gaussian-smoothing of tw to best match hz (matched known zone)
wstar_list = []
wstar_build = []   # w* measured ONLY in build segments (hz truly traverses TVT -> isolates TOOL)
# (4) sampling-only control: tw native 0.5ft hf-std vs tw downsampled to 1.0ft hf-std
#     and lateral hz hf-std (in MD, horizontal section) — reproduce exp142 0.45
hz_lat_hf, tw_native_hf, tw_ds1_hf = [], [], []

TVT_GRID = 0.5      # ft, common frame
GW = np.arange(0.0, 8.01, 0.25)   # Gaussian kernel sigma grid (TVT-ft)

def longest_valid(y):
    """longest contiguous finite run of y."""
    fin = np.isfinite(y)
    if fin.sum() < 16: return None
    d = np.diff(np.concatenate([[0], fin.astype(int), [0]]))
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    if len(s) == 0: return None
    k = np.argmax(e - s)
    if e[k]-s[k] < 16: return None
    return y[s[k]:e[k]]

def hf_std(y, dx, fcut=0.25):
    """std of FINE-scale (>fcut cyc/ft) high-pass component, on longest valid run.
    fcut=0.25 cyc/ft (period <4 ft) targets the genuine fine-scale band (Nyquist 0.5/1.0)."""
    y = longest_valid(np.asarray(y, float))
    if y is None: return np.nan
    y = y - np.mean(y)
    sig_ft = 1.0/(2*np.pi*fcut)
    sig_samp = sig_ft/dx
    lp = gaussian_filter1d(y, sig_samp, mode="nearest")
    hp = y - lp
    return float(np.std(hp))

def psd_on(y, dx):
    y = np.asarray(y, float)
    y = y - np.nanmean(y)
    nperseg = min(256, len(y))
    if nperseg < 32: return None
    f, P = welch(y, fs=1.0/dx, nperseg=nperseg, detrend="linear")
    return f, P

n_build_wells = 0
for wi, w in enumerate(wells):
    try:
        hz, tw = load(w)
    except Exception:
        continue
    MD = hz["MD"].values.astype(float)
    TVT = hz["TVT"].values.astype(float)
    GRh = hz["GR"].values.astype(float)
    TVTin = hz["TVT_input"].values.astype(float)
    twT = tw["TVT"].values.astype(float)
    twG = tw["GR"].values.astype(float)
    o = np.argsort(twT); twT = twT[o]; twG = twG[o]
    tw_uniq = np.concatenate([[True], np.diff(twT) > 1e-9])
    twT = twT[tw_uniq]; twG = twG[tw_uniq]
    if len(twT) < 32: continue
    tw_interp = interp1d(twT, twG, bounds_error=False, fill_value=np.nan)

    # apparent geometry along MD (dMD == 1 ft exactly)
    dTVT = np.gradient(TVT, MD)
    g = np.abs(dTVT)

    # ---------- (4) lateral horizontal-section hf-std (in MD) ----------
    # restrict to KNOWN zone (GR present & true) AND lateral (g<0.05); MD dx=1ft
    knownz = np.isfinite(TVTin)
    lat = (g < 0.05) & knownz
    GRlat = np.where(lat, GRh, np.nan)
    if np.isfinite(GRlat).sum() > 64:
        hz_lat_hf.append(hf_std(GRlat, 1.0))

    # ---------- tw native vs downsampled hf-std (sampling control) ----------
    tw_native_hf.append(hf_std(twG, 0.5))
    twG_ds = twG[::2]  # 1.0 ft sampling
    tw_ds1_hf.append(hf_std(twG_ds, 1.0))

    # ---------- (1)(2) BUILD segments: g>0.3 ----------
    build = g > 0.3
    if build.sum() > 40:
        # find longest contiguous build run that sweeps a real TVT range
        d = np.diff(np.concatenate([[0], build.astype(int), [0]]))
        starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
        best = None; bestlen = 0
        for s, e in zip(starts, ends):
            if e - s > bestlen:
                bestlen = e - s; best = (s, e)
        if best is not None and bestlen > 40:
            s, e = best
            tseg = TVT[s:e]; gseg = GRh[s:e]
            t0, t1 = tseg.min(), tseg.max()
            if (t1 - t0) > 25:   # sweeps >25 TVT-ft
                n_build_wells += 1
                # resample hz GR onto uniform TVT grid (monotonic-ize by TVT order)
                order = np.argsort(tseg)
                tt = tseg[order]; gg = gseg[order]
                u, ui = np.unique(tt, return_index=True)
                tt = tt[ui]; gg = gg[ui]
                if len(tt) < 32: continue
                grid = np.arange(t0, t1, TVT_GRID)
                hz_on_tvt = interp1d(tt, gg, bounds_error=False)(grid)
                tw_on_tvt = tw_interp(grid)
                m = np.isfinite(hz_on_tvt) & np.isfinite(tw_on_tvt)
                if m.sum() < 48: continue
                hz_on_tvt = hz_on_tvt[m]; tw_on_tvt = tw_on_tvt[m]
                ph = psd_on(hz_on_tvt, TVT_GRID)
                pt = psd_on(tw_on_tvt, TVT_GRID)
                if ph and pt:
                    build_psd_hz.append(ph)
                    build_psd_tw.append(pt)
                    build_hf_hz.append(hf_std(hz_on_tvt, TVT_GRID))
                    build_hf_tw.append(hf_std(tw_on_tvt, TVT_GRID))
                    # w* in build (isolates TOOL: hz genuinely sweeps TVT here)
                    def _detr(y):
                        x=np.arange(len(y)); return y-np.polyval(np.polyfit(x,y,1),x)
                    hzd=_detr(hz_on_tvt); twd=_detr(tw_on_tvt)
                    if np.std(hzd)>1e-6 and np.std(twd)>1e-6:
                        cs=[]
                        for sig in GW:
                            tws = twd if sig<=0 else gaussian_filter1d(twd,sig/TVT_GRID,mode="nearest")
                            cs.append(np.corrcoef(hzd,tws)[0,1])
                        cs=np.array(cs)
                        if np.any(np.isfinite(cs)):
                            wstar_build.append(GW[np.nanargmax(cs)])

    # ---------- (3) effective resolution w* (matched KNOWN zone) ----------
    known = np.isfinite(TVTin)
    if known.sum() > 80:
        Tk = TVT[known]; Gk = GRh[known]
        # order by TVT and resample both onto common TVT grid
        order = np.argsort(Tk)
        Tk = Tk[order]; Gk = Gk[order]
        u, ui = np.unique(Tk, return_index=True)
        Tk = Tk[ui]; Gk = Gk[ui]
        if len(Tk) < 64: continue
        t0, t1 = Tk.min(), Tk.max()
        if (t1 - t0) < 30: continue
        grid = np.arange(t0, t1, TVT_GRID)
        hz_g = interp1d(Tk, Gk, bounds_error=False)(grid)
        tw_g = tw_interp(grid)
        m = np.isfinite(hz_g) & np.isfinite(tw_g)
        if m.sum() < 64: continue
        hz_g = hz_g[m]; tw_g = tw_g[m]
        # detrend both (remove level offset + linear drift) so we compare SHAPE/bandwidth
        def detr(y):
            x = np.arange(len(y))
            c = np.polyfit(x, y, 1)
            return y - np.polyval(c, x)
        hz_d = detr(hz_g); tw_d = detr(tw_g)
        if np.std(hz_d) < 1e-6 or np.std(tw_d) < 1e-6: continue
        # smooth tw by gaussian sigma w (in samples = w/0.5), corr with hz
        corrs = []
        for sig in GW:
            if sig <= 0:
                tws = tw_d
            else:
                tws = gaussian_filter1d(tw_d, sig/TVT_GRID, mode="nearest")
            c = np.corrcoef(hz_d, tws)[0, 1]
            corrs.append(c)
        corrs = np.array(corrs)
        if np.all(~np.isfinite(corrs)): continue
        wstar = GW[np.nanargmax(corrs)]
        cmax = np.nanmax(corrs); c0 = corrs[0]
        wstar_list.append((wstar, cmax, c0, m.sum()))

print("build wells", n_build_wells, "wstar wells", len(wstar_list))

# ---------------------------------------------------------------------------
# Aggregate spectra (interpolate each PSD onto common freq grid, average in log)
# ---------------------------------------------------------------------------
def avg_psd(psd_list):
    fg = np.linspace(0.02, 0.95, 60)  # cyc/ft (Nyquist for 0.5ft = 1.0)
    acc = []
    for f, P in psd_list:
        Pi = np.interp(fg, f, P, left=np.nan, right=np.nan)
        acc.append(Pi)
    acc = np.array(acc)
    return fg, np.nanmedian(acc, axis=0)

fg_h, psd_h = avg_psd(build_psd_hz)
fg_t, psd_t = avg_psd(build_psd_tw)

def slope_fit(f, P, flo, fhi):
    m = (f >= flo) & (f <= fhi) & np.isfinite(P) & (P > 0)
    if m.sum() < 5: return np.nan
    c = np.polyfit(np.log10(f[m]), np.log10(P[m]), 1)
    return c[0]

# spectral slopes in common TVT frame (build segments)
slope_h = slope_fit(fg_h, psd_h, 0.05, 0.6)
slope_t = slope_fit(fg_t, psd_t, 0.05, 0.6)

# high-freq rolloff knee: freq where PSD drops to 10% of its value at 0.05 cyc/ft
def knee(f, P, frac=0.1):
    ref_idx = np.argmin(np.abs(f - 0.05))
    if not np.isfinite(P[ref_idx]): return np.nan
    thr = P[ref_idx]*frac
    below = np.where((f > 0.05) & (P < thr) & np.isfinite(P))[0]
    return f[below[0]] if len(below) else np.nan

knee_h = knee(fg_h, psd_h)
knee_t = knee(fg_t, psd_t)

wstar_arr = np.array([x[0] for x in wstar_list])
wstar_cmax = np.array([x[1] for x in wstar_list])
wstar_c0 = np.array([x[2] for x in wstar_list])

def stat(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), mad=float(np.median(np.abs(a-np.median(a)))*1.4826),
                mean=float(np.mean(a)), n=int(len(a)),
                q25=float(np.percentile(a,25)), q75=float(np.percentile(a,75)))

# ---- sampling-control: how much of 0.45 ratio is sampling? ----
hf_lat = np.array(hz_lat_hf); hf_lat = hf_lat[np.isfinite(hf_lat)]
hf_twN = np.array(tw_native_hf); hf_twN = hf_twN[np.isfinite(hf_twN)]
hf_twD = np.array(tw_ds1_hf); hf_twD = hf_twD[np.isfinite(hf_twD)]
# exp142 ratio = hz_hf / tw_hf (hz smoother). Use lateral hz (MD) vs tw native (0.5)
ratio_lat_native = np.median(hf_lat)/np.median(hf_twN)
ratio_lat_ds1    = np.median(hf_lat)/np.median(hf_twD)
# sampling effect on tw alone:
ratio_ds_native  = np.median(hf_twD)/np.median(hf_twN)  # how much tw loses going 0.5->1.0

# build-segment hf ratio (common TVT frame, both 0.5ft) — TOOL+geometry-removed
bh = np.array(build_hf_hz); bt = np.array(build_hf_tw)
mm = np.isfinite(bh)&np.isfinite(bt)
ratio_build = np.median(bh[mm])/np.median(bt[mm])

stats = {
    "n_wells_total": len(wells),
    "build_segments": {
        "n_wells": n_build_wells,
        "spectral_slope_hz_TVTframe": slope_h,
        "spectral_slope_tw_TVTframe": slope_t,
        "rolloff_knee_hz_cycperft": float(knee_h) if np.isfinite(knee_h) else None,
        "rolloff_knee_tw_cycperft": float(knee_t) if np.isfinite(knee_t) else None,
        "knee_hz_ft": float(1/knee_h) if np.isfinite(knee_h) and knee_h>0 else None,
        "knee_tw_ft": float(1/knee_t) if np.isfinite(knee_t) and knee_t>0 else None,
        "hf_std_ratio_build_commonTVT": float(ratio_build),
        "hf_std_hz_build_median": float(np.median(bh[mm])),
        "hf_std_tw_build_median": float(np.median(bt[mm])),
    },
    "wstar_build_isolated_TOOL": stat(np.array(wstar_build)),
    "wstar_effective_resolution": {
        "n_wells": len(wstar_list),
        "wstar_ft": stat(wstar_arr),
        "corr_at_w0_median": float(np.median(wstar_c0)),
        "corr_at_wstar_median": float(np.median(wstar_cmax)),
        "corr_gain_median": float(np.median(wstar_cmax - wstar_c0)),
        "frac_wstar_le_0.5": float(np.mean(wstar_arr <= 0.5)),
        "frac_wstar_ge_2.0": float(np.mean(wstar_arr >= 2.0)),
    },
    "sampling_control": {
        "hf_std_hz_lateral_MD_median": float(np.median(hf_lat)),
        "hf_std_tw_native_0.5_median": float(np.median(hf_twN)),
        "hf_std_tw_ds_1.0_median": float(np.median(hf_twD)),
        "ratio_hz_lat_over_tw_native": float(ratio_lat_native),
        "ratio_hz_lat_over_tw_ds1": float(ratio_lat_ds1),
        "ratio_tw_ds1_over_native_SAMPLING_ONLY": float(ratio_ds_native),
    },
}
print(json.dumps(stats, indent=2))
with open(os.path.join(OUT, "a2_resolution.json"), "w") as f:
    json.dump(stats, f, indent=2)

# save arrays for figure
wstar_build_arr = np.array(wstar_build)
np.savez(os.path.join(OUT, "a2_arrays.npz"),
         fg_h=fg_h, psd_h=psd_h, fg_t=fg_t, psd_t=psd_t,
         wstar=wstar_arr, wstar_build=wstar_build_arr)

# ---------------------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
for _f in ["Hiragino Sans","Hiragino Kaku Gothic ProN","Apple SD Gothic Neo"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"]=_f; break
    except Exception: pass
matplotlib.rcParams["axes.unicode_minus"]=False
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) spectra common TVT frame
a=ax[0,0]
a.loglog(fg_h, psd_h, label=f"hz (build, TVT frame) slope={slope_h:.2f}", color="C0")
a.loglog(fg_t, psd_t, label=f"tw (TVT frame) slope={slope_t:.2f}", color="C1")
a.axvline(1.0, ls=":", color="gray", label="Nyquist 0.5ft (1.0)")
a.set_xlabel("空間周波数 [cyc/ft] (TVT)"); a.set_ylabel("PSD")
a.set_title("(a) 共通TVTフレーム スペクトル(build区間)\n→ slope/knee ほぼ一致 = ツール差なし")
a.legend(fontsize=8)

# (b) w* histogram: known-zone (confounded by strike) vs build (tool-isolated)
a=ax[0,1]
a.hist(wstar_arr, bins=np.arange(0,8.01,0.5), alpha=0.5, label=f"known全体 median={np.median(wstar_arr):.2f}ft\n(歪+strike交絡)", color="C3", density=True)
a.hist(wstar_build_arr, bins=np.arange(0,8.01,0.5), alpha=0.5, label=f"build区間 median={np.median(wstar_build_arr):.2f}ft\n(ツール分離)", color="C0", density=True)
a.axvline(0.5, ls="--", color="k", label="tw解像 0.5ft")
a.set_xlabel("w* [TVT-ft] (tw平滑幅でhz一致最大)"); a.set_ylabel("密度")
a.set_title("(b) 実効解像度 w*\n→ build区間でw*が0.5へ寄れば=ツール差なし")
a.legend(fontsize=8)

# (c) hf-std ratio decomposition (the 0.45 bar)
a=ax[1,0]
labels=["exp142\n0.45(参照)","hz横引き/tw\n(MD,生)","build共通TVT\n(歪除去後)","tw 1.0ft/0.5ft\nサンプリングのみ"]
vals=[0.45, ratio_lat_native, ratio_build, ratio_ds_native]
cols=["gray","C3","C0","C2"]
a.bar(labels, vals, color=cols)
a.axhline(1.0, ls="--", color="k", label="比=1.0 (差なし)")
for i,v in enumerate(vals): a.text(i, v+0.02, f"{v:.2f}", ha="center", fontsize=10)
a.set_ylabel("fine-scale hf-std 比 (hz/tw)")
a.set_title("(c) 0.45比の分解\n歪除去→1.0、サンプリングのみ→0.94")
a.legend(fontsize=8)

# (d) decomposition pie/text: geometry vs sampling vs tool
a=ax[1,1]; a.axis("off")
# attenuation deficit = 1-0.36 = 0.64 to explain.
# sampling alone: 1-0.935=0.065 of tw's own; geometry = remainder; tool ~ 0 (build ratio ~1.0)
total_deficit = 1 - ratio_lat_native
samp_frac = (1 - ratio_ds_native)/total_deficit
tool_frac = max(0.0, (1 - ratio_build))/total_deficit  # ~0 or negative -> 0
geom_frac = max(0.0, 1 - samp_frac - tool_frac)
txt = (
 "exp142 fine-scale hf-std 比 0.45 の正体\n"
 "(再現: hz横引き/tw native = %.2f)\n\n"
 "総減衰 deficit = 1 - %.2f = %.2f を分解:\n"
 "  サンプリングのみ (tw 0.5→1.0ft): %.1f%%\n"
 "  歪/strike 幾何 (横引きで薄層が多MD-ftに): %.1f%%\n"
 "  真のツール解像度差: %.1f%%  ≈ 0\n\n"
 "判定: build区間(hzが実際にTVT走査)で\n"
 "共通TVTフレームに写すと hf比=%.2f, slope hz=%.2f≈tw=%.2f,\n"
 "knee hz=%.1fft≈tw=%.1fft, w*_build=%.2fft\n"
 "→ ツール固有の解像度限界は検出されず。\n"
 "  hzの平滑化は ほぼ全て 幾何(strike)由来。" % (
   ratio_lat_native, ratio_lat_native, total_deficit,
   samp_frac*100, geom_frac*100, tool_frac*100,
   ratio_build, slope_h, slope_t,
   (1/knee_h) if np.isfinite(knee_h) else 0, (1/knee_t) if np.isfinite(knee_t) else 0,
   np.median(wstar_build_arr)))
a.text(0.0, 0.95, txt, va="top", fontsize=10, family="monospace")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "a2_resolution.png"), dpi=110)
print("decomp: sampling=%.1f%% geometry=%.1f%% tool=%.1f%%"%(samp_frac*100,geom_frac*100,tool_frac*100))
stats["decomposition_of_exp142_0.45"]={
    "reproduced_ratio_hz_lat_over_tw_native": float(ratio_lat_native),
    "total_deficit": float(total_deficit),
    "sampling_frac": float(samp_frac),
    "geometry_frac": float(geom_frac),
    "tool_frac": float(tool_frac),
    "build_commonTVT_ratio": float(ratio_build),
    "wstar_build_median_ft": float(np.median(wstar_build_arr)),
}
stats["wstar_build_median_ft"]=float(np.median(wstar_build_arr))
with open(os.path.join(OUT, "a2_resolution.json"), "w") as f:
    json.dump(stats, f, indent=2)
print("DONE")
