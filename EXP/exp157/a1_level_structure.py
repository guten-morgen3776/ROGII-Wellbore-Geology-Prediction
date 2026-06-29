"""
A1 — ABSOLUTE LEVEL / CALIBRATION STRUCTURE
Is the per-well hz-vs-tw GR LEVEL OFFSET structured by acquisition-campaign /
borehole-environment proxies, or random per well?

Method (exp142): known zone, interp typewell GR onto hz TVT, r = GR_hz - GR_tw,
L_w = median(r). Then decompose var(L_w) by spatial cluster / shared-typewell
groups / depth / inclination / dogleg, and check geology-label dependence.
"""
import glob, os, time, json, hashlib, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
for _f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Apple SD Gothic Neo"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = _f; break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def robust_std(x):
    x = np.asarray(x); return 1.4826 * np.median(np.abs(x - np.median(x)))


def eta2_between(values, labels):
    """ANOVA eta^2 = between-group SS / total SS."""
    values = np.asarray(values, float); labels = np.asarray(labels)
    gm = values.mean(); sst = ((values - gm) ** 2).sum()
    if sst <= 0: return np.nan
    ssb = 0.0
    for g in np.unique(labels):
        v = values[labels == g]
        ssb += len(v) * (v.mean() - gm) ** 2
    return float(ssb / sst)


def eta2_permutation(values, labels, n=2000, seed=0):
    """Null distribution of eta^2 under random label permutation -> p and chance level."""
    rng = np.random.default_rng(seed)
    obs = eta2_between(values, labels)
    null = np.empty(n)
    lab = np.array(labels)
    for i in range(n):
        null[i] = eta2_between(values, rng.permutation(lab))
    p = float((np.sum(null >= obs) + 1) / (n + 1))
    return obs, float(np.mean(null)), float(np.percentile(null, 95)), p


hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
wells = [os.path.basename(f).split("__")[0] for f in hz_files]
log(f"wells = {len(wells)}")

GEO_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

rows = []
geo_resid = {}   # geology label -> list of (GR_hz - GR_tw) pooled
geo_pair = {}    # geology label -> list of (GR_hz, GR_tw)
tw_md5 = {}      # well -> md5 of typewell content (shared-group detection)

t0 = time.time()
for wi, w in enumerate(wells):
    hz = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    twpath = os.path.join(TRAIN, f"{w}__typewell.csv")
    with open(twpath, "rb") as fh:
        tw_md5[w] = hashlib.md5(fh.read()).hexdigest()
    tw = pd.read_csv(twpath)

    grh = hz["GR"].to_numpy(float); md = hz["MD"].to_numpy(float)
    tvt = hz["TVT"].to_numpy(float); tin = hz["TVT_input"].to_numpy(float)
    X = hz["X"].to_numpy(float); Y = hz["Y"].to_numpy(float); Z = hz["Z"].to_numpy(float)
    tt = tw["TVT"].to_numpy(float); tg = tw["GR"].to_numpy(float)
    tgeo = tw["Geology"].astype("object").to_numpy()

    rec = dict(well=w)
    rec["meanX"] = float(np.nanmean(X)); rec["meanY"] = float(np.nanmean(Y))
    rec["meanZ"] = float(np.nanmean(Z)); rec["meanTVT"] = float(np.nanmean(tvt))

    # --- borehole-environment proxies (full trajectory, 1ft MD) ---
    dmd = np.diff(md)
    dZ = np.diff(Z)
    good = np.isfinite(dmd) & (dmd > 0)
    incl = np.abs(dZ[good] / dmd[good])            # |dZ/dMD| ~ vertical rate (1=vertical,0=horiz)
    rec["incl_med"] = float(np.median(incl)) if incl.size else np.nan
    # dogleg: angle change of unit displacement vector per ft
    dX = np.diff(X); dY = np.diff(Y)
    seg = np.vstack([dX, dY, dZ]).T
    nrm = np.linalg.norm(seg, axis=1)
    okv = nrm > 1e-6
    u = seg[okv] / nrm[okv, None]
    if len(u) > 2:
        dots = np.clip(np.sum(u[:-1] * u[1:], axis=1), -1, 1)
        dog = np.degrees(np.arccos(dots))           # deg per ~1ft step
        rec["dogleg_med"] = float(np.median(dog))
    else:
        rec["dogleg_med"] = np.nan

    # --- matched comparison in known zone (exp142) ---
    known = ~np.isnan(tin)
    tvt_h = tvt[known]; gr_h = grh[known]
    ok = np.isfinite(gr_h) & np.isfinite(tvt_h)
    tvt_h, gr_h = tvt_h[ok], gr_h[ok]
    m = np.isfinite(tt) & np.isfinite(tg)
    tt2, tg2 = tt[m], tg[m]
    geo2 = tgeo[m]
    if len(tvt_h) >= 100 and len(tt2) >= 50:
        order = np.argsort(tt2); tt2, tg2, geo2 = tt2[order], tg2[order], geo2[order]
        inb = (tvt_h >= tt2.min()) & (tvt_h <= tt2.max())
        if inb.sum() >= 100:
            tvt_i, gr_i = tvt_h[inb], gr_h[inb]
            gtw = np.interp(tvt_i, tt2, tg2)
            r = gr_i - gtw
            L = float(np.median(r))
            rec["offset"] = L
            rec["resid_std"] = float(robust_std(r - L))
            rec["resid_std_plain"] = float(np.std(r - L))
            rec["n_match"] = int(inb.sum())
            rec["corr"] = float(np.corrcoef(gr_i, gtw)[0, 1])
            rec["std_hz"] = float(np.std(gr_i)); rec["std_tw"] = float(np.std(gtw))
            # geology label at each matched TVT: nearest typewell sample's label
            idxn = np.searchsorted(tt2, tvt_i)
            idxn = np.clip(idxn, 0, len(tt2) - 1)
            labs = geo2[idxn]
            for lab, rr, gh, gw in zip(labs, r, gr_i, gtw):
                if isinstance(lab, str) and lab.strip():
                    geo_resid.setdefault(lab, []).append(rr)
                    geo_pair.setdefault(lab, []).append((gh, gw))
    rows.append(rec)
    if (wi + 1) % 150 == 0:
        log(f"{wi+1}/{len(wells)}  {time.time()-t0:.0f}s")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "a1_per_well.csv"), index=False)
have = df.dropna(subset=["offset"]).copy()
log(f"wells with valid offset = {len(have)} / {len(df)}")

L = have["offset"].to_numpy()
out = {}
out["n_wells_total"] = int(len(df))
out["n_wells_valid"] = int(len(have))

# ---------------- 1. distribution of L_w ----------------
out["L_global_mean"] = float(np.mean(L))
out["L_global_median"] = float(np.median(L))
out["L_MAD"] = float(np.median(np.abs(L - np.median(L))))
out["L_robust_std"] = float(robust_std(L))
out["L_plain_std"] = float(np.std(L))
out["L_p05"] = float(np.percentile(L, 5)); out["L_p95"] = float(np.percentile(L, 95))
out["resid_std_median"] = float(np.median(have["resid_std"]))   # lateral-geology floor
log(f"L: mean={out['L_global_mean']:.3f} median={out['L_global_median']:.3f} "
    f"robust_std={out['L_robust_std']:.3f} (vs exp142 per-well std 3.02)")
log(f"resid_std median (geology floor) = {out['resid_std_median']:.2f} API")

# ---------------- 2a. spatial cluster KMeans (numpy Lloyd, k-means++ init) ----------------
def kmeans_np(Xz, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    n = len(Xz)
    # k-means++ init
    cidx = [int(rng.integers(n))]
    d2 = np.sum((Xz - Xz[cidx[0]]) ** 2, axis=1)
    for _ in range(1, k):
        pr = d2 / (d2.sum() + 1e-12)
        j = int(rng.choice(n, p=pr))
        cidx.append(j)
        d2 = np.minimum(d2, np.sum((Xz - Xz[j]) ** 2, axis=1))
    C = Xz[cidx].copy()
    lab = np.zeros(n, int)
    for _ in range(iters):
        D = ((Xz[:, None, :] - C[None, :, :]) ** 2).sum(2)
        newlab = D.argmin(1)
        if np.array_equal(newlab, lab) and _ > 0:
            lab = newlab; break
        lab = newlab
        for c in range(k):
            msk = lab == c
            if msk.any():
                C[c] = Xz[msk].mean(0)
    return lab

XY = have[["meanX", "meanY"]].to_numpy()
XYz = (XY - XY.mean(0)) / (XY.std(0) + 1e-9)
spatial = {}
for k in [8, 12, 15]:
    lab = kmeans_np(XYz, k, seed=k)
    obs, nullmean, null95, p = eta2_permutation(L, lab, n=1000, seed=k)
    spatial[f"k{k}"] = dict(eta2=obs, null_mean=nullmean, null_p95=null95, p=p)
    log(f"spatial k={k}: eta2={obs:.3f} null_mean={nullmean:.3f} p95={null95:.3f} p={p:.4f}")
out["spatial_cluster"] = spatial
have["spcl"] = kmeans_np(XYz, 12, seed=12)

# ---------------- 2b. shared-typewell groups (md5) ----------------
have["twmd5"] = have["well"].map(tw_md5)
grp_sizes = have["twmd5"].value_counts()
shared = grp_sizes[grp_sizes >= 2]
out["n_shared_tw_groups"] = int(len(shared))
out["n_wells_in_shared_groups"] = int(shared.sum())
# eta^2 of L_w across ALL distinct typewell-content groups
obs_g, nm_g, n95_g, p_g = eta2_permutation(L, have["twmd5"].to_numpy(), n=1000, seed=99)
out["shared_tw_eta2_allgroups"] = dict(eta2=obs_g, null_mean=nm_g, null_p95=n95_g, p=p_g)
# within-shared-group spread vs global
within_spreads = []
for h, sub in have.groupby("twmd5"):
    if len(sub) >= 2:
        within_spreads.append(np.std(sub["offset"].to_numpy()))
if within_spreads:
    out["shared_tw_within_group_std_median"] = float(np.median(within_spreads))
    out["shared_tw_within_group_std_mean"] = float(np.mean(within_spreads))
out["shared_tw_global_std"] = float(np.std(L))
log(f"shared tw groups: {len(shared)} groups, {int(shared.sum())} wells; "
    f"eta2(all groups)={obs_g:.3f} p={p_g:.4f}; "
    f"within-group std median={out.get('shared_tw_within_group_std_median', np.nan):.2f} "
    f"vs global {out['shared_tw_global_std']:.2f}")

# ---------------- 2c. depth correlations ----------------
def corr_report(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10: return dict(pearson=np.nan, spearman=np.nan, p=np.nan, n=int(ok.sum()))
    pr, pp = stats.pearsonr(a[ok], b[ok]); sr, sp = stats.spearmanr(a[ok], b[ok])
    return dict(pearson=float(pr), spearman=float(sr), p=float(pp), n=int(ok.sum()))

out["corr_L_meanZ"] = corr_report(L, have["meanZ"])
out["corr_L_meanTVT"] = corr_report(L, have["meanTVT"])
out["corr_L_incl"] = corr_report(L, have["incl_med"])
out["corr_L_dogleg"] = corr_report(L, have["dogleg_med"])
# environment vs match NOISE (resid_std) — does rougher hole = noisier match?
out["corr_residstd_incl"] = corr_report(have["resid_std"], have["incl_med"])
out["corr_residstd_dogleg"] = corr_report(have["resid_std"], have["dogleg_med"])
out["corr_residstd_meanZ"] = corr_report(have["resid_std"], have["meanZ"])
for k in ["corr_L_meanZ", "corr_L_meanTVT", "corr_L_incl", "corr_L_dogleg",
          "corr_residstd_incl", "corr_residstd_dogleg"]:
    log(f"{k}: pearson={out[k]['pearson']:.3f} spearman={out[k]['spearman']:.3f} p={out[k]['p']:.3g}")

# total variance explained by spatial+depth via OLS multiple regression (R^2)
Xdes = have[["meanX", "meanY", "meanZ", "incl_med", "dogleg_med"]].copy()
Xdes = (Xdes - Xdes.mean()) / (Xdes.std() + 1e-9)
Xdes = Xdes.fillna(0.0)
A = np.column_stack([np.ones(len(Xdes)), Xdes.to_numpy()])
coef, *_ = np.linalg.lstsq(A, L, rcond=None)
pred = A @ coef
r2 = 1 - np.sum((L - pred) ** 2) / np.sum((L - L.mean()) ** 2)
out["L_R2_env_regression"] = float(r2)
log(f"L_w R^2 from (X,Y,Z,incl,dogleg) regression = {r2:.3f}")

# ---------------- 3. geology-label offset ----------------
geo_stats = {}
for lab, vals in geo_resid.items():
    v = np.asarray(vals, float)
    if len(v) >= 200:
        geo_stats[lab] = dict(n=int(len(v)), median=float(np.median(v)),
                              mean=float(np.mean(v)), robust_std=float(robust_std(v)))
out["geology_offset"] = dict(sorted(geo_stats.items(), key=lambda kv: -kv[1]["n"]))
log("geology offsets (median GR_hz - GR_tw):")
for lab, s in out["geology_offset"].items():
    log(f"  {lab:6s} n={s['n']:7d} median={s['median']:+.2f} robust_std={s['robust_std']:.2f}")

# ---------------- 4. hz vs tw global within matched geology ----------------
geo_amp = {}
for lab, pairs in geo_pair.items():
    if len(pairs) >= 200:
        arr = np.asarray(pairs, float)
        gh, gw = arr[:, 0], arr[:, 1]
        geo_amp[lab] = dict(n=int(len(gh)),
                            med_hz=float(np.median(gh)), med_tw=float(np.median(gw)),
                            std_hz=float(np.std(gh)), std_tw=float(np.std(gw)),
                            std_ratio=float(np.std(gh) / (np.std(gw) + 1e-9)))
out["geology_amplitude"] = dict(sorted(geo_amp.items(), key=lambda kv: -kv[1]["n"]))

# spread of per-geology offsets (is offset lithology-dependent => not pure additive cal?)
geo_meds = np.array([s["median"] for s in geo_stats.values()])
out["geology_offset_spread_std"] = float(np.std(geo_meds))
out["geology_offset_range"] = float(geo_meds.max() - geo_meds.min())
log(f"geology offset spread across labels: std={out['geology_offset_spread_std']:.2f} "
    f"range={out['geology_offset_range']:.2f} API")

with open(os.path.join(HERE, "a1_level.json"), "w") as fh:
    json.dump(out, fh, indent=2)
log("wrote a1_level.json")

# ================= FIGURE =================
fig = plt.figure(figsize=(18, 11))

ax = fig.add_subplot(2, 3, 1)
ax.hist(L, bins=50, color="#4477aa", edgecolor="white")
ax.axvline(out["L_global_median"], color="r", lw=2,
           label=f"median {out['L_global_median']:.2f}")
ax.set_title(f"1) 井別 level offset L_w 分布\nrobust_std={out['L_robust_std']:.2f} API "
             f"(geology floor resid_std={out['resid_std_median']:.1f})")
ax.set_xlabel("L_w = median(GR_hz - GR_tw)  [API]"); ax.set_ylabel("井数"); ax.legend()

# spatial map colored by L_w
ax = fig.add_subplot(2, 3, 2)
sc = ax.scatter(have["meanX"], have["meanY"], c=np.clip(L, np.percentile(L, 2), np.percentile(L, 98)),
                cmap="RdBu_r", s=18)
plt.colorbar(sc, ax=ax, label="L_w [API]")
e8 = out["spatial_cluster"]["k12"]
ax.set_title(f"2a) 空間配置 × L_w\nKMeans k=12 eta^2={e8['eta2']:.3f} "
             f"(null~{e8['null_mean']:.3f}, p={e8['p']:.3f})")
ax.set_xlabel("mean X"); ax.set_ylabel("mean Y")

# eta^2 bar: spatial vs shared-tw vs null
ax = fig.add_subplot(2, 3, 3)
names, vals, nulls = [], [], []
for k in ["k8", "k12", "k15"]:
    names.append(f"spatial {k}"); vals.append(out["spatial_cluster"][k]["eta2"])
    nulls.append(out["spatial_cluster"][k]["null_p95"])
names.append("shared-tw\n(all groups)"); vals.append(out["shared_tw_eta2_allgroups"]["eta2"])
nulls.append(out["shared_tw_eta2_allgroups"]["null_p95"])
xp = np.arange(len(names))
ax.bar(xp, vals, color="#ee6677", label="observed eta^2")
ax.plot(xp, nulls, "ks--", label="null 95%ile")
ax.set_xticks(xp); ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("eta^2 (var説明率)")
ax.set_title("2) L_w 構造化検定 (between-group)")
ax.legend(fontsize=8)

# depth scatter
ax = fig.add_subplot(2, 3, 4)
ax.scatter(have["meanZ"], L, s=12, alpha=0.5, color="#228833")
cz = out["corr_L_meanZ"]
ax.set_title(f"2c) L_w vs 深度(meanZ)\npearson={cz['pearson']:.3f} p={cz['p']:.2g}")
ax.set_xlabel("mean Z (TVD-like)"); ax.set_ylabel("L_w [API]")

# dogleg / incl vs resid_std
ax = fig.add_subplot(2, 3, 5)
ax.scatter(have["dogleg_med"], have["resid_std"], s=12, alpha=0.5, color="#aa3377")
cd = out["corr_residstd_dogleg"]
ax.set_title(f"2d) hole rugosity(dogleg) vs match noise\n"
             f"corr(resid_std,dogleg)={cd['pearson']:.3f} p={cd['p']:.2g}")
ax.set_xlabel("median dogleg [deg/ft]"); ax.set_ylabel("matched resid_std [API]")

# geology offset bar
ax = fig.add_subplot(2, 3, 6)
labs = list(out["geology_offset"].keys())
meds = [out["geology_offset"][l]["median"] for l in labs]
rstds = [out["geology_offset"][l]["robust_std"] for l in labs]
xp = np.arange(len(labs))
ax.bar(xp, meds, yerr=rstds, color="#ccbb44", capsize=3)
ax.axhline(out["L_global_median"], color="r", ls="--", label=f"global {out['L_global_median']:.2f}")
ax.set_xticks(xp); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("median(GR_hz - GR_tw) [API]")
ax.set_title(f"3) 岩相別 offset (spread std={out['geology_offset_spread_std']:.2f})")
ax.legend(fontsize=8)

fig.suptitle("A1: 絶対レベル/較正構造 — 井別 GR offset L_w は campaign/環境で構造化されるか?",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(HERE, "a1_level_structure.png"), dpi=110)
log("wrote a1_level_structure.png")
print(json.dumps({k: out[k] for k in ["L_global_mean", "L_global_median", "L_robust_std",
      "resid_std_median", "L_R2_env_regression", "geology_offset_spread_std",
      "geology_offset_range", "n_shared_tw_groups"]}, indent=2))
