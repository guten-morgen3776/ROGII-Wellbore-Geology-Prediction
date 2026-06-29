"""
exp157 A4 — IS ANY hz-vs-tw SYSTEMATIC DIFFERENCE A SCORE LEVER?  (honest, leak-free, full 773)

Even if a systematic instrument/resolution difference between horizontal GR and typewell GR
exists (exp142: TLS gain 1.00, std-ratio 0.99, hz fine-scale smoother hf-ratio 0.45), does
CORRECTING it improve GR-based level registration / matching?  That is the only facet that
decides competition relevance.  Two leak-free tests, both using ONLY the KNOWN zone
(TVT_input non-NaN, where TVT_input == true TVT) — never the eval-zone true TVT.

----------------------------------------------------------------------------------------------
TEST 1 — RESOLUTION-MATCHED REGISTRATION
  In the known zone each hz point has (TVT_true, GR_hz).  The typewell gives GR_tw(TVT).
  We *register*: pretend we do not know the level and search a level shift s over a window;
  pick s minimising the matched RMSE between GR_hz(TVT) and GR_tw(TVT + s).  Since TVT_input
  is the TRUE tvt here, the correct answer is s* = 0, so |s_hat| is the honest registration
  error (in ft of TVT).  We also record the matched residual RMSE (API) at the chosen shift.
  Then we SMOOTH the typewell GR with Gaussian widths sigma in {0,0.5,1,2,3,4} ft BEFORE
  matching.  If matching a sharp wireline log to a resolution-limited hz log is hurt by the
  resolution mismatch, smoothing the typewell to the hz resolution should REDUCE |s_hat|
  and/or the matched residual RMSE.

  Honesty guards:
   * registration error is the *positioning* error of GR matching: it is the quantity that
     limits TVT prediction, reported in ft.
   * matched residual RMSE is reported in API and judged vs the ~11-12 API GR-match floor
     (exp073/exp101) and the ~11-13 API lateral-geology mismatch floor (exp142).
   * we ALSO estimate hz effective resolution from the data (hz vs tw fine-scale roll-off) so
     the test is self-contained.

TEST 2 — STRUCTURED-OFFSET REMOVAL
  Per-well level offset L_w = median(GR_hz - GR_tw) in known zone.  exp131 says a raw per-well
  constant offset does not transfer.  Here we test whether a *leak-free PREDICTED* offset helps
  the matched residual std at all.  Predict L_w from leak-free features — depth Z (heel),
  spatial neighbours' offsets via leave-one-WELL-out (kNN on X,Y), inclination (dZ/dMD) — and
  remove the PREDICTED offset before measuring the matched residual std.  Compare resid std
  with (a) no removal, (b) oracle per-well offset removal (upper bound), (c) leak-free predicted
  offset removal.  Report whether the leak-free prediction closes any of the oracle gap, and
  whether the gain is THIN-TAIL (few wells, median ~0) or broad.

All magnitudes judged on full 773.  Robust stats (median/MAD).
"""
import glob, os, time, json, warnings
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
for _f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Apple SD Gothic Neo"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = _f
        break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


SIGMAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]   # ft, gaussian smoothing of typewell GR
SHIFT_MAX = 30.0                          # ft, level-shift search window (+/-)
SHIFT_STEP = 0.25                         # ft
SHIFTS = np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, SHIFT_STEP)


def best_shift(tvt_h, gr_h, tt, tg_smoothed):
    """Search level shift s; for each s interpolate tw GR onto (tvt_h + s); return
    (s_hat, resid_rmse_at_shat, resid_rmse_at_zero)."""
    rms = np.full(len(SHIFTS), np.nan)
    for i, s in enumerate(SHIFTS):
        q = tvt_h + s
        inb = (q >= tt[0]) & (q <= tt[-1])
        if inb.sum() < 80:
            continue
        gtw = np.interp(q[inb], tt, tg_smoothed)
        r = gr_h[inb] - gtw
        r = r - np.median(r)               # level offset is a nuisance for the SHAPE match
        rms[i] = np.sqrt(np.mean(r * r))
    if np.all(np.isnan(rms)):
        return np.nan, np.nan, np.nan
    j = int(np.nanargmin(rms))
    s_hat = SHIFTS[j]
    rms_shat = rms[j]
    j0 = int(np.argmin(np.abs(SHIFTS - 0.0)))
    rms_zero = rms[j0]
    return float(s_hat), float(rms_shat), float(rms_zero)


hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
wells = [os.path.basename(f).split("__")[0] for f in hz_files]
log(f"wells = {len(wells)}")

rows = []
# fine-scale resolution material
hf_ratio_acc = []
t0 = time.time()
for wi, w in enumerate(wells):
    hz = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    md = hz["MD"].to_numpy(); Z = hz["Z"].to_numpy()
    X = hz["X"].to_numpy(); Y = hz["Y"].to_numpy()
    tvt = hz["TVT"].to_numpy(); grh = hz["GR"].to_numpy(); tin = hz["TVT_input"].to_numpy()
    tt = tw["TVT"].to_numpy(); tg = tw["GR"].to_numpy()

    known = ~np.isnan(tin)
    ok = known & ~np.isnan(grh) & ~np.isnan(tvt)
    tvt_h = tvt[ok]; gr_h = grh[ok]
    m = ~np.isnan(tt) & ~np.isnan(tg)
    tt2, tg2 = tt[m], tg[m]
    if tvt_h.size < 150 or tt2.size < 100:
        rows.append(dict(well=w))
        continue
    order = np.argsort(tt2); tt2, tg2 = tt2[order], tg2[order]
    # typewell is on 0.5 ft grid: dt
    dt_tw = np.median(np.diff(tt2))
    if not np.isfinite(dt_tw) or dt_tw <= 0:
        dt_tw = 0.5

    # keep only hz points safely inside tw range for the s=0 residual / offset
    inb0 = (tvt_h >= tt2.min()) & (tvt_h <= tt2.max())
    if inb0.sum() < 120:
        rows.append(dict(well=w))
        continue

    rec = dict(well=w)
    # per-well features (leak-free): heel Z, mean inclination proxy, XY centroid
    rec["Zheel"] = float(Z[known][0]) if known.any() else np.nan
    # inclination proxy: |dZ/dMD| over known zone (small => more horizontal)
    if known.sum() > 5:
        dz = np.diff(Z[known]); dm = np.diff(md[known])
        with np.errstate(invalid="ignore", divide="ignore"):
            inc = np.nanmedian(np.abs(dz / dm))
        rec["incl"] = float(inc)
    rec["X"] = float(np.nanmean(X[known])); rec["Y"] = float(np.nanmean(Y[known]))

    # raw offset (oracle per-well constant)
    gtw0 = np.interp(tvt_h[inb0], tt2, tg2)
    r0 = gr_h[inb0] - gtw0
    rec["offset"] = float(np.median(r0))
    rec["resid_std_raw"] = float(np.std(r0 - np.median(r0)))  # = std after oracle const removal

    # TEST 1: resolution-matched registration over sigmas
    for sig in SIGMAS:
        if sig <= 0:
            tg_s = tg2
        else:
            # gaussian sigma in ft -> in samples
            tg_s = gaussian_filter1d(tg2, sigma=sig / dt_tw, mode="nearest")
        s_hat, rms_shat, rms_zero = best_shift(tvt_h, gr_h, tt2, tg_s)
        tag = f"{sig:g}".replace(".", "p")
        rec[f"shat_{tag}"] = s_hat
        rec[f"rms_shat_{tag}"] = rms_shat
        rec[f"rms_zero_{tag}"] = rms_zero

    # fine-scale resolution self-check: hf std ratio hz vs tw (1ft grid)
    # hz known-zone on TVT grid (resample to 1ft), tw on its grid
    try:
        gh1 = gr_h[inb0]
        smh = np.convolve(gh1, np.ones(11) / 11, mode="same")
        hf_h = np.std(gh1 - smh)
        smt = np.convolve(tg2, np.ones(int(round(11 * (1.0 / dt_tw)))) / int(round(11 * (1.0 / dt_tw))), mode="same")
        hf_t = np.std(tg2 - smt)
        if hf_t > 1e-6:
            hf_ratio_acc.append(hf_h / hf_t)
    except Exception:
        pass

    rows.append(rec)
    if (wi + 1) % 200 == 0:
        log(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "a4_per_well.csv"), index=False)
paired = df.dropna(subset=["offset"]).reset_index(drop=True)
log(f"paired wells = {len(paired)} / {len(df)}")

# ============================ TEST 1 aggregation ============================
def tag(sig):
    return f"{sig:g}".replace(".", "p")

reg_err = {}   # sigma -> array of |s_hat|
match_rms = {} # sigma -> array of rms at s_hat
for sig in SIGMAS:
    t = tag(sig)
    sh = paired[f"shat_{t}"].to_numpy()
    reg_err[sig] = np.abs(sh)
    match_rms[sig] = paired[f"rms_shat_{t}"].to_numpy()

def med(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else np.nan

print("\n" + "=" * 80)
print("TEST 1  RESOLUTION-MATCHED REGISTRATION  (leak-free, known zone, full 773)")
print("=" * 80)
print(f"  hz fine-scale hf-std ratio (hz/tw) median = {med(hf_ratio_acc):.3f}  "
      f"(<1 => hz smoother; exp142 reported 0.45)")
print(f"  {'sigma_ft':>8} {'|reg_err|_med_ft':>16} {'reg_err_mean_ft':>16} "
      f"{'match_rms_med_API':>18} {'frac|err|<2ft':>14}")
base_re = reg_err[0.0]; base_rms = match_rms[0.0]
for sig in SIGMAS:
    re = reg_err[sig]; rm = match_rms[sig]
    rfin = re[np.isfinite(re)]
    print(f"  {sig:>8.1f} {med(re):>16.3f} {np.nanmean(re):>16.3f} "
          f"{med(rm):>18.3f} {np.mean(rfin < 2.0) if rfin.size else np.nan:>14.3f}")

# best sigma by median reg err and by median match rms
best_sig_re = min(SIGMAS, key=lambda s: med(reg_err[s]))
best_sig_rms = min(SIGMAS, key=lambda s: med(match_rms[s]))
# paired deltas vs sigma=0 (leak-free; per well)
def paired_delta(metric_dict, sig):
    a0 = metric_dict[0.0]; a1 = metric_dict[sig]
    m = np.isfinite(a0) & np.isfinite(a1)
    d = a1[m] - a0[m]
    return float(np.median(d)), float(np.mean(d)), m.sum(), d
d_re_med, d_re_mean, n_re, dvec_re = paired_delta(reg_err, best_sig_re if best_sig_re != 0 else 1.0)
sig_for_rms = best_sig_rms if best_sig_rms != 0 else 1.0
d_rms_med, d_rms_mean, n_rms, dvec_rms = paired_delta(match_rms, sig_for_rms)
print(f"\n  best sigma (min median reg err)  = {best_sig_re} ft  "
      f"(delta vs raw: median {d_re_med:+.3f} ft, mean {d_re_mean:+.3f} ft, n={n_re})")
print(f"  best sigma (min median match rms)= {best_sig_rms} ft  "
      f"(delta@{sig_for_rms}ft vs raw: median {d_rms_med:+.3f} API, mean {d_rms_mean:+.3f} API)")
# thin-tail check on the rms delta at best sigma
neg = dvec_rms[dvec_rms < 0]
print(f"  match_rms improvement thin-tail check @sigma={sig_for_rms}: "
      f"wells improved={np.mean(dvec_rms<0):.3f}, "
      f"sum of negative deltas held by worst 5% = "
      f"{(np.sort(neg)[:max(1,int(0.05*len(neg)))].sum()/neg.sum() if neg.size else np.nan):.3f}")

# ============================ TEST 2 aggregation ============================
print("\n" + "=" * 80)
print("TEST 2  STRUCTURED-OFFSET REMOVAL  (leak-free predicted offset, full 773)")
print("=" * 80)
# the matched residual std AFTER removing the per-well median offset is resid_std_raw
# (that is already the oracle-constant-removed std).  The question for TEST 2 is the
# *matched residual std across the POOL* when we remove different offset estimators.
# Pool-level: take per-well residual series? We instead operate on the per-well OFFSET itself,
# because the matched residual std within a well is invariant to a constant offset removal.
# exp131's claim is about the POOLED residual: removing a predicted L_w reduces pooled std iff
# the prediction tracks the true L_w.  So pooled std is the metric.

off = paired["offset"].to_numpy()
Zh = paired["Zheel"].to_numpy(); Xc = paired["X"].to_numpy(); Yc = paired["Y"].to_numpy()
incl = paired["incl"].to_numpy() if "incl" in paired else np.full(len(paired), np.nan)
mfin = np.isfinite(off) & np.isfinite(Zh) & np.isfinite(Xc) & np.isfinite(Yc)
off_f = off[mfin]; Zf = Zh[mfin]; Xf = Xc[mfin]; Yf = Yc[mfin]; incf = incl[mfin]

N = len(off_f)
# pooled std baseline (no removal): variance of offsets contributes to pooled matched residual.
# We model the POOLED matched residual std as sqrt(E[within_well_resid_var] + Var(L_w - Lhat_w)).
# within-well resid var is fixed (geology); the lever can only touch Var(L_w - Lhat_w).
# So we report sqrt(Var(L_w - Lhat)) for: no removal (=std(L)), oracle (=0), leak-free predicted.
std_L = float(np.std(off_f))    # = residual offset std if we predict the GLOBAL mean

# leak-free predictors of L_w (leave-one-well-out)
# (a) spatial kNN of offsets
from numpy.linalg import lstsq
def loo_knn(Xf, Yf, off_f, k=8):
    pred = np.full(N, np.nan)
    for i in range(N):
        d2 = (Xf - Xf[i]) ** 2 + (Yf - Yf[i]) ** 2
        d2[i] = np.inf
        idx = np.argsort(d2)[:k]
        wts = 1.0 / (np.sqrt(d2[idx]) + 1.0)
        pred[i] = np.sum(wts * off_f[idx]) / np.sum(wts)
    return pred

knn_pred = loo_knn(Xf, Yf, off_f, k=8)
# (b) depth/inclination linear (LOO via fitted on all-but-i would be heavy; use ridge OOF kfold)
def loo_linear(feats, y, kfold=10, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, kfold)
    pred = np.full(len(y), np.nan)
    F = np.column_stack([feats, np.ones(len(y))])
    for fk in folds:
        tr = np.setdiff1d(np.arange(len(y)), fk)
        # standardize feats on train
        A = F[tr]
        coef, *_ = lstsq(A, y[tr], rcond=None)
        pred[fk] = F[fk] @ coef
    return pred

featZ = np.column_stack([Zf, incf])
# replace nan incl with median
featZ[~np.isfinite(featZ[:, 1]), 1] = np.nanmedian(featZ[:, 1])
lin_pred = loo_linear(featZ, off_f, kfold=10)
# (c) combined: knn + linear residual
comb_feats = np.column_stack([knn_pred, Zf, incf])
comb_feats[~np.isfinite(comb_feats[:, 2]), 2] = np.nanmedian(comb_feats[:, 2])
comb_pred = loo_linear(comb_feats, off_f, kfold=10)

def resid_std(pred):
    m = np.isfinite(pred)
    return float(np.std(off_f[m] - pred[m]))

print(f"  N wells = {N}")
print(f"  Var-component of POOLED matched resid that the lever can touch = Var(L_w - Lhat):")
print(f"    no removal (predict global mean): offset std = {std_L:.3f} API")
print(f"    leak-free kNN(X,Y) LOO         : resid std = {resid_std(knn_pred):.3f} API  "
      f"(R2={1 - (resid_std(knn_pred)/std_L)**2:.3f})")
print(f"    leak-free linear(Z,incl) OOF   : resid std = {resid_std(lin_pred):.3f} API  "
      f"(R2={1 - (resid_std(lin_pred)/std_L)**2:.3f})")
print(f"    leak-free combined OOF         : resid std = {resid_std(comb_pred):.3f} API  "
      f"(R2={1 - (resid_std(comb_pred)/std_L)**2:.3f})")
print(f"    ORACLE per-well const removal  : resid std = 0.000 API  (upper bound)")
# implied effect on the GR-match floor: within-well geology resid std (median) dominates
within_med = float(np.median(paired["resid_std_raw"].dropna()))
print(f"\n  within-well matched resid std (geology floor, median) = {within_med:.2f} API")
print(f"  => pooled matched resid std (no offset removal)  ~ sqrt({within_med:.2f}^2 + {std_L:.2f}^2) "
      f"= {np.sqrt(within_med**2 + std_L**2):.2f} API")
best_pred = min([("knn", knn_pred), ("lin", lin_pred), ("comb", comb_pred)],
                key=lambda kv: resid_std(kv[1]))
bp_std = resid_std(best_pred[1])
print(f"  => with best leak-free predicted offset removed  ~ sqrt({within_med:.2f}^2 + {bp_std:.2f}^2) "
      f"= {np.sqrt(within_med**2 + bp_std**2):.2f} API  (best={best_pred[0]})")
print(f"  => with ORACLE offset removed                    ~ {within_med:.2f} API")

# ============================ FIGURE ============================
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# panel A: TEST1 reg err vs sigma
re_med = [med(reg_err[s]) for s in SIGMAS]
re_mean = [np.nanmean(reg_err[s]) for s in SIGMAS]
rm_med = [med(match_rms[s]) for s in SIGMAS]
axA = ax[0, 0]
axA.plot(SIGMAS, re_med, "o-", color="navy", label="登録誤差 |s_hat| 中央値 [ft]")
axA.plot(SIGMAS, re_mean, "s--", color="steelblue", alpha=0.7, label="登録誤差 平均 [ft]")
axA.set_xlabel("型井GR ガウス平滑 sigma [ft]")
axA.set_ylabel("登録誤差 [ft]")
axA.set_title("TEST1: 解像度整合は登録誤差を下げるか\n(下がれば worth_testing)")
axA.legend(fontsize=8); axA.grid(alpha=0.3)

axB = ax[0, 1]
axB.plot(SIGMAS, rm_med, "o-", color="darkred", label="マッチ残差RMSE 中央値 [API]")
axB.axhline(11.5, color="gray", ls=":", label="GR-match床 ~11-12 API (exp073/101)")
axB.set_xlabel("型井GR ガウス平滑 sigma [ft]")
axB.set_ylabel("マッチ残差 RMSE [API]")
axB.set_title("TEST1: マッチ残差 vs 平滑\n床は動くか")
axB.legend(fontsize=8); axB.grid(alpha=0.3)

# panel C: per-well delta reg err (best sigma vs raw) histogram — thin tail check
axC = ax[1, 0]
axC.hist(dvec_re, bins=60, color="seagreen", alpha=0.85)
axC.axvline(0, color="k", ls=":")
axC.axvline(np.median(dvec_re), color="r", ls="--",
            label=f"中央値 {np.median(dvec_re):+.2f} ft")
axC.set_xlabel(f"登録誤差Δ (sigma={best_sig_re if best_sig_re!=0 else 1.0}ft - raw) [ft]")
axC.set_title("TEST1: 登録誤差改善の井別分布\n(中央0かつテール=非転移)")
axC.set_xlim(-15, 15); axC.legend(fontsize=8)

# panel D: TEST2 offset prediction
axD = ax[1, 1]
labels = ["大域平均\n(=std L)", "kNN(X,Y)\nLOO", "linear(Z,incl)\nOOF", "combined\nOOF", "ORACLE\nper-well"]
vals = [std_L, resid_std(knn_pred), resid_std(lin_pred), resid_std(comb_pred), 0.0]
colors = ["gray", "steelblue", "orange", "purple", "green"]
axD.bar(range(5), vals, color=colors, alpha=0.85)
axD.set_xticks(range(5)); axD.set_xticklabels(labels, fontsize=8)
axD.set_ylabel("残差 offset std  Var(L_w - Lhat) [API]")
axD.set_title("TEST2: leak-free予測offsetは床を動かすか\n(オラクルだけが0、leak-freeは大域平均並み=非梃子)")
for i, v in enumerate(vals):
    axD.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
axD.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(HERE, "a4_lever.png")
plt.savefig(out, dpi=120)
log(f"saved {out}")

# ============================ JSON ============================
summary = dict(
    n_paired=int(len(paired)),
    hf_std_ratio_hz_tw=med(hf_ratio_acc),
    test1=dict(
        sigmas=SIGMAS,
        reg_err_median_ft={f"{s}": med(reg_err[s]) for s in SIGMAS},
        reg_err_mean_ft={f"{s}": float(np.nanmean(reg_err[s])) for s in SIGMAS},
        match_rms_median_API={f"{s}": med(match_rms[s]) for s in SIGMAS},
        best_sigma_by_reg_err=best_sig_re,
        best_sigma_by_match_rms=best_sig_rms,
        reg_err_delta_best_vs_raw_median_ft=d_re_med,
        reg_err_delta_best_vs_raw_mean_ft=d_re_mean,
        match_rms_delta_best_vs_raw_median_API=d_rms_med,
        match_rms_delta_best_vs_raw_mean_API=d_rms_mean,
        match_rms_frac_wells_improved=float(np.mean(dvec_rms < 0)),
    ),
    test2=dict(
        offset_std_API=std_L,
        knn_resid_std_API=resid_std(knn_pred),
        knn_R2=float(1 - (resid_std(knn_pred) / std_L) ** 2),
        linear_resid_std_API=resid_std(lin_pred),
        linear_R2=float(1 - (resid_std(lin_pred) / std_L) ** 2),
        combined_resid_std_API=resid_std(comb_pred),
        combined_R2=float(1 - (resid_std(comb_pred) / std_L) ** 2),
        within_well_geology_floor_API=within_med,
        pooled_resid_no_removal_API=float(np.sqrt(within_med**2 + std_L**2)),
        pooled_resid_best_leakfree_API=float(np.sqrt(within_med**2 + bp_std**2)),
        pooled_resid_oracle_API=within_med,
        best_leakfree=best_pred[0],
    ),
)
with open(os.path.join(HERE, "a4_lever.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
log("a4_lever.json written")
print("\nDONE")
