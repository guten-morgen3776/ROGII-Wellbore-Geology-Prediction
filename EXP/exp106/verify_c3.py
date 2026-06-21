import numpy as np

d = np.load('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp106/exp106_point.npz', allow_pickle=True)
print("keys:", list(d.keys()))
err = d['err_geo'].astype(float)
sd  = d['krige_sd'].astype(float)
wid = d['wid']
N = len(err)
print("N pts:", N)

# overall pooled
rms_all = np.sqrt(np.mean(err**2))
print("\n=== OVERALL (point-pooled) ===")
print("krige_sd mean: %.4f" % np.nanmean(sd))
print("actual RMS|err_geo|: %.4f" % rms_all)
print("krige_sd RMS: %.4f" % np.sqrt(np.nanmean(sd**2)))

# === LENS 1: point-pooled binning by krige_sd, but use quantile bins (different slicing) ===
print("\n=== quantile bins of krige_sd (10 bins, point-pooled) ===")
mask = np.isfinite(sd) & np.isfinite(err)
sdm = sd[mask]; errm = err[mask]
qs = np.quantile(sdm, np.linspace(0,1,11))
print("%8s %8s %8s %8s %8s" % ("sd_lo","sd_hi","pred_sd","act_rms","n"))
for i in range(10):
    lo,hi = qs[i], qs[i+1]
    m = (sdm>=lo)&(sdm<(hi if i<9 else hi+1e-9))
    if m.sum()==0: continue
    print("%8.2f %8.2f %8.3f %8.3f %8d" % (lo,hi, sdm[m].mean(), np.sqrt(np.mean(errm[m]**2)), m.sum()))

# === LENS 2: per-well-weighted (each well equal weight) ===
print("\n=== per-well-weighted ===")
uw = np.unique(wid)
well_sd = []; well_rms = []
for w in uw:
    m = wid==w
    e = err[m]; s = sd[m]
    well_rms.append(np.sqrt(np.nanmean(e**2)))
    well_sd.append(np.nanmean(s))
well_sd = np.array(well_sd); well_rms = np.array(well_rms)
print("mean per-well krige_sd: %.4f" % well_sd.mean())
print("mean per-well rmse_geo: %.4f" % well_rms.mean())
print("RMS per-well krige_sd: %.4f" % np.sqrt((well_sd**2).mean()))
print("RMS per-well rmse_geo: %.4f" % np.sqrt((well_rms**2).mean()))

# === LENS 3: bin the WELLS by krige_sd_mean, check actual per-well rmse ===
print("\n=== per-well: bin wells by krige_sd_mean (quintiles) ===")
order = np.argsort(well_sd)
qsw = np.quantile(well_sd, np.linspace(0,1,6))
print("%8s %8s %8s %8s %6s" % ("sd_lo","sd_hi","pred_sd","act_rms","nwell"))
for i in range(5):
    lo,hi = qsw[i],qsw[i+1]
    m = (well_sd>=lo)&(well_sd<(hi if i<4 else hi+1e-9))
    if m.sum()==0: continue
    # pooled rms over those wells' points? use sqrt(mean of well rms^2) weighted? do point-pooled for the wells in bin
    print("%8.2f %8.2f %8.3f %8.3f %6d" % (lo,hi, well_sd[m].mean(), np.sqrt((well_rms[m]**2).mean()), m.sum()))

# === LENS 4: calibration ratio across the matched bins claimed ===
print("\n=== claimed example bins reproduced (fixed-edge bins around 8.97,10.19,12.68) ===")
edges = [(8.5,9.5),(9.5,10.7),(12.0,13.5)]
for lo,hi in edges:
    m = (sdm>=lo)&(sdm<hi)
    if m.sum()==0:
        print("%.2f-%.2f: empty"%(lo,hi)); continue
    print("sd %.2f-%.2f: pred %.3f act %.3f n %d" % (lo,hi, sdm[m].mean(), np.sqrt(np.mean(errm[m]**2)), m.sum()))

# correlation between predicted sd and actual |err| at point level
print("\n=== point-level skill of krige_sd ===")
abse = np.abs(errm)
c = np.corrcoef(sdm, abse)[0,1]
print("corr(krige_sd, |err_geo|): %.4f" % c)
# spearman-ish via rank
from scipy.stats import spearmanr
rho,_ = spearmanr(sdm, abse)
print("spearman: %.4f" % rho)
print("corr(well krige_sd_mean, well rmse): %.4f" % np.corrcoef(well_sd, well_rms)[0,1])
