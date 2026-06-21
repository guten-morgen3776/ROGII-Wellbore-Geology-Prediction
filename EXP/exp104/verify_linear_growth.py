import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
md = P["md_from_ps"].astype(np.float64)
err = np.abs(P["err_fin"].astype(np.float64))
n = md.size
print(f"n points = {n}")

# ---- Method A: reproduce analyst global lstsq (sanity, point-pooled) ----
A = np.column_stack([md, np.ones_like(md)])
sl, ic = np.linalg.lstsq(A, err, rcond=None)[0]
print(f"[pooled lstsq] slope/1000={sl*1000:.4f} intercept={ic:.4f}")

# quadratic
Aq = np.column_stack([md**2, md, np.ones_like(md)])
c2, c1, c0 = np.linalg.lstsq(Aq, err, rcond=None)[0]
print(f"[pooled quad] md^2 coef={c2*1e6:.4f}e-6 (neg=concave) md coef/1000={c1*1000:.4f} c0={c0:.4f}")

# near PS
m10 = md <= 10
print(f"[near PS md<=10] n={m10.sum()} mean|fin|={err[m10].mean():.4f}")

# ---- Method B (DIFFERENT): binned medians + robust slope via bin centroids,
#      equal-weight per bin (NOT point-pooled), to dodge the heavy-tail / density skew ----
# bins of 100ft from 0 to max
edges = np.arange(0, md.max()+100, 100)
idx = np.digitize(md, edges) - 1
nb = len(edges)-1
bin_med = np.full(nb, np.nan)
bin_mean = np.full(nb, np.nan)
bin_cnt = np.zeros(nb)
bin_ctr = (edges[:-1]+edges[1:])/2
for b in range(nb):
    mk = idx == b
    c = mk.sum()
    bin_cnt[b] = c
    if c >= 30:  # need enough pts
        bin_med[b] = np.median(err[mk])
        bin_mean[b] = err[mk].mean()

valid = ~np.isnan(bin_med)
# slope from bin MEDIANS (equal weight per bin), robust to tails
Bb = np.column_stack([bin_ctr[valid], np.ones(valid.sum())])
slm, icm = np.linalg.lstsq(Bb, bin_med[valid], rcond=None)[0]
print(f"[bin-median equalwt] slope/1000={slm*1000:.4f} intercept={icm:.4f} nbins={valid.sum()}")
# slope from bin MEANS equal weight
slmn, icmn = np.linalg.lstsq(Bb, bin_mean[valid], rcond=None)[0]
print(f"[bin-mean equalwt] slope/1000={slmn*1000:.4f} intercept={icmn:.4f}")

# curvature via quadratic on bin means
Bq = np.column_stack([bin_ctr[valid]**2, bin_ctr[valid], np.ones(valid.sum())])
q2,q1,q0 = np.linalg.lstsq(Bq, bin_mean[valid], rcond=None)[0]
print(f"[bin-mean quad] md^2 coef={q2*1e6:.4f}e-6 (neg=concave)")

# ---- intercept near PS: bin-median of first bin (0-100) and md<=10 median ----
print(f"[near PS md<=10] median|fin|={np.median(err[m10]):.4f}")
print(f"[first bin 0-100] mean|fin|={bin_mean[0]:.4f} median={bin_med[0]:.4f}")

# ---- breakaway check: compare local slope in far half vs near half ----
half = np.median(md)
near = md <= half
far = md > half
def loc_slope(mask):
    Am = np.column_stack([md[mask], np.ones(mask.sum())])
    s,i = np.linalg.lstsq(Am, err[mask], rcond=None)[0]
    return s*1000
print(f"[near-half slope/1000]={loc_slope(near):.4f} [far-half slope/1000]={loc_slope(far):.4f} (far<near => concave/decel)")

# decile-based local slope to detect acceleration
qs = np.quantile(md, np.linspace(0,1,11))
print("decile md ranges & local slope/1000:")
for k in range(10):
    lo,hi = qs[k],qs[k+1]
    mk = (md>=lo)&(md<hi) if k<9 else (md>=lo)&(md<=hi)
    if mk.sum()>50:
        Am = np.column_stack([md[mk], np.ones(mk.sum())])
        s,_ = np.linalg.lstsq(Am, err[mk], rcond=None)[0]
        print(f"  d{k+1} [{lo:.0f},{hi:.0f}] n={mk.sum()} slope/1000={s*1000:.4f}")

# ---- plot ----
fig, ax = plt.subplots(1,2, figsize=(13,5))
ax[0].plot(bin_ctr[valid], bin_mean[valid], "o-", ms=3, label="bin mean |err_fin|")
ax[0].plot(bin_ctr[valid], bin_med[valid], "s-", ms=3, label="bin median |err_fin|")
xx = np.linspace(0, md.max(), 100)
ax[0].plot(xx, sl*xx+ic, "k--", label=f"pooled lstsq {sl*1000:.3f}/1000kft")
ax[0].set_xlabel("md_from_ps (ft)"); ax[0].set_ylabel("|err_fin| (ft)")
ax[0].set_title("誤差の距離依存 (linear growth check)"); ax[0].legend()
ax[1].plot(bin_ctr[valid][:-1], np.diff(bin_mean[valid])/np.diff(bin_ctr[valid])*1000, ".-")
ax[1].axhline(0, color="gray", lw=.5)
ax[1].set_xlabel("md_from_ps (ft)"); ax[1].set_ylabel("local slope (ft per 1000ft)")
ax[1].set_title("局所傾き (breakaway acceleration?)")
fig.tight_layout()
fig.savefig("EXP/exp104/verify_linear_growth.png", dpi=110)
print("saved fig")
