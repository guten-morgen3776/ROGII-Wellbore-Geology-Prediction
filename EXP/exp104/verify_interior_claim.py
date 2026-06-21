import numpy as np

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h = P['h']
err = P['err_fin']

intr = h < 0
e = err[intr]
a = np.abs(e)
n = e.size

# Method A: analyst's pooled (recompute directly)
rmse_pooled = np.sqrt(np.mean(e**2))
frac10 = (a > 10).mean() * 100
p99 = np.percentile(a, 99)

print(f"n_interior = {n}  ({intr.mean()*100:.2f}% of all eval pts)")
print(f"RMSE_fin(interior) pooled = {rmse_pooled:.4f}")
print(f"frac |err_fin|>10ft = {frac10:.4f}%")
print(f"p99 |err_fin| = {p99:.4f}")

# DIFFERENT METHOD 1: per-well-weighted RMSE (average of per-well interior RMSE)
wid = P['wid']
uw = np.unique(wid[intr])
perwell_rmse = []
perwell_frac = []
for w in uw:
    m = (wid == w) & intr
    ew = err[m]
    perwell_rmse.append(np.sqrt(np.mean(ew**2)))
    perwell_frac.append((np.abs(ew) > 10).mean())
perwell_rmse = np.array(perwell_rmse)
perwell_frac = np.array(perwell_frac)
print(f"\n[per-well] n_wells_with_interior = {len(uw)}")
print(f"[per-well] mean of per-well interior RMSE = {perwell_rmse.mean():.4f}")
print(f"[per-well] median per-well interior RMSE = {np.median(perwell_rmse):.4f}")
print(f"[per-well] mean of per-well frac>10ft = {perwell_frac.mean()*100:.4f}%")

# DIFFERENT METHOD 2: pooled RMSE via sum-of-squares accumulation in chunks (avoid one big mean)
ss = 0.0
cnt = 0
gt10 = 0
for i in range(0, n, 500000):
    chunk = e[i:i+500000]
    ss += np.sum(chunk.astype(np.float64)**2)
    cnt += chunk.size
    gt10 += np.sum(np.abs(chunk) > 10)
print(f"\n[chunked] RMSE = {np.sqrt(ss/cnt):.4f}  frac>10 = {gt10/cnt*100:.4f}%")

# DIFFERENT p99: via sorted rank rather than np.percentile interpolation
asort = np.sort(a)
idx = int(np.ceil(0.99 * n)) - 1
print(f"[rank] p99 |err_fin| (nearest-rank) = {asort[idx]:.4f}")

# extra distribution context
print(f"\nmedian |err_fin| interior = {np.median(a):.4f}")
print(f"p90 |err_fin| interior = {np.percentile(a,90):.4f}")
print(f"signed mean err_fin interior = {e.mean():.4f} (bias)")

# interior better than flat?
eflat = P['err_flat'][intr]
rmse_flat = np.sqrt(np.mean(eflat**2))
print(f"RMSE_flat(interior) = {rmse_flat:.4f}  -> interior fin better than flat? {rmse_pooled < rmse_flat}")

# ============ CONFOUND HUNT ============
# 'interior' (h<0) spans shallow-near-boundary (|h|~0, basically near-extrapolation)
# to deep interior. Is the 22.8% heavy tail uniform, or concentrated at the
# near-boundary (low |h|) pts that are effectively almost-extrapolation? And at
# large eucl (far from anchor, where damp toward anchor distorts)?
absh = np.abs(h[intr])
eu = P['eucl'][intr]
tail = a > 10
print("\n===== CONFOUND: is the interior >10ft tail a proxy for near-boundary / far-eucl? =====")
print(f"median |h| tail vs non-tail : {np.median(absh[tail]):.1f}  vs {np.median(absh[~tail]):.1f}")
print(f"median eucl tail vs non-tail: {np.median(eu[tail]):.1f}  vs {np.median(eu[~tail]):.1f}")

qs = np.quantile(absh, [0, .25, .5, .75, 1.0])
print("interior |h| quartile edges:", np.round(qs, 1))
for i in range(4):
    lo, hi = qs[i], qs[i+1]
    m = (absh >= lo) & (absh <= hi) if i == 3 else (absh >= lo) & (absh < hi)
    print(f"  |h| [{lo:6.0f},{hi:6.0f}) n={m.sum():>8}  RMSE={np.sqrt(np.mean(e[m]**2)):6.3f}  frac>10={(a[m]>10).mean()*100:5.2f}%  p99={np.percentile(a[m],99):6.2f}")

qe = np.quantile(eu, [0, .25, .5, .75, 1.0])
print("interior eucl quartile edges:", np.round(qe, 1))
for i in range(4):
    lo, hi = qe[i], qe[i+1]
    m = (eu >= lo) & (eu <= hi) if i == 3 else (eu >= lo) & (eu < hi)
    print(f"  eucl [{lo:6.0f},{hi:6.0f}) n={m.sum():>8}  RMSE={np.sqrt(np.mean(e[m]**2)):6.3f}  frac>10={(a[m]>10).mean()*100:5.2f}%  p99={np.percentile(a[m],99):6.2f}")

nb = absh < 25
deep = absh >= 200
print(f"\nnear-boundary interior |h|<25: n={nb.sum()} ({nb.mean()*100:.1f}%) frac>10={(a[nb]>10).mean()*100:.2f}% RMSE={np.sqrt(np.mean(e[nb]**2)):.3f}")
print(f"deep interior |h|>=200      : n={deep.sum()} ({deep.mean()*100:.1f}%) frac>10={(a[deep]>10).mean()*100:.2f}% RMSE={np.sqrt(np.mean(e[deep]**2)):.3f}")
print(f"frac of >10 tail pts in shallowest-|h| quartile = {(absh[tail] < qs[1]).mean()*100:.1f}%  (uniform would be 25%)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].hist(np.clip(e, -40, 40), bins=120, color="steelblue"); ax[0].axvline(0, color="k", lw=.7)
ax[0].set_title(f"内挿点 err_fin\nRMSE={rmse_pooled:.2f} >10ft={frac10:.1f}% p99={p99:.1f}"); ax[0].set_xlabel("err_fin (ft)")
edges = np.linspace(0, np.percentile(absh, 99), 25); cent = .5*(edges[:-1]+edges[1:])
fr = [(a[(absh>=edges[j])&(absh<edges[j+1])]>10).mean()*100 if ((absh>=edges[j])&(absh<edges[j+1])).sum() else np.nan for j in range(len(edges)-1)]
rm = [np.sqrt(np.mean(e[(absh>=edges[j])&(absh<edges[j+1])]**2)) if ((absh>=edges[j])&(absh<edges[j+1])).sum() else np.nan for j in range(len(edges)-1)]
ax[1].plot(cent, fr, "-o", ms=3); ax[1].set_title("frac>10ft vs 内挿深さ|h|"); ax[1].set_xlabel("|h| (ft)"); ax[1].set_ylabel("frac>10 (%)")
ax[2].plot(cent, rm, "-o", ms=3, color="firebrick"); ax[2].set_title("内挿RMSE vs |h|"); ax[2].set_xlabel("|h| (ft)"); ax[2].set_ylabel("RMSE (ft)")
plt.tight_layout(); plt.savefig("EXP/exp104/verify_interior_claim.png", dpi=110); print("\nsaved fig")
