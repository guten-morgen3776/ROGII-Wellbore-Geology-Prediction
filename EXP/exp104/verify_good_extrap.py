import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h = P["h"]
err_fin = P["err_fin"]
err_flat = P["err_flat"]
err_raw = P["err_raw"]
eucl = P["eucl"]

ex = h > 0
n_ex = int(ex.sum())
print(f"n extrap pts (h>0) = {n_ex}")
print(f"n total pts = {len(h)}")

ae_fin = np.abs(err_fin[ex])
ae_flat = np.abs(err_flat[ex])
ae_raw = np.abs(err_raw[ex])
he = h[ex]
ee = eucl[ex]

# ===== CLAIM reproduction (analyst recipe) =====
frac_fin = 100 * np.mean(ae_fin < 5)
frac_flat = 100 * np.mean(ae_flat < 5)
print(f"\n[CLAIM recipe] frac |err_fin|<5ft = {frac_fin:.3f}%  (analyst said 40.6)")
print(f"[CLAIM recipe] frac |err_flat|<5ft = {frac_flat:.3f}%  (analyst said 29.4)")

# Independent recompute via complement + direct counts (different arithmetic)
cnt_lt = int((ae_fin < 5).sum())
cnt_ge = int((ae_fin >= 5).sum())
alt = 100 * (n_ex - cnt_ge) / n_ex
print(f"[independent complement] frac = {alt:.3f}%  (count<5={cnt_lt})")

# ===== CONFOUND 1: is 'good extrap' just BARELY-extrap (tiny h)? =====
print("\n=== CONFOUND 1: good extrap = small h (barely outside hull)? ===")
print(f"h among extrap: median={np.median(he):.1f}, p90={np.percentile(he,90):.1f}, p99={np.percentile(he,99):.1f}")
good = ae_fin < 5
print(f"h | good(|err|<5): median={np.median(he[good]):.1f}, mean={he[good].mean():.1f}")
print(f"h | bad (|err|>=5): median={np.median(he[~good]):.1f}, mean={he[~good].mean():.1f}")
print("\nfrac good vs h bin (extrap only):")
bins = [0, 50, 100, 250, 500, 1000, 2000, 1e9]
labels = ["0-50","50-100","100-250","250-500","500-1k","1k-2k","2k+"]
fg_fin, fg_flat, shares = [], [], []
for i in range(len(bins)-1):
    m = (he >= bins[i]) & (he < bins[i+1])
    if m.sum() == 0:
        fg_fin.append(np.nan); fg_flat.append(np.nan); shares.append(0); continue
    a = 100*np.mean(ae_fin[m] < 5); b = 100*np.mean(ae_flat[m] < 5)
    sh = 100*((ae_fin[m]<5).sum())/cnt_lt
    fg_fin.append(a); fg_flat.append(b); shares.append(sh)
    print(f"  h {labels[i]:>7}: n={m.sum():>8}  frac_fin<5={a:5.1f}%  frac_flat<5={b:5.1f}%  share_of_good={sh:5.1f}%")

# ===== CONFOUND 2: is 'good extrap' just damping->flat (final == flat)? =====
print("\n=== CONFOUND 2: final damped to flat, so 'good extrap' is really flat? ===")
drift_fin = err_fin[ex] - err_flat[ex]  # = final - flat
adf = np.abs(drift_fin)
print(f"|final-flat| among good: median={np.median(adf[good]):.2f}, mean={adf[good].mean():.2f}")
print(f"|final-flat| among bad : median={np.median(adf[~good]):.2f}, mean={adf[~good].mean():.2f}")
both_good = good & (ae_flat < 5)
print(f"of good-fin pts, frac flat ALSO <5: {100*both_good.sum()/cnt_lt:.1f}%")
print(f"of good-fin pts, frac UK strictly BEAT flat (ae_fin<ae_flat): {100*np.mean(ae_fin[good]<ae_flat[good]):.1f}%")
# good points UNIQUE to UK (flat failed there)
uk_only = good & (ae_flat >= 5)
print(f"good-fin pts where flat FAILED (>=5): {100*uk_only.sum()/cnt_lt:.1f}% of good bucket (UK genuine win)")

# ===== CONFOUND 3: anchor proximity (eucl) trivially good regardless of label =====
print("\n=== CONFOUND 3: anchor proximity (small eucl) drives good? ===")
print(f"eucl among extrap: median={np.median(ee):.1f}, p90={np.percentile(ee,90):.1f}")
print(f"eucl | good: median={np.median(ee[good]):.1f}; eucl | bad: median={np.median(ee[~good]):.1f}")

# ===== CONTROL: deep extrap (h>500) — does the effect survive? =====
print("\n=== CONTROL: deep extrap only (h>500) ===")
deep = he > 500
print(f"n deep = {deep.sum()}")
print(f"deep frac_fin<5={100*np.mean(ae_fin[deep]<5):.1f}%  frac_flat<5={100*np.mean(ae_flat[deep]<5):.1f}%")
print(f"deep frac UK beats flat = {100*np.mean(ae_fin[deep]<ae_flat[deep]):.1f}%")

# overall pooled RMSE among extrap
print(f"\n[pooled RMSE extrap] fin={np.sqrt(np.mean(err_fin[ex]**2)):.3f} flat={np.sqrt(np.mean(err_flat[ex]**2)):.3f} raw={np.sqrt(np.mean(err_raw[ex]**2)):.3f}")

# ---- figure ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
ax = axes[0]
ax.hist(np.clip(ae_fin,0,30), bins=60, alpha=0.65, label="final", color="C0")
ax.hist(np.clip(ae_flat,0,30), bins=60, alpha=0.5, label="flat", color="C1")
ax.axvline(5, color="k", ls="--")
ax.set_title("外挿点の|誤差|分布 (5ft閾値=破線)"); ax.set_xlabel("|err| (ft)"); ax.legend()

ax = axes[1]
xr = range(len(labels))
ax.plot(xr, fg_fin, "o-", label="final"); ax.plot(xr, fg_flat, "s-", label="flat")
ax.set_xticks(list(xr)); ax.set_xticklabels(labels, rotation=30)
ax.set_title("frac |err|<5 vs h (外挿)"); ax.set_ylabel("%"); ax.legend()

ax = axes[2]
ax.bar(list(xr), shares, color="C2")
ax.set_xticks(list(xr)); ax.set_xticklabels(labels, rotation=30)
ax.set_title("良い外挿(|err|<5)の h別 構成比"); ax.set_ylabel("% of good bucket")

plt.tight_layout()
plt.savefig("EXP/exp104/verify_good_extrap.png", dpi=110)
print("\nsaved fig")
