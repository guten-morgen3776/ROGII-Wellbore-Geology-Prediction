"""
Independent verification of exp116 core diagnostics.
Reads raw train CSVs directly + well_features.csv. Recomputes everything from scratch.

Verifies:
 (1) per-well eval drift rate b_a0 = argmin_b ||b*dN - dTVT||; corr with structural dip b_full
 (2) median eval drift rate vs median b_full (steer-out check)
 (3) is eval TVT a linear drift or a random walk? (linear R^2 of TVT~dN, increment autocorr)
 (4) oracle free (a,b) medians + per-well dispersion (predictable from neighbors?)
 + persistence RMSE aggregation cross-check (expect 15.9099)
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
B_struct_map = ref["b_full"].to_dict()
az_map = ref["azimuth"].to_dict()
dip_map = ref["dip_deg"].to_dict()
psxy_map = {c: (ref.loc[c, "ps_x"], ref.loc[c, "ps_y"]) for c in ref.index}

rows = []
sse_persist = 0.0
n_persist = 0
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in B_struct_map:
        continue
    df = pd.read_csv(f, usecols=["MD", "Z", "TVT", "TVT_input"])
    md = df["MD"].values.astype(float)
    Z = df["Z"].values.astype(float)
    TVT = df["TVT"].values.astype(float)
    known = df["TVT_input"].notna().values
    ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]
    dN = md[ev] - md[ps]
    true = TVT[ev]
    tps = TVT[ps]
    dtvt = true - tps

    # persistence error (a=0,b=0): pred=tps -> err = tps-true = -dtvt
    err_p = tps - true
    sse_persist += float(np.sum(err_p ** 2))
    n_persist += len(true)

    # (1) eval drift rate a=0: argmin_b ||b*dN - dtvt||
    sdn2 = float(np.sum(dN * dN))
    b_a0 = float(np.sum(dN * dtvt) / sdn2) if sdn2 > 0 else np.nan

    # oracle free (a,b) no-intercept: dtvt ~ a*dZ + b*dN
    Xm = np.c_[dZ, dN]
    cf, *_ = np.linalg.lstsq(Xm, dtvt, rcond=None)
    orc_a, orc_b = float(cf[0]), float(cf[1])

    # oracle a=-1 best b: argmin_b ||b*dN - (dtvt+dZ)||
    b_am1 = float(np.sum(dN * (dtvt + dZ)) / sdn2) if sdn2 > 0 else np.nan

    # (3a) linear R^2 of TVT~dN over eval
    if len(true) > 3 and np.std(dN) > 0:
        # fit dtvt = c + b*dN
        A = np.c_[np.ones_like(dN), dN]
        coef, *_ = np.linalg.lstsq(A, dtvt, rcond=None)
        pred = A @ coef
        ss_res = np.sum((dtvt - pred) ** 2)
        ss_tot = np.sum((dtvt - dtvt.mean()) ** 2)
        r2_lin = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    else:
        r2_lin = np.nan

    # (3b) increment of TVT along eval (per-1ft? md may not be exactly 1ft step in eval but is 1ft)
    # use diff of true TVT
    inc = np.diff(true)
    if len(inc) > 5 and np.std(inc) > 0:
        # lag-1 autocorr of increments (random walk -> increments ~ white noise, autocorr~0;
        # but a trend -> increments have positive mean; mean-reverting wander -> negative autocorr)
        x = inc - inc.mean()
        ac1 = float(np.sum(x[:-1] * x[1:]) / np.sum(x * x)) if np.sum(x * x) > 0 else np.nan
    else:
        ac1 = np.nan

    # net linear drift contribution vs total wander:
    # rmse if we used best-fit linear (a=0) vs persistence
    rmse_persist_w = float(np.sqrt(np.mean(dtvt ** 2)))  # =sqrt(mean(err_p^2))
    resid_lin = dtvt - b_a0 * dN
    rmse_lin_w = float(np.sqrt(np.mean(resid_lin ** 2)))

    # span of eval TVT (range) vs net drift
    tvt_range = float(true.max() - true.min())
    net_drift = float(b_a0 * (dN.max() - dN.min()))  # signed linear span captured

    rows.append(dict(
        case=case, b_struct=B_struct_map[case], azimuth=az_map[case], dip_deg=dip_map[case],
        b_a0=b_a0, b_am1=b_am1, orc_a=orc_a, orc_b=orc_b,
        r2_lin=r2_lin, ac1=ac1, n_eval=len(true),
        rmse_persist_w=rmse_persist_w, rmse_lin_w=rmse_lin_w,
        tvt_range=tvt_range, net_drift=net_drift,
        ps_x=psxy_map[case][0], ps_y=psxy_map[case][1],
        dN_span=float(dN.max() - dN.min()),
    ))

d = pd.DataFrame(rows)
print(f"n wells scored = {len(d)}")

# ---- persistence aggregation cross-check ----
rmse_persist = np.sqrt(sse_persist / n_persist)
print(f"\n[CHECK] pooled persistence RMSE = {rmse_persist:.4f}  (expect 15.9099)  n_points={n_persist}")

# ---- (1) corr(b_struct, b_a0) ----
m = d.dropna(subset=["b_struct", "b_a0"])
corr_bs = np.corrcoef(m["b_struct"], m["b_a0"])[0, 1]
print(f"\n(1) corr(b_struct, eval_drift_rate b_a0) = {corr_bs:.4f}   (claim ~ -0.009)")
# robustness: spearman + with sign-flip considerations
from scipy.stats import spearmanr
sp = spearmanr(m["b_struct"], m["b_a0"]).correlation
print(f"    spearman = {sp:.4f}")

# ---- (2) medians ----
print(f"\n(2) median eval drift rate b_a0 = {m['b_a0'].median():.4f}  (claim ~0.0005)")
print(f"    median b_struct            = {m['b_struct'].median():.4f}  (claim ~0.024)")
print(f"    median |b_a0|              = {m['b_a0'].abs().median():.4f}")
print(f"    median |b_struct|         = {m['b_struct'].abs().median():.4f}")

# ---- (3) random walk vs linear ----
print(f"\n(3) median linear R^2 (dTVT ~ dN) over eval = {d['r2_lin'].median():.4f}  (low => not linear)")
print(f"    mean linear R^2 = {d['r2_lin'].mean():.4f}")
print(f"    frac wells with R^2<0.1 = {(d['r2_lin']<0.1).mean():.3f}")
print(f"    frac wells with R^2<0.3 = {(d['r2_lin']<0.3).mean():.3f}")
print(f"    median lag-1 autocorr of TVT increments = {d['ac1'].median():.4f}")
# how much does best linear drift reduce per-well rmse vs persistence?
red = (d['rmse_persist_w'] - d['rmse_lin_w'])
print(f"    median per-well rmse reduction from best a=0 linear drift = {red.median():.4f} ft")
print(f"    median per-well persistence rmse = {d['rmse_persist_w'].median():.4f}")
print(f"    median tvt_range = {d['tvt_range'].median():.2f} ft, median |net linear drift| = {d['net_drift'].abs().median():.2f} ft")
# ratio: how much of the TVT range is explained by net linear drift
ratio = (d['net_drift'].abs() / d['tvt_range'].replace(0, np.nan))
print(f"    median |net_drift|/tvt_range = {ratio.median():.3f}  (low => wander dominates, not linear trend)")

# ---- (4) oracle free a/b medians + predictability ----
print(f"\n(4) oracle free a: median={d['orc_a'].median():.4f}  std={d['orc_a'].std():.4f}  (claim a~-0.76)")
print(f"    oracle free b: median={d['orc_b'].median():.4f}  std={d['orc_b'].std():.4f}  (claim b~0.006)")
print(f"    oracle a=-1 best b: median={d['b_am1'].median():.4f}")

# predictability of oracle (a,b) from neighbors: kNN predict orc_a/orc_b, compare to per-well var
cases_arr = d["case"].values
PSxy = d[["ps_x", "ps_y"]].values
tree = cKDTree(PSxy)
K = 12
pred_a = np.zeros(len(d)); pred_b = np.zeros(len(d))
for ii in range(len(d)):
    dd, nb = tree.query(PSxy[ii], k=K + 1)
    nb = [j for j in nb if j != ii][:K]
    pred_a[ii] = d["orc_a"].values[nb].mean()
    pred_b[ii] = d["orc_b"].values[nb].mean()
def r2(y, yhat):
    ss = np.sum((y - yhat) ** 2); st = np.sum((y - y.mean()) ** 2)
    return 1 - ss / st
print(f"    kNN(12) OOS R^2 predicting oracle a from neighbors = {r2(d['orc_a'].values, pred_a):.4f}")
print(f"    kNN(12) OOS R^2 predicting oracle b from neighbors = {r2(d['orc_b'].values, pred_b):.4f}")
print(f"    => low R^2 means per-well (a,b) not recoverable from neighbors")

# corr of net_drift sign with b_struct sign (does dip even set the SIGN of drift?)
sign_agree = np.mean(np.sign(m['b_a0']) == np.sign(m['b_struct']))
print(f"\n    sign agreement(b_a0, b_struct) = {sign_agree:.3f}  (0.5 = random => dip useless even for sign)")

d.to_csv(os.path.join(OUT, "verify_diag.csv"), index=False)
print("\nsaved verify_diag.csv")
