"""
Independent re-implementation to verify exp116 estimation_accuracy claims.
Written from scratch (definitions only borrowed from the task spec).
"""
import os, glob
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = os.path.join(ROOT, "input", "train")

# ---------------------------------------------------------------
# Step 1: per-well quantities
# ---------------------------------------------------------------
recs = []
DN = {}  # per-well dN array for lever-arm
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f)
    MD = df["MD"].to_numpy(float)
    X = df["X"].to_numpy(float)
    Y = df["Y"].to_numpy(float)
    Z = df["Z"].to_numpy(float)
    TVT = df["TVT"].to_numpy(float)
    TI = df["TVT_input"].to_numpy(float)

    known = ~np.isnan(TI)
    ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    # PS = last known row
    ps = np.where(known)[0][-1]

    dZ = Z[ev] - Z[ps]
    dN = MD[ev] - MD[ps]
    dT = TVT[ev] - TVT[ps]
    npt = dT.size
    if npt < 5 or np.dot(dN, dN) <= 0:
        continue

    # --- joint free fit: dT ~ a*dZ + b*dN, no intercept ---
    A = np.column_stack([dZ, dN])
    AtA = A.T @ A
    Atb = A.T @ dT
    coef = np.linalg.solve(AtA, Atb)
    a_free, b_free = float(coef[0]), float(coef[1])
    resid = dT - A @ coef
    dof = max(npt - 2, 1)
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(AtA)
    se_a = float(np.sqrt(cov[0, 0]))
    se_b = float(np.sqrt(cov[1, 1]))

    # --- b_am1 : optimal b with a fixed = -1 ---
    # minimize || b*dN - (dT + dZ) ||  => b = <dN, dT+dZ> / <dN,dN>
    b_am1 = float(np.dot(dN, dT + dZ) / np.dot(dN, dN))

    # --- collinearity |cos| between dZ and dN columns ---
    cosang = float(abs(np.dot(dZ, dN)) / (np.linalg.norm(dZ) * np.linalg.norm(dN)))

    # --- heel->toe horizontal unit vector (full well, first->last row) ---
    dx = X[-1] - X[0]
    dy = Y[-1] - Y[0]
    nrm = np.hypot(dx, dy)
    if nrm > 1e-9:
        ux, uy = dx / nrm, dy / nrm
    else:
        ux, uy = 1.0, 0.0

    recs.append(dict(case=case, a_free=a_free, b_free=b_free, b_am1=b_am1,
                     se_a=se_a, se_b=se_b, cosang=cosang, n=npt,
                     psx=X[ps], psy=Y[ps], ux=ux, uy=uy))
    DN[case] = dN

D = pd.DataFrame(recs)
N = len(D)
print(f"n wells used = {N}")

pos = D[["psx", "psy"]].to_numpy()
U = D[["ux", "uy"]].to_numpy()
b_am1 = D["b_am1"].to_numpy()
a_free = D["a_free"].to_numpy()
b_free = D["b_free"].to_numpy()
cases = D["case"].tolist()

# ---------------------------------------------------------------
# Step 2: LOO neighbor predictors. Compute neighbors by brute-force
# (independent of cKDTree) to avoid any tie-breaking subtleties.
# ---------------------------------------------------------------
# full pairwise distance matrix
diff = pos[:, None, :] - pos[None, :, :]
DIST = np.sqrt((diff ** 2).sum(axis=2))  # N x N
np.fill_diagonal(DIST, np.inf)           # exclude self


def neighbors(i, K):
    idx = np.argsort(DIST[i])[:K]
    d = DIST[i, idx]
    return idx, d


def loo_b_drill(K):
    """For each well, fit D (2-vec) from neighbors' b_am1 = D . u_neighbor
       via IDW-weighted LSQ, then predict b = D . u_self."""
    bp = np.empty(N)
    for i in range(N):
        idx, d = neighbors(i, K)
        w = 1.0 / np.maximum(d, 1.0) ** 2
        w = w / w.sum()
        sw = np.sqrt(w)
        Aw = U[idx] * sw[:, None]          # (K,2)
        yw = b_am1[idx] * sw               # (K,)
        Dv, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        bp[i] = float(Dv @ U[i])
    return bp


def loo_idw(vals, K):
    vp = np.empty(N)
    for i in range(N):
        idx, d = neighbors(i, K)
        w = 1.0 / np.maximum(d, 1.0) ** 2
        w = w / w.sum()
        vp[i] = float(np.dot(w, vals[idx]))
    return vp


def stats(true, pred, name):
    err = pred - true
    ss = float(np.sum(err ** 2))
    st = float(np.sum((true - true.mean()) ** 2))
    r2 = 1 - ss / st
    corr = float(np.corrcoef(true, pred)[0, 1])
    rmse = float(np.sqrt(ss / err.size))
    bias = float(err.mean())
    print(f"  {name:26s} R2={r2:+.4f}  corr={corr:+.4f}  RMSE={rmse:.5f}  bias={bias:+.5f}")
    return dict(r2=r2, corr=corr, rmse=rmse, bias=bias)


# ---------------------------------------------------------------
# (1) b estimation accuracy
# ---------------------------------------------------------------
print("\n=== (1) b estimation, target = b_am1 ===")
print(f"  b_am1 dist: mean={b_am1.mean():+.5f} std={b_am1.std():.5f} median|b|={np.median(np.abs(b_am1)):.5f}")
res_b = {}
for K in [8, 30, 80]:
    res_b[K] = stats(b_am1, loo_b_drill(K), f"b_drill(D.u) K={K}")
bp80 = loo_b_drill(80)

# ---------------------------------------------------------------
# (2) a predictability
# ---------------------------------------------------------------
print("\n=== (2) a predictability, target = a_free ===")
print(f"  a_free dist: mean={a_free.mean():+.4f} median={np.median(a_free):+.4f} std={a_free.std():.4f}")
res_a = {}
for K in [8, 30, 80]:
    res_a[K] = stats(a_free, loo_idw(a_free, K), f"a_free IDW K={K}")

# ---------------------------------------------------------------
# (3) within-well precision + plain-IDW b comparison
# ---------------------------------------------------------------
print("\n=== (3) within-well precision & collinearity ===")
print(f"  |cos(dZ,dN)| median = {D['cosang'].median():.5f}")
print(f"  SE_a median = {D['se_a'].median():.5f}   (a_free between-well std = {a_free.std():.4f}, ratio={D['se_a'].median()/a_free.std():.4f})")
print(f"  SE_b median = {D['se_b'].median():.6f}   (b_free between-well std = {b_free.std():.5f})")

print("\n  plain IDW b vs drilling-azimuth (D.u) b:")
res_plain = {}
for K in [80]:
    res_plain[K] = stats(b_am1, loo_idw(b_am1, K), f"b_am1 plain IDW K={K}")
    stats(b_free, loo_idw(b_free, K), f"b_free plain IDW K={K}")

# ---------------------------------------------------------------
# (4) lever arm
# ---------------------------------------------------------------
print("\n=== (4) lever arm |b_pred - b_am1| * dN ===")
berr = np.abs(bp80 - b_am1)
contrib = np.concatenate([berr[i] * DN[cases[i]] for i in range(N)])
print(f"  |db| K=80: median={np.median(berr):.5f} p90={np.percentile(berr,90):.5f}")
print(f"  |db|*dN per eval point: median={np.median(contrib):.3f}ft p90={np.percentile(contrib,90):.3f}ft max={contrib.max():.1f}ft")
print(f"  after shrink c=0.6: median={0.6*np.median(contrib):.3f}ft p90={0.6*np.percentile(contrib,90):.3f}ft")

# ---------------------------------------------------------------
# summary dict for downstream
# ---------------------------------------------------------------
import json
summary = dict(
    n=N,
    b_drill_R2_K80=res_b[80]["r2"], b_drill_corr_K80=res_b[80]["corr"], b_drill_RMSE_K80=res_b[80]["rmse"], b_drill_bias_K80=res_b[80]["bias"],
    b_drill_R2_K8=res_b[8]["r2"], b_drill_R2_K30=res_b[30]["r2"],
    a_idw_R2_K80=res_a[80]["r2"], a_idw_corr_K80=res_a[80]["corr"],
    a_idw_R2_K8=res_a[8]["r2"], a_idw_R2_K30=res_a[30]["r2"],
    a_free_std=float(a_free.std()), a_free_median=float(np.median(a_free)),
    b_plain_idw_R2_K80=res_plain[80]["r2"], b_plain_idw_corr_K80=res_plain[80]["corr"],
    cosang_median=float(D["cosang"].median()),
    se_a_median=float(D["se_a"].median()), se_b_median=float(D["se_b"].median()),
    b_free_std=float(b_free.std()),
    lever_median_ft=float(np.median(contrib)), lever_p90_ft=float(np.percentile(contrib, 90)),
    berr_median=float(np.median(berr)), berr_p90=float(np.percentile(berr, 90)),
)
print("\nJSON_SUMMARY=" + json.dumps(summary))
