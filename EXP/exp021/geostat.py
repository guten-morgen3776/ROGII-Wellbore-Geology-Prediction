"""
exp021 — geostatistics core (variograms + kriging) for the offset-well predictor.

We are replacing exp004's IDW-weighted least-squares **plane** (a 1st-order trend
surface fit with the heuristic weight pw = exp(-r/r.std)) by a kriging estimator
that uses the spatial correlation structure of the formation surface explicitly.

Two kriging flavours, exactly as posed:
  * Ordinary Kriging (OK): constant unknown mean, no trend. Weights sum to 1.
    Reverts to the local data mean when the target leaves the data hull (bad for a
    strongly-dipping surface that must be *extrapolated* along the target well).
  * Universal Kriging (UK) / kriging-with-trend: Z(x)=Σ_k β_k f_k(x)+ε(x) with
    f=[1,X,Y] (1st order, same trend family as exp004's plane). GLS trend + kriging
    of the residual. When the residual is pure nugget, UK -> GLS plane (~exp004).

Geometric anisotropy: rotate coords by `angle` (deg, math convention, x-axis=0,
CCW) and stretch the minor axis by `ratio`=range_major/range_minor, then use an
isotropic variogram on the transformed lag. ratio=1 => isotropic.

All float64. Kriging matrices are factored once per (well,formation) and solved for
all trajectory points at once (RHS is (n+p) x M).
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import lu_factor, lu_solve

# ---------------------------------------------------------------------------
# Variogram models  gamma(h):  gamma(0)=0;  for h>0 jumps to nugget c0.
#   params = (c0 nugget, c partial-sill, a range-parameter)
#   exponential: effective range ~ 3a ;  spherical: range = a
# ---------------------------------------------------------------------------
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)

def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float)
    a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)

MODELS = {"exp": vgm_exp, "sph": vgm_sph}


# ---------------------------------------------------------------------------
# Empirical variogram (omnidirectional + directional)
# ---------------------------------------------------------------------------
def empirical_variogram(X, Y, v, bins, azimuth=None, atol_deg=22.5,
                        max_pairs=400_000, rng=None):
    """Classic Matheron semivariance from WITHIN-cloud pairs.

    X,Y,v : 1D arrays of one cloud's points (v already detrended for UK residual
            variograms, or raw for OK).
    bins  : lag bin edges (ft).
    azimuth : if not None, keep only pairs whose lag direction is within
              +-atol_deg of `azimuth` (deg, undirected 0..180).
    Returns (lag_centers, gamma, npairs) aggregated as SUMS so callers can pool
    across many clouds before dividing.
    """
    n = len(X)
    if n < 2:
        nb = len(bins) - 1
        return np.zeros(nb), np.zeros(nb), np.zeros(nb, int)
    iu, ju = np.triu_indices(n, k=1)
    if max_pairs and len(iu) > max_pairs:
        rng = rng or np.random.default_rng(0)
        sel = rng.choice(len(iu), size=max_pairs, replace=False)
        iu, ju = iu[sel], ju[sel]
    dx = X[iu] - X[ju]
    dy = Y[iu] - Y[ju]
    h = np.hypot(dx, dy)
    sv = 0.5 * (v[iu] - v[ju]) ** 2
    if azimuth is not None:
        ang = np.degrees(np.arctan2(dy, dx)) % 180.0
        d = np.abs(ang - azimuth)
        d = np.minimum(d, 180.0 - d)
        keep = d <= atol_deg
        h, sv = h[keep], sv[keep]
    idx = np.digitize(h, bins) - 1
    nb = len(bins) - 1
    sums = np.zeros(nb); cnts = np.zeros(nb, int); lags = np.zeros(nb)
    for b in range(nb):
        m = idx == b
        cnts[b] = m.sum()
        if cnts[b]:
            sums[b] = sv[m].sum()
            lags[b] = h[m].mean()
    return lags, sums, cnts


def fit_variogram_model(lags, gamma, npairs, model="exp", sill_cap=None):
    """Weighted (by npairs) least-squares fit of (c0, c, a) to an empirical vgm.

    Constrained: c0>=0, c>=0, a>0. Coarse grid + local polish (no scipy.optimize
    dependency on bounds machinery; robust & deterministic)."""
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.nan}
    f = MODELS[model]
    gmax = gamma.max()
    sill_hi = gmax * 1.5 if sill_cap is None else sill_cap
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        for c0 in c0_grid:
            # given a,c0 solve c by weighted LS (closed form, clipped >=0)
            basis = f(lags, 0.0, 1.0, a)  # gamma with c0=0,c=1
            num = np.sum(w * (gamma - c0) * basis)
            den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, sill_hi))
            pred = f(lags, c0, c, a)
            err = np.sqrt(np.sum(w * (pred - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    return best


# ---------------------------------------------------------------------------
# Anisotropy transform
# ---------------------------------------------------------------------------
def aniso_transform(dx, dy, angle_deg, ratio):
    """Rotate (dx,dy) so `angle_deg` becomes the major axis, stretch minor by ratio.
    ratio = range_major / range_minor (>=1). Returns transformed distance."""
    if ratio is None or ratio == 1.0:
        return np.hypot(dx, dy)
    t = np.radians(angle_deg)
    ct, st = np.cos(t), np.sin(t)
    u = ct * dx + st * dy            # along major axis
    v = -st * dx + ct * dy           # along minor axis
    return np.hypot(u, v * ratio)    # stretch minor -> shorter effective range


# ---------------------------------------------------------------------------
# Kriging predictors.  Return prediction at (Xt,Yt) given data (Xs,Ys,vs).
# vgm: dict(model,c0,c,a). aniso: (angle_deg, ratio) or None.
# ---------------------------------------------------------------------------
def _pair_dist(Xa, Ya, Xb, Yb, aniso):
    dx = Xa[:, None] - Xb[None, :]
    dy = Ya[:, None] - Yb[None, :]
    if aniso is None:
        return np.hypot(dx, dy)
    return aniso_transform(dx, dy, aniso[0], aniso[1])


def _gamma_of(h, vgm):
    return MODELS[vgm["model"]](h, vgm["c0"], vgm["c"], vgm["a"])


def krige(Xs, Ys, vs, Xt, Yt, vgm, kind="UK", aniso=None,
          trend_X=None, trend_Y=None, ridge=1e-6):
    """kind in {'OK','UK'}.  trend_X/trend_Y let UK use the SAME (X,Y) units the
    data were fit in (raw coords). Returns prediction array over targets, and the
    GLS/OLS trend value (for diagnostics) — here just the prediction.
    """
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    # data-data variogram matrix
    Hdd = _pair_dist(Xs, Ys, Xs, Ys, aniso)
    G = _gamma_of(Hdd, vgm)
    np.fill_diagonal(G, 0.0)
    # data-target
    Hdt = _pair_dist(Xs, Ys, Xt, Yt, aniso)   # n x M
    g0 = _gamma_of(Hdt, vgm)

    if kind == "OK":
        # [G 1; 1' 0] [lam; mu] = [g0; 1]
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = G
        A[:n, n] = 1.0; A[n, :n] = 1.0
        A[:n, :n] += ridge * np.eye(n)
        rhs = np.ones((n + 1, M))
        rhs[:n, :] = g0
    else:  # UK, 1st-order trend f=[1,X,Y]
        # center coords for conditioning
        cx, cy = Xs.mean(), Ys.mean()
        F = np.c_[np.ones(n), Xs - cx, Ys - cy]            # n x 3
        p = F.shape[1]
        A = np.zeros((n + p, n + p))
        A[:n, :n] = G + ridge * np.eye(n)
        A[:n, n:] = F; A[n:, :n] = F.T
        f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T          # p x M
        rhs = np.zeros((n + p, M))
        rhs[:n, :] = g0
        rhs[n:, :] = f0

    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]                       # n x M
    pred = (lam * vs[:, None]).sum(0)      # M
    return pred
