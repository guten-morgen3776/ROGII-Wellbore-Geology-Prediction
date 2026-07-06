"""exp184: 亜種 prep(combined の build grid+ramp / kde の per-fold innovation bank)を
exp166 build_setup / exp149 extract_dist と **同一プロトコル**で移植(自己完結・leak-free)。
notebook にインライン化する前に、原典と一致するか検証するための共有実装。
"""
import os, sys, glob
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.ndimage import uniform_filter1d

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)

# ---- exp149 KDE bank params(extract_dist.py と厳密一致)----
NFOLD = 5; LAT_DZDM = 0.20; SMOOTH_W = 9; EDGE_TRIM = 6; RATE_GEO_MAX = 0.30
MOM_FIX = 0.998; BW_SCALE = 0.5; NSAMP = 200_000; SMOOTH_PCT = 99.0
RATE_CLIP_PCT = (0.2, 99.8); KDE_SEED = 20260628


def _build_grid(tvt, gr, step=0.1):
    vmin = float(tvt[0]); vmax = float(tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    return np.interp(xs, tvt, gr).astype(np.float64), vmin, step


# ============================ combined (exp132 ramp) ============================
def _incl_deg(hw):
    dZ = hw.Z.diff(); dXY = np.hypot(hw.X.diff(), hw.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def _make_ref(tvt, gr):
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2:
        return None, None
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    u, idx = np.unique(tvt, return_inverse=True)
    g = np.zeros_like(u); c = np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0)
    return u, g / c


def build_setup(hw, n_eval, ev_X, ev_Y):
    """exp166 build_setup と同一: 自ビルド grid + ramp w_steps(eval点ごと)。leak-free(TVT_input known-only)。"""
    hw = hw.copy()
    hw["incl"] = _incl_deg(hw)
    hor = hw.incl.values >= 85
    il = int(np.argmax(hor)) if hor.any() else len(hw)
    build = hw.iloc[:il]
    Ta, Ga = _make_ref(build.TVT_input.values, build.GR.values)
    if Ta is None or len(Ta) < 2:
        return dict(has_build=False)
    ggb, vminb, stepb = _build_grid(Ta, Ga)
    bx, by = build.X.values, build.Y.values
    if len(bx) > 0:
        d_ev = np.sqrt((ev_X[:, None] - bx[None, :]) ** 2 + (ev_Y[:, None] - by[None, :]) ** 2).min(axis=1)
    else:
        d_ev = np.full(n_eval, 1e9)
    w_steps = np.clip(1.0 - d_ev / 2400.0, 0.0, 1.0).astype(np.float64)
    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,
                a0b=float(Ta[0]), a1b=float(Ta[-1]), w_steps=w_steps)


# ============================ kde (exp149 leave-one-fold-out) ============================
def _smooth(x, w):
    if w <= 1 or len(x) < w:
        return x
    return uniform_filter1d(x, size=w, mode="nearest")


def _extract_well(hw):
    md = hw.MD.values.astype(float); z = hw.Z.values.astype(float)
    tvt = hw.TVT.values.astype(float); ti = hw.TVT_input.values.astype(float)
    ok = np.isfinite(md) & np.isfinite(z) & np.isfinite(tvt)
    md, z, tvt, ti = md[ok], z[ok], tvt[ok], ti[ok]
    n_eval = int(np.sum(~np.isfinite(ti)))
    if len(md) < 40:
        return None
    pos = tvt + z
    pos_s = _smooth(pos, SMOOTH_W)
    dmd = np.diff(md); dz = np.diff(z)
    good = dmd > 0
    dmd_safe = np.where(good, dmd, 1.0)
    incl = np.abs(np.where(good, dz / dmd_safe, 1.0))
    rate = np.where(good, np.diff(pos_s) / dmd_safe, 0.0)
    keep = good & (incl < LAT_DZDM) & (np.abs(rate) < RATE_GEO_MAX)
    if EDGE_TRIM > 0 and len(keep) > 2 * EDGE_TRIM:
        keep[:EDGE_TRIM] = False; keep[-EDGE_TRIM:] = False
    rate_geo = rate[keep]
    contig = keep[:-1] & keep[1:]
    return rate_geo, rate[:-1][contig], rate[1:][contig], n_eval


def _build_bank(innov, smooth=False):
    v = np.asarray(innov, float); v = v[np.isfinite(v)]
    if smooth:
        thr = np.percentile(np.abs(v), SMOOTH_PCT); v = v[np.abs(v) <= thr]
    if len(v) < 50 or np.std(v) == 0:
        return np.zeros(NSAMP)
    kde = gaussian_kde(v); kde.set_bandwidth(kde.factor * BW_SCALE)
    return kde.resample(NSAMP, seed=KDE_SEED)[0].astype(np.float64)


def build_kde_banks(train_dir, wells=None, verbose=False):
    """exp149 extract_dist と同一: 5-fold(i%5)・leave-one-fold-out で innov KDE bank / mom / rate_lo,hi。
    返り値: dict tag->{innov, mom, rate_lo, rate_hi}(tag='g' 全体 / '0'..'4' fold除外)+ fold_of。"""
    if wells is None:
        wells = sorted(os.path.basename(f).split("__")[0]
                       for f in glob.glob(os.path.join(train_dir, "*__horizontal_well.csv")))
    fold_of = {w: i % NFOLD for i, w in enumerate(wells)}
    pw = {}
    for k, wid in enumerate(wells):
        hw = pd.read_csv(os.path.join(train_dir, f"{wid}__horizontal_well.csv"))
        if "TVT" not in hw.columns:
            continue
        r = _extract_well(hw)
        if r is None:
            continue
        pw[wid] = (r[0], r[1], r[2])
        if verbose and (k + 1) % 200 == 0:
            sys.stderr.write(f"  kde extract {k+1}/{len(wells)}\n")
    banks = {}
    for f in range(-1, NFOLD):
        if f == -1:
            sel = list(pw.keys()); tag = "g"
        else:
            sel = [w for w in pw if fold_of[w] != f]; tag = str(f)
        prev = np.concatenate([pw[w][1] for w in sel])
        cur = np.concatenate([pw[w][2] for w in sel])
        rate = np.concatenate([pw[w][0] for w in sel])
        innov = cur - MOM_FIX * prev
        banks[tag] = dict(innov=_build_bank(innov, smooth=False), mom=MOM_FIX,
                          rate_lo=float(np.percentile(rate, RATE_CLIP_PCT[0])),
                          rate_hi=float(np.percentile(rate, RATE_CLIP_PCT[1])))
    return banks, fold_of


def kde_for(banks, fold_of, wid):
    """well の fold を除外した bank(deploy/未知は 'g')。exp166 kde_for と同じ tag 規則。"""
    tag = str(fold_of.get(wid, -1))
    if tag == "-1" or wid not in fold_of:
        tag = "g"
    b = banks[tag]
    return dict(innov=b["innov"], mom_kde=b["mom"],
                rlo=b["rate_lo"] - 0.05, rhi=b["rate_hi"] + 0.05)
