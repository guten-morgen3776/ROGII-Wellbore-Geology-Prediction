"""
exp144 — TEST-time computation of the 8 extra channels (UK + exp116 dip + PF diag + C).

Self-contained & deterministic: reproduces the training features (features_cache_aug.pkl cols
56..63) from the raw well CSVs, so it works for test wells at deploy. Embeds the exp029 variogram
(UK), pf_core hyperparams (PF), and applies the bundled C deploy models. NO precomputed bundle for
UK/exp116 — both recompute from the train CSVs (verified: azimuth-U == first->last CSV direction
cos=1.000; ps == last-known X,Y; b_am1 from CSV). Used by parity_test.py and embedded in the NB.

Channel order (matches feature_names_aug.json[56:]):
  0 uk_dist_d   1 tvt116_dip_d   2 exp116_bnb   3 pf_disagree   4 pf_width   5 pf_neff   6 pf_loglik   7 pf_conf_C
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree

# ============================ UK (exp029 K=4 pure distance) ============================
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
VGM = {
    "ANCC":  {"model": "exp", "c0": 62.88923162619719, "c": 175.09811690138363, "a": 2858.9544017227877},
    "ASTNU": {"model": "exp", "c0": 65.97893945518828, "c": 183.66544719807197, "a": 2858.8492216922195},
    "ASTNL": {"model": "exp", "c0": 63.25932797207119, "c": 177.0995086671807,  "a": 2858.8492216922195},
    "EGFDU": {"model": "exp", "c0": 62.444610563004844,"c": 179.9560772057211,  "a": 3036.522381255088},
    "EGFDL": {"model": "exp", "c0": 61.6625612375456,  "c": 172.09009589783403, "a": 2858.851041190597},
    "BUDA":  {"model": "exp", "c0": 62.65028106603979, "c": 174.28042605933652, "a": 2858.8492216922195},
}
UK_K = 4; UK_BLEND_L = 40000.0; UK_STEP = 25; UK_DRIFT_CAP = 100.0
UK_MIN_NB_PTS = 10; UK_N_CAP = 200; UK_RIDGE = 1e-6


def _rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    return np.where(h <= 0, 0.0, c0 + c * (1.0 - np.exp(-h / max(a, 1e-9))))


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=UK_RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = _vgm_exp(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = _vgm_exp(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return (sol[:n, :] * vs[:, None]).sum(0)


def _cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= UK_N_CAP else idx_arr[::int(np.ceil(n / UK_N_CAP))]


def build_uk_reference(train_files):
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}
    for fpath in train_files:
        w = os.path.basename(fpath).split("__")[0]
        df = pd.read_csv(fpath, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::UK_STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def uk_predict_abs(df, wid, ref, cloud, exclude_self):
    """exp029 K=4 pure-distance offset-UK. Returns (pred_abs over df rows, anchor, kn_mask) or None."""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=wid, errors="ignore") if exclude_self else ref
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:UK_K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < UK_MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < UK_MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, VGM[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(_rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -UK_DRIFT_CAP, UK_DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / UK_BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


# ============================ exp116 leak-free structural dip ============================
EXP116_K = 80


def _well_geom(df):
    """ps_xy (last-known X,Y), U (heel->toe unit dir == training azimuth, verified cos=1.000)."""
    kn = df.TVT_input.notna().values
    if kn.sum() == 0:
        return None
    ps = np.where(kn)[0][-1]
    psxy = np.array([df.X.values[ps], df.Y.values[ps]], float)
    XY = df[["X", "Y"]].dropna().values
    if len(XY) < 2 or not np.all(np.isfinite(psxy)):   # guard NaN anchor -> KDTree crash
        return None
    u = XY[-1] - XY[0]
    nu = np.linalg.norm(u)
    U = u / nu if nu > 0 else np.array([1.0, 0.0])
    return psxy, U


def build_exp116_ctx(train_files):
    """Per train well: b_am1 (from eval TVT), ps_xy, U. KDTree on ps_xy."""
    wids, ps, U, bam1 = [], [], [], []
    for f in train_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f)
        if "TVT" not in df.columns:
            continue
        md, Z, TVT, TI = df["MD"].values, df["Z"].values, df["TVT"].values, df["TVT_input"].values
        known = ~np.isnan(TI); ev = ~known
        if ev.sum() == 0 or known.sum() < 20:
            continue
        g = _well_geom(df)
        if g is None:
            continue
        psxy, Uw = g
        ps_i = np.where(known)[0][-1]
        dZ = Z[ev] - Z[ps_i]; dN = md[ev] - md[ps_i]
        dtvt = TVT[ev] - TVT[ps_i]
        denom = float(np.sum(dN * dN))
        b = float(np.sum(dN * (dtvt + dZ)) / denom) if denom > 0 else 0.0
        wids.append(w); ps.append(psxy); U.append(Uw); bam1.append(b)
    ps = np.array(ps); U = np.array(U); bam1 = np.array(bam1)
    return {"wids": np.array(wids), "ps": ps, "U": U, "b_am1": bam1, "tree": cKDTree(ps)}


def exp116_bnb(df, wid, ctx, exclude_self, k=EXP116_K):
    """Neighbor-inferred dip rate b_nb projected on this well's U (leak-free, self excluded)."""
    g = _well_geom(df)
    if g is None:
        return None
    psxy, U = g
    dd, nn = ctx["tree"].query(psxy, k=min(k + 1, len(ctx["wids"])))
    nn = np.atleast_1d(nn)
    if exclude_self:
        nn = np.array([j for j in nn if ctx["wids"][j] != wid])
    nn = nn[:k]
    if len(nn) < 3:
        return 0.0, U
    pos = ctx["ps"][nn]
    dist = np.hypot(pos[:, 0] - psxy[0], pos[:, 1] - psxy[1])
    w = 1.0 / np.maximum(dist, 1.0) ** 2; w /= w.sum()
    Uw = ctx["U"][nn] * np.sqrt(w)[:, None]
    bw = ctx["b_am1"][nn] * np.sqrt(w)
    D, *_ = np.linalg.lstsq(Uw, bw, rcond=None)
    return float(D @ U), U


# ============================ PF ensemble diagnostics (pf_core hyperparams) ============================
PF_MOM, PF_VN, PF_PN, PF_RP, PF_RR, PF_RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
PF_SEEDS, PF_PART, PF_SCALE = 16, 200, 5.0


def pf_setup(hw, tw):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n < 3 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    return dict(tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, ir=ir, n=n,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD,
                md_v=md_v, z_v=z_v, gr_v=gr_v)


def pf_run_ensemble(S, n_seeds=PF_SEEDS, n_part=PF_PART, seed0=0, scale=PF_SCALE):
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    n, Sd, N = S["n"], n_seeds, n_part
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed0)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal((Sd, N))
    rate = ir + 0.01 * rng.standard_normal((Sd, N))
    w = np.ones((Sd, N)) / N
    ll = np.zeros(Sd)
    pred_s = np.empty((Sd, n)); std_s = np.empty((Sd, n)); neff_s = np.empty((Sd, n)); lik_s = np.empty((Sd, n))
    prev = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = PF_MOM * rate + PF_VN * rng.standard_normal((Sd, N))
        pos = pos + rate * dm + PF_PN * rng.standard_normal((Sd, N))
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        avg_lk = (w * lk).sum(1); ll += np.log(np.maximum(avg_lk, 1e-300)); lik_s[:, i] = avg_lk
        w = w * lk; ws = w.sum(1, keepdims=True); w = np.where(ws > 0, w / ws, 1.0 / N)
        tvt_now = pos - z_v[i]
        m = (w * tvt_now).sum(1)
        std_s[:, i] = np.sqrt(np.maximum((w * (tvt_now - m[:, None]) ** 2).sum(1), 0.0))
        neff_s[:, i] = 1.0 / (w ** 2).sum(1)
        for s in range(Sd):
            if neff_s[s, i] < PF_RESAMP * N:
                cum = np.cumsum(w[s]); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos[s] = pos[s][idx] + PF_RP * rng.standard_normal(N)
                rate[s] = rate[s][idx] + PF_RR * rng.standard_normal(N)
                w[s] = 1.0 / N
        pred_s[:, i] = (w * (pos - z_v[i])).sum(1)
        prev = md_v[i]
    W = np.exp((ll - ll.max()) / scale); W /= W.sum()
    ens_pred = (W[:, None] * pred_s).sum(0)
    disagree = np.sqrt((W[:, None] * (pred_s - ens_pred[None, :]) ** 2).sum(0))
    width = (W[:, None] * std_s).sum(0)
    neff = (W[:, None] * neff_s).sum(0)
    loglik = (W[:, None] * np.log(np.maximum(lik_s, 1e-300))).sum(0)
    return dict(disagree=disagree, width=width, neff=neff, loglik=loglik, md_v=md_v)


def apply_C(disagree, width, neff, loglik, c_models):
    # guard NaN/inf -> sklearn predict_proba would otherwise raise and abort the whole submission
    disagree = np.nan_to_num(np.asarray(disagree, float), nan=0.0, posinf=0.0, neginf=0.0)
    width = np.nan_to_num(np.asarray(width, float), nan=0.0, posinf=0.0, neginf=0.0)
    neff = np.nan_to_num(np.asarray(neff, float), nan=1.0, posinf=200.0, neginf=1.0)
    loglik = np.nan_to_num(np.asarray(loglik, float), nan=0.0, posinf=0.0, neginf=0.0)
    width = np.maximum(width, 0.0)
    X = pd.DataFrame({
        "log_disagree": np.log1p(np.maximum(disagree, 0.0)),
        "log_width": np.log(width + 0.1),
        "log_width2": np.log(width + 0.1) ** 2,
        "log_neff": np.log(np.clip(neff, 1, None)),
        "loglik": np.clip(loglik, -50, 0),
        "log_ratio": np.log1p(np.maximum(disagree, 0.0) / (width + 0.1)),
    })[c_models["feat_cols"]]
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    p_hit = c_models["m_hit"].predict_proba(X)[:, 1]
    p_big = c_models["m_big"].predict_proba(X)[:, 1]
    return (p_hit - p_big).astype(np.float32)


# ============================ orchestration ============================
def build_ctx(train_files, c_models):
    uk_ref, uk_cloud = build_uk_reference(train_files)
    e116 = build_exp116_ctx(train_files)
    return {"uk_ref": uk_ref, "uk_cloud": uk_cloud, "e116": e116, "c_models": c_models}


def augment_well(hw, tw, wid, md_since_ref, ctx, exclude_self=None):
    """Return [N,8] new channels aligned to md_since_ref (the 56-feat eval points). exclude_self for train parity."""
    excl = (exclude_self is not None)
    N = len(md_since_ref)
    out = np.zeros((N, 8), np.float32)

    ev_mask = hw["TVT_input"].isna().values
    ev_idx = np.flatnonzero(ev_mask)
    kn = hw["TVT_input"].notna().values
    if kn.sum() == 0 or ev_idx.size == 0:
        return out
    ps_i = np.where(kn)[0][-1]
    last_MD = float(hw["MD"].values[ps_i]); last_Z = float(hw["Z"].values[ps_i])
    md_ev = hw["MD"].values[ev_idx].astype(float)
    md_since = md_ev - last_MD
    # alignment to the 56-feat eval points (must be identical order)
    if len(md_since) != N or not np.allclose(md_since, md_since_ref, atol=1e-2):
        # fall back: align by nearest md_since (robust to minor row-drops); else leave zeros
        pos = np.searchsorted(md_since, md_since_ref)
        pos = np.clip(pos, 0, len(md_since) - 1)
        align = pos
        ok = np.abs(md_since[align] - md_since_ref) < 1.0
    else:
        align = np.arange(N); ok = np.ones(N, bool)

    # --- UK (delta) ---  each group is isolated: a failure leaves its channels at 0 (~persistence)
    try:
        dfp = hw.dropna(subset=["X", "Y", "Z"]).copy()
        uk = uk_predict_abs(dfp, wid, ctx["uk_ref"], ctx["uk_cloud"], exclude_self=excl)
        if uk is not None:
            pred, anchor, _ = uk
            pred_full = pd.Series(pred, index=dfp.index).reindex(hw.index).values
            pred_full = np.where(np.isfinite(pred_full), pred_full, anchor)
            uk_delta = (pred_full[ev_idx] - anchor).astype(np.float32)
            out[ok, 0] = uk_delta[align][ok]
    except Exception:
        pass

    # --- exp116 dip ---
    try:
        r = exp116_bnb(hw, wid, ctx["e116"], exclude_self=excl)
        if r is not None:
            b_nb, _ = r
            dN = md_ev - last_MD
            dZ = hw["Z"].values[ev_idx].astype(float) - last_Z
            dip_term = (b_nb * dN - dZ).astype(np.float32)
            out[ok, 1] = dip_term[align][ok]
            out[ok, 2] = np.float32(b_nb)
    except Exception:
        pass

    # --- PF diagnostics + C ---
    try:
        S = pf_setup(hw, tw)
        if S is not None and S["n"] == ev_idx.size:
            r = pf_run_ensemble(S)
            C = apply_C(r["disagree"], r["width"], r["neff"], r["loglik"], ctx["c_models"])
            cols = [r["disagree"], r["width"], r["neff"], r["loglik"], C]
            for j, arr in enumerate(cols):
                out[ok, 3 + j] = np.asarray(arr, np.float32)[align][ok]
    except Exception:
        pass
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out
