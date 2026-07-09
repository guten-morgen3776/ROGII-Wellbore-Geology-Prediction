"""
VERIFIER completeness probe v1 — genuinely-untried leak-free CHANNELS as per-well gate inputs.

The 6 attacks (a1-a6) all used only arm-disagreement + basic geometry (the 8 cached feats).
Their converging claim: leak-free feats encode per-well DIFFICULTY (magnitude) but carry ~0
info about the SIGN of the optimal weight deviation (which arm is right), so nothing beats the
wall 8.1551. That claim was only tested against those 8 channels.

Here I engineer NEW leak-free per-well features from RAW data that the attacks never tried:
  (C1) pre-PS typewell-fit: how well the ASSIGNED typewell's (TVT,GR) curve matches THIS well's
       known pre-PS (TVT_input,GR). Leak-free (uses only known pre-PS + typewell). Motivated by
       exp131: poor typewell fit -> maybe distrust the GR-based pf arm.
  (C2) GR texture / identifiability in eval zone (roughness, autocorr, dynamic range).
  (C3) structural-surface geometry from EGFDU/EGFDL/ANCC/ASTNU/ASTNL/BUDA markers (known
       everywhere via TVT=EGFDL-Z+C identity): local dip, layer-thickness, marker curvature.
  (C4) wellbore dogleg / heading change / inclination in eval zone.

Two decisive tests:
  (A) correlation screen: Spearman of each NEW feature with the per-well ORACLE weight deviation
      (pf,hgb,cnn) from global. If ~0 for ALL, the sign is unlearnable from these channels too.
  (B) honest nested-ridge (a1's EXACT optimal-linear-map harness) on base-8 + NEW feats.
      If honest OOF still >= 8.1551, the new channels do not break the wall.
"""
import os, sys, time, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import lib194 as L

t0 = time.time()
D = L.load()
G, n, wid, fold, W, K = D['G'], D['n'], D['wid'], D['fold'], D['W'], L.K
FOLDS = sorted(set(fold.tolist())); Ntot = n.sum()
cache = np.load(os.path.join(os.path.dirname(__file__), '..', 'cache194.npz'), allow_pickle=True)
W_GAFF = cache['W_GAFF']; W_ORACLE = cache['W_ORACLE']

TRAIN = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'input', 'train'))

def safe_corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20 or np.std(x[m]) < 1e-9 or np.std(y[m]) < 1e-9:
        return 0.0
    return np.corrcoef(x[m], y[m])[0, 1]

# ------------------------------------------------------------------- build NEW feats
def build_new():
    rows = {}
    keys = ['tw_gr_rms', 'tw_gr_corr', 'tw_gr_meanoff', 'gr_evstd', 'gr_evrough',
            'gr_evrange', 'gr_evac1', 'egfdl_dip', 'egfdl_curv', 'lay_thick',
            'lay_thick_std', 'dogleg_mean', 'dogleg_max', 'headchg', 'incl_mean',
            'z_ev_std', 'gr_ev_vs_pre_off', 'gr_ev_vs_pre_stdr']
    F = {k: np.full(W, np.nan) for k in keys}
    for j, w in enumerate(wid):
        hf = os.path.join(TRAIN, f'{w}__horizontal_well.csv')
        tf = os.path.join(TRAIN, f'{w}__typewell.csv')
        try:
            h = pd.read_csv(hf); tw = pd.read_csv(tf)
        except Exception:
            continue
        ev = h['TVT_input'].isna().values
        kn = ~ev
        md = h['MD'].values.astype(float)
        gr = h['GR'].values.astype(float)
        Z = h['Z'].values.astype(float)
        X = h['X'].values.astype(float); Y = h['Y'].values.astype(float)
        tvt_in = h['TVT_input'].values.astype(float)
        # ---- C1 pre-PS typewell fit (known pre-PS: TVT_input known, GR known) ----
        twt = tw['TVT'].values.astype(float); twg = tw['GR'].values.astype(float)
        ok = kn & np.isfinite(gr) & np.isfinite(tvt_in)
        if ok.sum() > 30 and np.isfinite(twt).sum() > 10:
            gr_tw_at = np.interp(tvt_in[ok], twt, twg, left=np.nan, right=np.nan)
            mm = np.isfinite(gr_tw_at)
            if mm.sum() > 20:
                r = gr[ok][mm] - gr_tw_at[mm]
                F['tw_gr_rms'][j] = np.sqrt(np.mean(r ** 2))
                F['tw_gr_meanoff'][j] = np.mean(r)
                F['tw_gr_corr'][j] = safe_corr(gr[ok][mm], gr_tw_at[mm])
        # ---- C2 GR texture in eval zone ----
        ge = gr[ev]; ge = ge[np.isfinite(ge)]
        if len(ge) > 20:
            F['gr_evstd'][j] = np.std(ge)
            F['gr_evrough'][j] = np.mean(np.abs(np.diff(ge)))
            F['gr_evrange'][j] = np.percentile(ge, 95) - np.percentile(ge, 5)
            if len(ge) > 40 and np.std(ge) > 1e-6:
                F['gr_evac1'][j] = safe_corr(ge[:-1], ge[1:])
        # GR eval vs pre-PS distribution (facies shift): offset & std-ratio
        gk = gr[kn]; gk = gk[np.isfinite(gk)]
        if len(ge) > 20 and len(gk) > 20:
            F['gr_ev_vs_pre_off'][j] = np.mean(ge) - np.mean(gk)
            F['gr_ev_vs_pre_stdr'][j] = (np.std(ge) + 1e-6) / (np.std(gk) + 1e-6)
        # ---- C3 structural surfaces (EGFDL local dip along eval zone) ----
        for col, dipk, curk in [('EGFDL', 'egfdl_dip', 'egfdl_curv')]:
            if col in h.columns:
                s = h[col].values.astype(float)
                se = s[ev]; mde = md[ev]
                mo = np.isfinite(se) & np.isfinite(mde)
                if mo.sum() > 30:
                    dd = np.diff(se[mo]) / (np.diff(mde[mo]) + 1e-9)
                    F[dipk][j] = np.mean(np.abs(dd))
                    F[curk][j] = np.std(dd)
        # layer thickness = EGFDU-EGFDL (upper minus lower marker) over eval
        if 'EGFDU' in h.columns and 'EGFDL' in h.columns:
            th = (h['EGFDU'].values.astype(float) - h['EGFDL'].values.astype(float))[ev]
            th = th[np.isfinite(th)]
            if len(th) > 20:
                F['lay_thick'][j] = np.mean(th); F['lay_thick_std'][j] = np.std(th)
        # ---- C4 wellbore dogleg / heading / inclination in eval zone ----
        idx = np.where(ev)[0]
        if len(idx) > 30:
            xe, ye, ze, mde = X[idx], Y[idx], Z[idx], md[idx]
            dx = np.gradient(xe); dy = np.gradient(ye); dz = np.gradient(ze)
            seg = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) + 1e-9
            tx, ty, tz = dx / seg, dy / seg, dz / seg
            dth = np.sqrt(np.diff(tx) ** 2 + np.diff(ty) ** 2 + np.diff(tz) ** 2)
            F['dogleg_mean'][j] = np.mean(dth); F['dogleg_max'][j] = np.max(dth)
            az = np.arctan2(dy, dx)
            F['headchg'][j] = np.std(np.diff(np.unwrap(az)))
            F['incl_mean'][j] = np.mean(np.abs(dz) / (np.sqrt(dx ** 2 + dy ** 2) + 1e-9))
            F['z_ev_std'][j] = np.std(ze)
    Xnew = np.column_stack([F[k] for k in keys])
    # impute NaN with column median (leak-free-ish; will re-standardize per fold anyway)
    for c in range(Xnew.shape[1]):
        col = Xnew[:, c]; med = np.nanmedian(col)
        col[~np.isfinite(col)] = med if np.isfinite(med) else 0.0
        Xnew[:, c] = col
    return Xnew, keys

Xnew, newkeys = build_new()
print(f'[build] {Xnew.shape} new feats in {time.time()-t0:.1f}s')

# ------------------------------------------------------------------- (A) corr screen
dev = W_ORACLE - W_GAFF[None, :]     # per-well oracle deviation from global (convex oracle)
print('\n(A) |Spearman-ish (Pearson)| of NEW feats vs ORACLE weight deviation (pf,hgb,cnn):')
print(f'    {"feature":18s}  d_pf    d_hgb   d_cnn   |max|')
maxall = 0.0
for c, k in enumerate(newkeys):
    cc = [safe_corr(Xnew[:, c], dev[:, a]) for a in range(3)]
    mx = max(abs(v) for v in cc); maxall = max(maxall, mx)
    print(f'    {k:18s}  {cc[0]:+.3f}  {cc[1]:+.3f}  {cc[2]:+.3f}   {mx:.3f}')
print(f'    ==> max|corr| across ALL new feats x arms = {maxall:.3f}  (cached feats were 0.03-0.06)')

# ------------------------------------------------------------------- (B) honest nested ridge
# base-8 leak-free (exclude rms_* which contain truth) + NEW feats
base8 = np.column_stack([cache[f'feat_{k}'] for k in
                         ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
                          'n_eval', 'md_span', 'absdz_mean', 'dz_std']])
def tangent_basis(k):
    Dm = np.zeros((k, k - 1))
    for j in range(k - 1):
        v = np.zeros(k); v[:j + 1] = 1.0; v[j + 1] = -(j + 1); Dm[:, j] = v / np.linalg.norm(v)
    return Dm
DB = tangent_basis(K)

def honest_ridge_fit(X, tr_idx, lam, mu, sd):
    Xz = (X - mu) / sd
    wg = L.affine_qp(G[tr_idx].sum(axis=0))
    p = X.shape[1]; km1 = K - 1
    Hsum = np.zeros((km1 * p, km1 * p)); bsum = np.zeros(km1 * p)
    for i in tr_idx:
        Gi = G[i]
        Hsum += np.kron(np.outer(Xz[i], Xz[i]), DB.T @ Gi @ DB)
        bsum += np.kron(Xz[i], DB.T @ (Gi @ wg))
    P = np.linalg.solve(Hsum + lam * np.eye(km1 * p), -bsum)
    return wg, P.reshape(p, km1).T

def apply_w(X, wg, M, mu, sd, rows):
    Xz = (X - mu) / sd
    a = (M @ Xz[rows].T).T
    return wg[None, :] + a @ DB.T

def sse_rows(w, rows):
    return np.einsum('wa,wab,wb->w', w, G[rows], w)

# wall
SSE_GAFF = np.zeros(W)
for te in FOLDS:
    tr = fold != te; m = np.where(fold == te)[0]
    SSE_GAFF[m] = sse_rows(np.tile(L.affine_qp(G[tr].sum(0)), (len(m), 1)), m)
WALL = float(np.sqrt(SSE_GAFF.sum() / Ntot))

LAMS = [3e10, 1e10, 3e9, 1e9, 3e8, 1e8]
def nested_oof(X):
    oof = np.zeros(W); Wout = np.zeros((W, K))
    for te in FOLDS:
        tr_mask = fold != te; inner = [f for f in FOLDS if f != te]
        best_lam, best_cv = LAMS[0], 1e9
        for lam in LAMS:
            s_in, n_in = 0.0, 0.0
            for iv in inner:
                itr = np.where(tr_mask & (fold != iv))[0]; iva = np.where(fold == iv)[0]
                mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-9
                wg, M = honest_ridge_fit(X, itr, lam, mu, sd)
                w = apply_w(X, wg, M, mu, sd, iva)
                s_in += sse_rows(w, iva).sum(); n_in += n[iva].sum()
            cv = np.sqrt(s_in / n_in)
            if cv < best_cv: best_cv, best_lam = cv, lam
        tr_idx = np.where(tr_mask)[0]; tem = np.where(fold == te)[0]
        mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-9
        wg, M = honest_ridge_fit(X, tr_idx, best_lam, mu, sd)
        w = apply_w(X, wg, M, mu, sd, tem)
        Wout[tem] = w; oof[tem] = sse_rows(w, tem)
    return float(np.sqrt(oof.sum() / Ntot)), oof, Wout

# oracle-lam (optimistic, holdout-tuned) too, to see the very best-case dip
def oracle_lam_oof(X):
    best = (None, 1e9, None)
    for lam in LAMS:
        oof = np.zeros(W); Wo = np.zeros((W, K))
        for te in FOLDS:
            tr = np.where(fold != te)[0]; tem = np.where(fold == te)[0]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            wg, M = honest_ridge_fit(X, tr, lam, mu, sd)
            w = apply_w(X, wg, M, mu, sd, tem); Wo[tem] = w; oof[tem] = sse_rows(w, tem)
        cv = float(np.sqrt(oof.sum() / Ntot))
        if cv < best[1]: best = (lam, cv, Wo)
    return best

print(f'\n(B) honest nested-ridge (optimal linear per-well map):   wall={WALL:.4f}')
for name, X in [('base8 only', base8),
                ('base8 + NEW(C1-C4)', np.column_stack([base8, Xnew])),
                ('NEW only', Xnew)]:
    cv_n, oof_n, W_n = nested_oof(X)
    lam_o, cv_o, _ = oracle_lam_oof(X)
    print(f'    {name:22s}  NESTED honest OOF={cv_n:.4f}  dWall={cv_n-WALL:+.4f}   '
          f'| oracle-lam(peek) best={cv_o:.4f} (lam={lam_o:.0e})')

print(f'\n[time] {time.time()-t0:.1f}s')
