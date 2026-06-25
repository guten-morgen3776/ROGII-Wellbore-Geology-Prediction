"""
Independent adversarial verification of the WINNER gate config.

Winner = joint gate over {pf,uk,hgb}, shallow GBDT (depth2/leaf7/lr0.05/iter250/l2=1/min_leaf40),
lambda=0.7 shrink toward per-fold global LS weight, then exp094 projection.
Claim: tw-fold post-proj = 8.0354, nested honest = 8.0644.

Baseline to beat: clean production gate{pf,uk} joint + 0.15*hgb outside + proj = 8.2364.

This script re-derives the gate machinery itself (not copying strat_gate.py) so the
oracle-weight / OOF / projection plumbing is independently checked.
"""
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingRegressor
import harness as H

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]
md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]

flat = H.rmse(np.zeros_like(t), t)
print(f"SANITY flat={flat:.4f} (want 15.9099) | pf={H.rmse(a['pf'],t):.4f} uk={H.rmse(a['uk'],t):.4f} "
      f"hgb={H.rmse(a['hgb'],t):.4f} e116={H.rmse(a['e116'],t):.4f}")

PT = {k: a[k] for k in ["pf", "uk", "hgb", "e116", "e116_raw"]}

# ---- well index (block order preserved) ----
uniq, first = np.unique(well, return_index=True)
order = np.argsort(first); uniq = uniq[order]
remap = {u: i for i, u in enumerate(uniq)}
inv = np.fromiter((remap[w] for w in well), dtype=np.int64, count=len(well))
nW = len(uniq)
nw_pts = np.bincount(inv, minlength=nW).astype(float)
print(f"nW={nW}  total pts={len(well)}")

# per-well typewell fold (the canonical tw 5-fold)
wf_tw = np.zeros(nW, dtype=int)
seen = {}
for w, f in zip(well, fold):
    if w not in seen:
        seen[w] = f
        wf_tw[remap[w]] = f


def per_well_suffstats(arm_names, arms_pt):
    """Sij(nW,k,k), Sit(nW,k), Stt(nW) + CONSIST feature DataFrame."""
    k = len(arm_names)
    X = np.column_stack([arms_pt[nm] for nm in arm_names])
    Sij = np.zeros((nW, k, k)); Sit = np.zeros((nW, k))
    for i in range(k):
        Sit[:, i] = np.bincount(inv, weights=X[:, i] * t, minlength=nW)
        for j in range(i, k):
            v = np.bincount(inv, weights=X[:, i] * X[:, j], minlength=nW)
            Sij[:, i, j] = v; Sij[:, j, i] = v
    Stt = np.bincount(inv, weights=t * t, minlength=nW)
    # features
    means = np.zeros((nW, k)); feat = {"well": uniq, "n": nw_pts}
    for i, nm in enumerate(arm_names):
        m = np.bincount(inv, weights=X[:, i], minlength=nW) / nw_pts
        am = np.bincount(inv, weights=np.abs(X[:, i]), minlength=nW) / nw_pts
        sq = np.bincount(inv, weights=X[:, i] ** 2, minlength=nW) / nw_pts
        sd = np.sqrt(np.maximum(sq - m * m, 0)); means[:, i] = m
        feat[f"{nm}_mean"] = m; feat[f"{nm}_absmean"] = am; feat[f"{nm}_std"] = sd
    for i, j in combinations(range(k), 2):
        dr = np.sqrt(np.maximum((Sij[:, i, i] - 2 * Sij[:, i, j] + Sij[:, j, j]) / nw_pts, 0))
        cov = Sij[:, i, j] / nw_pts - means[:, i] * means[:, j]
        sdi = np.sqrt(np.maximum(Sij[:, i, i] / nw_pts - means[:, i] ** 2, 0))
        sdj = np.sqrt(np.maximum(Sij[:, j, j] / nw_pts - means[:, j] ** 2, 0))
        feat[f"{arm_names[i]}_{arm_names[j]}_disagree"] = dr
        feat[f"{arm_names[i]}_{arm_names[j]}_corr"] = cov / (sdi * sdj + 1e-9)
    ssm = np.bincount(inv, weights=ss, minlength=nW) / nw_pts
    ss_max = np.zeros(nW); ss_p90 = np.zeros(nW)
    o2 = np.argsort(inv, kind="stable"); inv_s = inv[o2]; ss_s = ss[o2]
    bnd = np.searchsorted(inv_s, np.arange(nW + 1))
    for wi in range(nW):
        seg = ss_s[bnd[wi]:bnd[wi + 1]]
        if len(seg): ss_max[wi] = seg.max(); ss_p90[wi] = np.percentile(seg, 90)
    feat["seedstd_mean"] = ssm; feat["seedstd_max"] = ss_max; feat["seedstd_p90"] = ss_p90
    return Sij, Sit, Stt, pd.DataFrame(feat)


def oracle_weights(Sij, Sit, ridge=1e-3, lo=-0.5, hi=2.0):
    k = Sij.shape[1]; W = np.zeros((nW, k))
    for w in range(nW):
        M = Sij[w] + ridge * (np.trace(Sij[w]) / k + 1e-9) * np.eye(k)
        try:
            W[w] = np.linalg.solve(M, Sit[w])
        except np.linalg.LinAlgError:
            W[w] = 0.0
    return np.clip(W, lo, hi)


def global_w(Sij, Sit, idx):
    k = Sij.shape[1]
    return np.linalg.solve(Sij[idx].sum(0) + 1e-6 * np.eye(k), Sit[idx].sum(0))


def sse_from_W(Sij, Sit, Stt, W):
    return np.einsum("wi,wij,wj->w", W, Sij, W) - 2 * np.einsum("wi,wi->w", W, Sit) + Stt


def gate_oof(Sij, Sit, Stt, st, arm_names, well_fold, lam, gbdt_kw):
    feats = [c for c in st.columns if c not in {"well", "n"}]
    X = st[feats].values; k = len(arm_names)
    Worac = oracle_weights(Sij, Sit)
    Wpred = np.zeros((nW, k))
    for f in sorted(set(well_fold)):
        tr = well_fold != f; te = well_fold == f
        gw = global_w(Sij, Sit, np.where(tr)[0])
        for i in range(k):
            m = HistGradientBoostingRegressor(**gbdt_kw).fit(X[tr], Worac[tr, i], sample_weight=nw_pts[tr])
            Wpred[te, i] = gw[i] + lam * (m.predict(X[te]) - gw[i])
    return Wpred


def predict_pts(Wpred, arm_names, arms_pt):
    X = np.column_stack([arms_pt[nm] for nm in arm_names])
    return np.einsum("ni,ni->n", Wpred[inv], X)


SHALLOW = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=40, random_state=0)
DEFAULT = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def run_winner(well_fold, lam=0.7, gbdt_kw=SHALLOW, subset=("pf", "uk", "hgb")):
    arms_pt = {nm: PT[nm] for nm in subset}
    Sij, Sit, Stt, st = per_well_suffstats(list(subset), arms_pt)
    Wp = gate_oof(Sij, Sit, Stt, st, list(subset), well_fold, lam, gbdt_kw)
    pred = predict_pts(Wp, list(subset), arms_pt)
    pre = H.rmse(pred, t)
    proj = H.project(pred, well, md, dz)
    post = H.rmse(proj, t)
    psse = (proj - t) ** 2  # per-point sq err
    return pre, post, proj, psse


def clean_production(well_fold=wf_tw):
    """gate{pf,uk} joint + 0.15 hgb outside + proj, DEFAULT gbdt, lam=0.5 (exp119 clean)."""
    subset = ("pf", "uk"); arms_pt = {nm: PT[nm] for nm in subset}
    Sij, Sit, Stt, st = per_well_suffstats(list(subset), arms_pt)
    Wp = gate_oof(Sij, Sit, Stt, st, list(subset), well_fold, 0.5, DEFAULT)
    pred = predict_pts(Wp, list(subset), arms_pt)
    pred = 0.85 * pred + 0.15 * PT["hgb"]
    pre = H.rmse(pred, t)
    proj = H.project(pred, well, md, dz)
    return pre, H.rmse(proj, t), proj


if __name__ == "__main__":
    print("\n=== STEP 0: clean production baseline (must == 8.2364) ===")
    cpre, cpost, cproj = clean_production()
    print(f"  clean prod gate{{pf,uk}}+0.15hgb+proj: pre {cpre:.4f}  post {cpost:.4f}")

    print("\n=== STEP 1: reproduce WINNER (tw-fold) ===")
    wpre, wpost, wproj, wpsse = run_winner(wf_tw)
    print(f"  winner joint{{pf,uk,hgb}} shallow lam0.7: pre {wpre:.4f}  post {wpost:.4f}")
    print(f"  claim post=8.0354  | match within 1e-3? {abs(wpost-8.0354)<1e-3}")
    print(f"  gain vs clean 8.2364: {8.2364 - wpost:+.4f}")

    # also reproduce preliminary best (default gbdt lam0.5)
    p2pre, p2post, _, _ = run_winner(wf_tw, lam=0.5, gbdt_kw=DEFAULT)
    print(f"  prelim joint{{pf,uk,hgb}} default lam0.5: pre {p2pre:.4f} post {p2post:.4f} (claim 8.1814)")

    np.save("verify_winner_proj.npy", wproj)
    np.save("verify_winner_psse.npy", wpsse)
    np.save("verify_clean_proj.npy", cproj)
    np.save("verify_winner_wf.npy", wf_tw)
    print("saved winner/clean projections + per-point sse")
