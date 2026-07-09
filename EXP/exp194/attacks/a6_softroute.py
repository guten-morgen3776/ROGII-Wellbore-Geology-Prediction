"""
a6_softroute — strategy a6: multinomial soft arm-routing + two-stage collapse detector.

Object: per-well BLEND weights over arms [pf,hgb,cnn,pers]. Arms are FIXED leak-free OOF preds.
Wall to beat (honest typewell 5-fold OOF, raw pooled RMSE) = 8.1551.

Two nonlinear forms (DIFFERENT from a regressor stacker):

(A) SOFTMAX ROUTER.  per-well simplex over pf/hgb/cnn from leak-free features, plus a global
    de-shrink scalar s so the affine wall is representable at max-L2:
        z_i = b + Wc @ x_i        (x_i = standardized leak-free feats)
        p_i = softmax(z_i)        (3-simplex over pf/hgb/cnn)
        w_i = [ s*p_i ;  1 - s ]  (s = global learnable de-shrink; pers absorbs 1-s)
    Trained by gradient descent (L-BFGS) to minimize honest pooled SSE on TRAIN fold + lam*||Wc||^2.
    lam sweep = diffuse (->global affine wall) ... sharp (per-well routing). L2 only on the
    feature coefficients Wc, so lam->inf recovers the best GLOBAL affine (nonneg real) == wall.
    Variant A2: per-well de-shrink too (extra logit head), same L2 sweep.

(B) TWO-STAGE DETECTOR.  stage-1 logistic classifier of "collapse well" from leak-free
    disagreement (label from TRAIN truth only), stage-2 blend toward a TRAIN-optimal robust
    weight only on detected collapse wells:  w_i = (1-g_i) w_global + g_i w_robust.
    Sweep gate sharpness (soft prob .. hard threshold) and robust-well quantile.

All scoring is nested typewell 5-fold OOF via the residual Gram (w^T G_w w). Params fit on
train folds, features standardized with TRAIN stats, applied to holdout only.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP194 = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, EXP194)

import torch
torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)   # match Gram/feature precision
DEV = torch.device('cpu')   # tiny problem, deterministic L-BFGS on CPU

# ------------------------------------------------------------------- load cache
C = np.load(os.path.join(EXP194, 'cache194.npz'), allow_pickle=True)
G = C['G'].astype(np.float64)          # (W,4,4)
n = C['n'].astype(np.float64)          # (W,)
wid = C['wid']
fold = C['fold'].astype(int)
grp = C['grp']
W_GAFF = C['W_GAFF']
W_GAFF_OOF = C['W_GAFF_OOF']
SSE_GAFF_OOF = C['SSE_GAFF_OOF']
W_BALANCED = C['W_BALANCED']
feat_keys = list(C['feat_keys'])
Wn = len(wid)
FOLDS = sorted(set(fold.tolist()))
Ntot = n.sum()

# leak-free feature matrix (NO rms_* — those contain truth)
LEAKFREE = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
            'n_eval', 'md_span', 'absdz_mean', 'dz_std']
X = np.column_stack([C[f'feat_{k}'] for k in LEAKFREE]).astype(np.float64)  # (W, p)
P = X.shape[1]

Gt = torch.tensor(G, device=DEV)       # (W,4,4)
nt = torch.tensor(n, device=DEV)

REAL = [0, 1, 2]


def sse_rows(w):
    """w: np (W,4) -> per-well SSE via Gram."""
    return np.einsum('wa,wab,wb->w', w, G, w)


def pooled(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / n.sum()))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))


# difficulty axis for stratification / easy_harm (truth-derived: EVALUATION ONLY)
diff_w = np.sqrt(np.einsum('a,wab,b->w', W_GAFF, G, W_GAFF) / np.maximum(n, 1))
EASY = diff_w < 6.0     # easy wells (<6 ft)
WALL_EASY = pooled(SSE_GAFF_OOF, EASY)   # 4.035 per prompt


def easy_harm(sse):
    return pooled(sse, EASY) - WALL_EASY


def thintail(sse_new, sse_ref):
    d = sse_ref - sse_new
    tot = d.sum()
    if tot <= 0:
        return dict(top10=np.nan, top50=np.nan, nimp=int((d > 1e-6).sum()),
                    nhurt=int((d < -1e-6).sum()), gain=float(tot))
    o = np.argsort(d)[::-1]
    return dict(top10=float(d[o[:10]].sum() / tot * 100),
                top50=float(d[o[:50]].sum() / tot * 100),
                nimp=int((d > 1e-6).sum()), nhurt=int((d < -1e-6).sum()),
                gain=float(tot))


# =====================================================================  (A) softmax router
def router_loss(b, Wc, s, Gsub, nsub, Xsub, lam, per_well_deshrink=None):
    """torch loss = pooled MSE (sum SSE / sum n) over subset + lam*||Wc||^2.
       per_well_deshrink: optional (bb, Wb) for per-well s = softplus head."""
    z = b[None, :] + Xsub @ Wc.T                 # (m,3)
    p = torch.softmax(z, dim=1)                  # (m,3) simplex over pf/hgb/cnn
    if per_well_deshrink is None:
        ss = s.expand(p.shape[0])                # (m,)
    else:
        bb, Wb = per_well_deshrink
        ss = s + (bb + Xsub @ Wb)                # s is base, head adds per-well shift
    real = ss[:, None] * p                       # (m,3)
    pers = 1.0 - ss                              # (m,)
    w = torch.cat([real, pers[:, None]], dim=1)  # (m,4)
    sse = torch.einsum('wa,wab,wb->w', w, Gsub, w)
    data = sse.sum() / nsub.sum()
    reg = lam * (Wc ** 2).sum()
    if per_well_deshrink is not None:
        reg = reg + lam * (per_well_deshrink[1] ** 2).sum()
    return data + reg, w


def router_predict(b, Wc, s, Xz, per_well_deshrink=None):
    with torch.no_grad():
        z = b[None, :] + Xz @ Wc.T
        p = torch.softmax(z, dim=1)
        if per_well_deshrink is None:
            ss = s.expand(p.shape[0])
        else:
            bb, Wb = per_well_deshrink
            ss = s + (bb + Xz @ Wb)
        real = ss[:, None] * p
        pers = 1.0 - ss
        w = torch.cat([real, pers[:, None]], dim=1)
    return w.cpu().numpy()


def fit_router(tr_idx, lam, per_well=False, max_iter=400, seed=0):
    torch.manual_seed(seed)
    mu = X[tr_idx].mean(0); sd = X[tr_idx].std(0) + 1e-9
    Xz_all = torch.tensor((X - mu) / sd, device=DEV)
    Xtr = Xz_all[tr_idx]
    Gtr = Gt[tr_idx]; ntr = nt[tr_idx]
    # init b from global affine convex direction, s from de-shrink of wall
    b = torch.zeros(3, device=DEV, requires_grad=True)
    Wc = torch.zeros(3, P, device=DEV, requires_grad=True)
    s = torch.tensor(1.05, device=DEV, requires_grad=True)
    params = [b, Wc, s]
    pwd = None
    if per_well:
        bb = torch.zeros(1, device=DEV, requires_grad=True)
        Wb = torch.zeros(P, device=DEV, requires_grad=True)
        params += [bb, Wb]
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=max_iter, history_size=20,
                            line_search_fn='strong_wolfe', tolerance_grad=1e-10,
                            tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        pwd_local = (bb, Wb) if per_well else None
        loss, _ = router_loss(b, Wc, s, Gtr, ntr, Xtr, lam, pwd_local)
        loss.backward()
        return loss
    opt.step(closure)
    if per_well:
        pwd = (bb.detach(), Wb.detach())
    return dict(b=b.detach(), Wc=Wc.detach(), s=s.detach(), pwd=pwd, mu=mu, sd=sd)


def router_oof(lam, per_well=False):
    Wout = np.zeros((Wn, 4))
    for te in FOLDS:
        tr_idx = np.where(fold != te)[0]
        te_idx = np.where(fold == te)[0]
        mdl = fit_router(tr_idx, lam, per_well=per_well)
        Xz_te = torch.tensor((X[te_idx] - mdl['mu']) / mdl['sd'], device=DEV)
        Wout[te_idx] = router_predict(mdl['b'], mdl['Wc'], mdl['s'], Xz_te, mdl['pwd'])
    sse = sse_rows(Wout)
    return sse, Wout


# =====================================================================  (B) two-stage detector
def affine_train(idx):
    """closed-form-ish global affine on subset via lib194.affine_qp (Sum=1, box)."""
    import lib194 as L
    return L.affine_qp(G[idx].sum(axis=0))


def twostage_oof(score_key, collapse_q, robust_q, alpha, hard=False):
    """stage1: logistic collapse detector (label = train per-well affine RMSE high quantile).
       stage2: w=(1-g)w_global + g*w_robust ; g from detector prob (soft) or hard threshold."""
    from sklearn.linear_model import LogisticRegression
    import lib194 as L
    Wout = np.zeros((Wn, 4))
    gg = np.zeros(Wn)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        tr_idx = np.where(tr)[0]
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
        Xz = (X - mu) / sd
        wg = L.affine_qp(G[tr].sum(axis=0))       # global (== wall on this fold)
        # collapse label from TRAIN truth only
        diff_tr = np.sqrt(np.einsum('a,wab,b->w', wg, G[tr], wg) / np.maximum(n[tr], 1))
        thr = np.quantile(diff_tr, collapse_q)
        y = (diff_tr > thr).astype(int)
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(Xz[tr], y)
        # robust weight = train affine on the train wells the detector flags most (top robust_q by prob)
        prob_tr = clf.predict_proba(Xz[tr])[:, 1]
        rthr = np.quantile(prob_tr, robust_q)
        rob_mask = tr & (np.isin(np.arange(Wn), tr_idx[prob_tr >= rthr]))
        wr = L.affine_qp(G[rob_mask].sum(axis=0)) if rob_mask.sum() > 10 else wg
        # apply to holdout
        prob_te = clf.predict_proba(Xz[tem])[:, 1]
        if hard:
            g = (prob_te >= np.quantile(prob_tr, robust_q)).astype(float)
        else:
            g = np.clip(alpha * prob_te, 0.0, 1.0)
        r = np.where(tem)[0]
        w = (1 - g)[:, None] * wg[None, :] + g[:, None] * wr[None, :]
        Wout[r] = w; gg[r] = g
    sse = sse_rows(Wout)
    return sse, Wout, gg


# =====================================================================  run
def line(tag, sse, ref=SSE_GAFF_OOF):
    st = pooled(sse)
    print(f'  {tag:34s} ALL={st:.4f}  Δwall={st-pooled(ref):+.4f}  easyHarm={easy_harm(sse):+.3f}')
    return st


def main():
    print('=' * 92)
    print('a6_softroute — softmax arm-router + two-stage collapse detector (honest 5-fold OOF)')
    print(f'  wall raw OOF = {pooled(SSE_GAFF_OOF):.4f}   wall easy(<6ft) = {WALL_EASY:.4f}')
    print(f'  balanced(fixed) = {pooled(sse_rows(np.tile(W_BALANCED,(Wn,1)))):.4f}')
    print('=' * 92)

    results = {}

    print('\n[A] softmax router, global de-shrink  (lam: diffuse -> sharp)')
    lams = [1e4, 1e3, 3e2, 1e2, 3e1, 1e1, 3e0, 1e0, 3e-1, 1e-1, 3e-2, 1e-2, 1e-3, 1e-4]
    for lam in lams:
        sse, Wout = router_oof(lam, per_well=False)
        st = line(f'router lam={lam:.0e}', sse)
        results[('routerA', lam)] = (sse, Wout, st)

    print('\n[A2] softmax router, per-well de-shrink head')
    for lam in [1e3, 1e2, 1e1, 1e0, 1e-1, 1e-2, 1e-3]:
        sse, Wout = router_oof(lam, per_well=True)
        st = line(f'router-pw lam={lam:.0e}', sse)
        results[('routerA2', lam)] = (sse, Wout, st)

    print('\n[B] two-stage collapse detector  (collapse_q / robust_q / alpha)')
    for cq in [0.80, 0.90]:
        for rq in [0.80, 0.90]:
            for alpha in [0.3, 0.6, 1.0]:
                sse, Wout, gg = twostage_oof('spread3', cq, rq, alpha, hard=False)
                st = line(f'2stage cq{cq} rq{rq} a{alpha}', sse)
                results[('2stage', cq, rq, alpha)] = (sse, Wout, st)
    # hard-threshold variant
    for cq in [0.85, 0.90]:
        for rq in [0.85, 0.92]:
            sse, Wout, gg = twostage_oof('spread3', cq, rq, 1.0, hard=True)
            st = line(f'2stage-hard cq{cq} rq{rq}', sse)
            results[('2stage-hard', cq, rq)] = (sse, Wout, st)

    # ---- best candidates: thin-tail + projection ----
    print('\n' + '=' * 92)
    print('BEST candidates vs wall (thin-tail decomposition, easy_harm)')
    print('=' * 92)
    ranked = sorted(results.items(), key=lambda kv: kv[1][2])
    best_key, (best_sse, best_W, best_st) = ranked[0]
    for key, (sse, Wout, st) in ranked[:6]:
        tt = thintail(sse, SSE_GAFF_OOF)
        print(f'\n  {str(key):40s} rawCV={st:.4f}  Δwall={st-pooled(SSE_GAFF_OOF):+.4f}')
        print(f'      easyHarm={easy_harm(sse):+.3f}  top10={tt["top10"]}  top50={tt["top50"]}  '
              f'nimp={tt["nimp"]} nhurt={tt["nhurt"]} netgain={tt["gain"]:.0f}')

    # projection CV for the single best (only if it beats or ties wall)
    proj = None
    if best_st <= pooled(SSE_GAFF_OOF) + 1e-4:
        try:
            import lib194 as L
            D = L.load()
            proj, _ = L.project_cv(D, best_W)
            print(f'\n  BEST {best_key} +projection CV = {proj:.4f}  (wall+proj=7.9938)')
        except Exception as e:
            print('proj failed', e)

    mean_w = best_W.mean(0)
    tt = thintail(best_sse, SSE_GAFF_OOF)
    summary = dict(
        best_key=str(best_key), best_raw=best_st, wall=pooled(SSE_GAFF_OOF),
        beat=bool(best_st < pooled(SSE_GAFF_OOF) - 1e-4),
        beat_real=bool(best_st < 8.150),
        easy_harm=easy_harm(best_sse),
        top10=tt['top10'], mean_w=mean_w.tolist(), proj=proj,
    )
    print('\nSUMMARY_JSON ' + json.dumps(summary))
    np.savez(os.path.join(HERE, 'a6_softroute_out.npz'),
             best_sse=best_sse, best_W=best_W, wall_sse=SSE_GAFF_OOF)
    return summary


if __name__ == '__main__':
    main()
