"""
a4_confweight — confidence-weighted inverse-disagreement per-well blend.

Idea: per well, weight each arm by a LEAK-FREE proxy of its LOCAL reliability.
Leak-free signal = pairwise RMS disagreements dis_ab (truth cancels).
  total disagreement of arm a: d_a = sum_b dis_ab  (a far from both others = local outlier).
Within-well the locally-outlier arm tends to be the WORSE arm (spearman +0.27, measured),
so downweight it relative to the global-affine center.

All schemes reduce to the global-affine WALL at their zero-tilt setting, so any honest OOF
gain over 8.1551 is a genuine refutation; any loss is an honest NO-GO with numbers.

Honest nested typewell 5-fold OOF:
  for te: fit global affine w_g on fold!=te; standardize disagreements on train;
          choose tilt strength / temperature / de-shrink on TRAIN pooled SSE only;
          apply to fold==te. Score pooled RMSE via wᵀG_well w.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L

D = L.load()
G, n, wid, fold, W, K = D['G'], D['n'], D['wid'], D['fold'], D['W'], L.K
FOLDS = sorted(set(fold.tolist()))
f = D['feats']

# leak-free per-arm total disagreement (higher = local outlier)
dph, dpc, dhc = f['dis_pf_hgb'], f['dis_pf_cnn'], f['dis_hgb_cnn']
DIS = np.column_stack([dph + dpc, dph + dhc, dpc + dhc])   # (W,3) pf,hgb,cnn
SPREAD = f['spread3']

WALL = 8.155054274467581


def sse_rows(w, rows):
    return np.einsum('wa,wab,wb->w', w, G[rows], w)


def rmse(sse):
    return float(np.sqrt(sse.sum() / n.sum()))


def pooled_train(w_all, tr):
    return float(np.sqrt(np.einsum('wa,wab,wb->w', w_all[tr], G[tr], w_all[tr]).sum() / n[tr].sum()))


# ---------------------------------------------------------------- weight builders
def w_additive_tilt(g4, disz, gamma):
    """g4 (4,) global affine center. disz (W,3) standardized disagreements (train stats).
    tilt = -(disz - rowmean) over real arms, sum-zero -> preserves Σw=1 & de-shrink.
    w_a = g_a + gamma * tilt_a. gamma=0 -> WALL."""
    t = -(disz - disz.mean(1, keepdims=True))            # (W,3) downweight high-disagreement arm
    w = np.tile(g4, (disz.shape[0], 1)).astype(float)
    w[:, :3] += gamma * t
    return w


def w_softmax_anchor(g4, disz, gamma, s):
    """anchored softmax: u_a ∝ g_real_a * exp(-gamma * disz_a); real = s*u (convex u), pers=1-s.
    gamma=0 & s=sum(g_real) -> reproduces global affine direction with its de-shrink."""
    gr = np.clip(g4[:3], 1e-6, None)
    logits = np.log(gr)[None, :] - gamma * disz           # (W,3)
    logits -= logits.max(1, keepdims=True)
    u = np.exp(logits); u /= u.sum(1, keepdims=True)      # convex
    w = np.zeros((disz.shape[0], 4))
    w[:, :3] = s * u
    w[:, 3] = 1.0 - s
    return w


def w_invvar(disz_raw, s, p):
    """pure symmetric inverse-disagreement (no global prior): u_a ∝ 1/(d_a^p). real=s*u."""
    inv = 1.0 / np.power(disz_raw, p)
    u = inv / inv.sum(1, keepdims=True)
    w = np.zeros((disz_raw.shape[0], 4))
    w[:, :3] = s * u
    w[:, 3] = 1.0 - s
    return w


def w_softmax_sym(dz, T, s):
    """pure symmetric softmax over -disagreement/T. real=s*u."""
    logits = -dz / T
    logits -= logits.max(1, keepdims=True)
    u = np.exp(logits); u /= u.sum(1, keepdims=True)
    w = np.zeros((dz.shape[0], 4))
    w[:, :3] = s * u
    w[:, 3] = 1.0 - s
    return w


# ---------------------------------------------------------------- honest OOF drivers
def oof_additive(gammas):
    """fit gamma on train pooled SSE (grid incl 0), apply holdout."""
    oof = np.zeros(W); Wout = np.zeros((W, 4)); chosen = {}
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        g4 = L.affine_qp(G[tr].sum(0))
        mu, sd = DIS[tr].mean(0), DIS[tr].std(0) + 1e-9
        disz = (DIS - mu) / sd
        best_g, best_s = 0.0, np.inf
        for gg in gammas:
            w = w_additive_tilt(g4, disz, gg)
            s = pooled_train(w, tr)
            if s < best_s:
                best_s, best_g = s, gg
        chosen[te] = best_g
        w = w_additive_tilt(g4, disz, best_g)
        Wout[tem] = w[tem]
        oof[tem] = sse_rows(w[tem], np.where(tem)[0])
    return oof, Wout, chosen


def oof_softmax_anchor(gammas, ss):
    oof = np.zeros(W); Wout = np.zeros((W, 4)); chosen = {}
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        g4 = L.affine_qp(G[tr].sum(0))
        mu, sd = DIS[tr].mean(0), DIS[tr].std(0) + 1e-9
        disz = (DIS - mu) / sd
        best = (0.0, float(g4[:3].sum()), np.inf)
        for gg in gammas:
            for s in ss:
                w = w_softmax_anchor(g4, disz, gg, s)
                sc = pooled_train(w, tr)
                if sc < best[2]:
                    best = (gg, s, sc)
        chosen[te] = best[:2]
        w = w_softmax_anchor(g4, disz, best[0], best[1])
        Wout[tem] = w[tem]
        oof[tem] = sse_rows(w[tem], np.where(tem)[0])
    return oof, Wout, chosen


def oof_sym(kind, params, ss):
    oof = np.zeros(W); Wout = np.zeros((W, 4)); chosen = {}
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        best = (None, None, np.inf)
        for pr in params:
            for s in ss:
                if kind == 'invvar':
                    w = w_invvar(DIS, s, pr)
                else:
                    w = w_softmax_sym(DIS, pr, s)
                sc = pooled_train(w, tr)
                if sc < best[2]:
                    best = (pr, s, sc)
        chosen[te] = best[:2]
        if kind == 'invvar':
            w = w_invvar(DIS, best[1], best[0])
        else:
            w = w_softmax_sym(DIS, best[0], best[1])
        Wout[tem] = w[tem]
        oof[tem] = sse_rows(w[tem], np.where(tem)[0])
    return oof, Wout, chosen


def easy_harm(sse):
    """easy-well (<6ft, by wall per-well rmse) OOF RMSE vs wall's 4.035 reference."""
    d = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
    sse_wall = d['SSE_GAFF_OOF']
    dw = np.sqrt(sse_wall / np.maximum(n, 1))
    m = dw < 6
    return float(np.sqrt(sse[m].sum() / n[m].sum()))


def thintail(sse, sse_ref):
    ds = sse_ref - sse
    tot = ds.sum()
    if tot <= 0:
        return dict(top10=np.nan, nimp=int((ds > 0).sum()), nhurt=int((ds < 0).sum()))
    o = np.argsort(ds)[::-1]
    return dict(top10=float(ds[o[:10]].sum() / tot * 100),
                nimp=int((ds > 1e-6).sum()), nhurt=int((ds < -1e-6).sum()))


def main():
    d = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
    SSE_WALL = d['SSE_GAFF_OOF']
    W_GAFF_OOF = d['W_GAFF_OOF']
    print('=' * 90)
    print(f'a4_confweight  honest typewell 5-fold OOF   WALL raw = {WALL:.4f}')
    print('=' * 90)
    print(f'  wall easy(<6ft) = {easy_harm(SSE_WALL):.4f}')

    results = {}

    oof, Wout, ch = oof_additive([0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8])
    print(f'\n[additive tangent tilt]   OOF raw = {rmse(oof):.4f}   Δwall = {rmse(oof)-WALL:+.4f}')
    print(f'    chosen gamma per fold = {ch}   easyHarm = {easy_harm(oof)-easy_harm(SSE_WALL):+.3f}')
    results['additive'] = (oof, Wout)

    oof, Wout, ch = oof_softmax_anchor([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2],
                                       [1.0, 1.05, 1.096, 1.15])
    print(f'\n[anchored softmax]        OOF raw = {rmse(oof):.4f}   Δwall = {rmse(oof)-WALL:+.4f}')
    print(f'    chosen (gamma,s) per fold = {ch}   easyHarm = {easy_harm(oof)-easy_harm(SSE_WALL):+.3f}')
    results['anchor_softmax'] = (oof, Wout)

    oof, Wout, ch = oof_sym('invvar', [0.5, 1.0, 1.5, 2.0, 3.0], [0.95, 1.0, 1.05, 1.096])
    print(f'\n[pure inverse-disagr]     OOF raw = {rmse(oof):.4f}   Δwall = {rmse(oof)-WALL:+.4f}')
    print(f'    chosen (p,s) per fold = {ch}')
    results['invvar'] = (oof, Wout)

    oof, Wout, ch = oof_sym('softmax', [2.0, 4.0, 6.0, 10.0, 20.0], [0.95, 1.0, 1.05, 1.096])
    print(f'\n[pure symmetric softmax]  OOF raw = {rmse(oof):.4f}   Δwall = {rmse(oof)-WALL:+.4f}')
    print(f'    chosen (T,s) per fold = {ch}')
    results['sym_softmax'] = (oof, Wout)

    # ---- best vs wall: thin-tail + projection ----
    print('\n' + '=' * 90)
    print('best confidence scheme vs wall (thin-tail + projection)')
    print('=' * 90)
    best_name = min(results, key=lambda k: rmse(results[k][0]))
    oof, Wout = results[best_name]
    tt = thintail(oof, SSE_WALL)
    print(f'  best = {best_name}  rawCV={rmse(oof):.4f}  Δwall={rmse(oof)-WALL:+.4f}')
    print(f'  vs wall: improved wells={tt["nimp"]}  hurt wells={tt["nhurt"]}  top10 share={tt.get("top10",float("nan")):.0f}%')
    print(f'  mean per-well weights (best) = {Wout.mean(0).round(3)}')
    print(f'  mean wall weights            = {W_GAFF_OOF.mean(0).round(3)}')
    if rmse(oof) < WALL - 0.003:
        cvp, _ = L.project_cv(D, Wout)
        cvw, _ = L.project_cv(D, W_GAFF_OOF)
        print(f'  +projection: best={cvp:.4f}  wall={cvw:.4f}  (wall proj target 7.9938)')
    else:
        print('  (does not beat wall by real margin -> projection skipped; reporting honest NO-GO)')

    np.savez(os.path.join(HERE, 'a4_confweight_out.npz'),
             **{f'oof_{k}': v[0] for k, v in results.items()},
             **{f'W_{k}': v[1] for k, v in results.items()},
             wall_raw=WALL, best_name=best_name)
    print('\nsaved a4_confweight_out.npz')
    return results


if __name__ == '__main__':
    main()
