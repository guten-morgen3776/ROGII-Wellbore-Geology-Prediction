"""
exp213 — ブレンド戦略の網羅探索(simple / hierarchical multi-stage / per-well gated)。

blend213.context() の 5アーム per-well 残差 Gram を使い、全て leak-free(真値相殺)で:
  (1) global affine 最適(box 制約, subset ごと)= honest CV 天井
  (2) hierarchical 多段階((A+B)+C): decorr-block(pf⊕warp)/ batch-block(hgb⊕cnn)を作って outer 合成
  (3) per-well 崩壊ゲート rescue(anchor=global blend, 高不一致井のみ safe arm へ, fold-OOF 正規化)
を評価し、honest CV + anchored-corr pub/priv LB + bootstrap 転移(P(改善)/CI/p95)を出す。

方針(memory): per-well "学習" 重みは NO-GO(exp194 unlearnable nugget)。使うのは
  fixed-rule な崩壊ゲート(exp168/exp211 の narrow rescue, thin-tail 回避に diffuse 維持)。

  EXP/exp008/.venv/bin/python EXP/exp213/strategies213.py --pf exp211
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend213 as B
BL = B.BL
CAL = B.CAL
ARM = B.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}
NA = len(ARM)


# --------------------------------------------------------------------- per-well features (leak-free)
def well_dis(G, n, a, b):
    """アーム a,b の per-well RMS 不一致(leak-free)。a,b は index or affine 重み(NA,)。"""
    if np.isscalar(a):
        va = np.zeros(NA); va[a] = 1.0
    else:
        va = np.asarray(a, float)
    if np.isscalar(b):
        vb = np.zeros(NA); vb[b] = 1.0
    else:
        vb = np.asarray(b, float)
    d = va - vb
    D = np.einsum('a,wab,b->w', d, G, d)
    return np.sqrt(np.maximum(D, 0) / np.maximum(n, 1))


def well_sse(G, W):
    if W.ndim == 1:
        return np.einsum('a,wab,b->w', W, G, W)
    return np.einsum('wa,wab,wb->w', W, G, W)


def pooled(G, n, W):
    return float(np.sqrt(max(well_sse(G, W).sum(), 0.0) / n.sum()))


# --------------------------------------------------------------------- (1) global affine optimum
def affine_box(G, n, subset, lo=None, hi=None, ridge=1e-6):
    """subset(arm 名) の box 制約付き affine 最適(Σw=1)。他 arm 重み 0。返り (NA,)。"""
    from scipy.optimize import minimize
    idx = [IDX[a] for a in subset]
    Gs = G[:, idx][:, :, idx].sum(axis=0)
    k = len(idx)
    Gr = Gs + ridge * np.trace(Gs) / k * np.eye(k)
    one = np.ones(k)
    w_free = np.linalg.solve(Gr, one); w_free /= one @ w_free
    if lo is None and hi is None:
        wk = w_free
    else:
        lob = -1e9 if lo is None else lo
        hib = 1e9 if hi is None else hi
        cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(k)}]
        bnds = [(lob, hib)] * k
        starts = [np.clip(w_free, lob, hib), np.full(k, 1.0 / k)]
        cand = []
        for w0 in starts:
            if abs(w0.sum()) < 1e-9:
                continue
            w0 = w0 / w0.sum()
            try:
                r = minimize(lambda w: float(w @ Gs @ w), w0, jac=lambda w: 2 * Gs @ w,
                             bounds=bnds, constraints=cons, method='SLSQP',
                             options={'maxiter': 500, 'ftol': 1e-12})
                if lob - 1e-6 <= r.x.min() and r.x.max() <= hib + 1e-6:
                    cand.append(r.x)
            except Exception:
                pass
        wk = min(cand, key=lambda w: float(w @ Gs @ w)) if cand else w_free
    w = np.zeros(NA)
    for c, i in enumerate(idx):
        w[i] = wk[c]
    return w


# --------------------------------------------------------------------- (3) per-well collapse gate
def make_folds(wid, geom_wid=None, kind='group', seed=0, K=5):
    """well / group fold(group = typewell_group, exp019 cache_well_stats)。"""
    W = len(wid)
    if kind == 'well':
        rng = np.random.default_rng(seed)
        perm = rng.permutation(W)
        f = np.zeros(W, np.int64)
        for i in range(W):
            f[perm[i]] = i % K
        return f
    # group
    import glob
    root = os.path.abspath(os.path.join(HERE, '..', '..'))
    gp = os.path.join(root, 'EXP', 'exp019', 'cache_well_stats.csv')
    grp = pd.read_csv(gp)[['wid', 'typewell_group']]
    grp['wid'] = grp['wid'].astype(str)
    gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    g = np.array([gmap.get(w, -1) for w in wid])
    groups = sorted(set(int(x) for x in g))
    gfold = {gg: i % K for i, gg in enumerate(groups)}
    return np.array([gfold[int(x)] for x in g], np.int64)


def gated_rescue_oof(G, n, sig, anchor_w, rescue_w, alpha, tau, folds):
    """anchor + 崩壊ゲート rescue の OOF pooled(exp169/exp211 rescue_oof と同一手順)。
    anchor_w/rescue_w: (NA,) 共通。返り (pooled, sse(W,), g(W,))。fold ごとに sig の μ,σ を train で推定。"""
    W = len(n)
    sse = np.zeros(W); gall = np.zeros(W)
    for te in sorted(set(folds.tolist())):
        tr = folds != te; teM = folds == te
        mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd
        g = np.clip(alpha * (z - tau), 0.0, 1.0)
        Wm = (1 - g)[:, None] * anchor_w[None, :] + g[:, None] * rescue_w[None, :]
        sse[teM] = well_sse(G[teM], Wm); gall[teM] = g
    return float(np.sqrt(sse.sum() / n.sum())), sse, gall


# --------------------------------------------------------------------- bootstrap transfer
def boot_transfer(sse_new, sse_ref, n, group=None, B=3000, seed=0):
    rng = np.random.default_rng(seed)
    W = len(n)
    if group is None:
        pool = [np.array([i]) for i in range(W)]
    else:
        gv = np.asarray(group)
        pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]
    U = len(pool)
    d = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, U, U)
        s = np.concatenate([pool[p] for p in pick])
        nn = n[s].sum()
        d[b] = np.sqrt(sse_new[s].sum() / nn) - np.sqrt(sse_ref[s].sum() / nn)
    return dict(mean=float(d.mean()), p_improve=float((d < 0).mean()),
                p95=float(np.percentile(d, 95)), p05=float(np.percentile(d, 5)),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


# =====================================================================================
def run(pf_source='exp211'):
    ctx = B.context(pf_source)
    G, n, wid = ctx['G'], ctx['n'], ctx['wid']
    rho, mpub, mpriv = ctx['rho'], ctx['mpub'], ctx['mpriv']
    group = make_folds(wid, kind='group')   # used both for group-fold and group-bootstrap

    def full(w, name):
        e = B.eval_w(ctx, w, project=True)
        return dict(name=name, cv_raw=e['cv_raw'], cv_proj=e['cv_proj'],
                    pub=e['pub_proj'], priv=e['priv_proj'], w=list(np.round(w, 4)))

    print(f'=== exp213 strategies (pf={pf_source}) ===')
    print('flat check:', round(B.rmse(ctx['A']['arms']['pers'], ctx['A']['target']), 4), '(15.9099)')

    rows = []
    # ---- baseline: exp209 dropin (warp=0) ----
    w_base = np.array([0.374, 0.418, 0.308, 0.0, -0.10])
    rows.append(full(w_base, 'exp209_dropin(warp0)'))
    sse_base = well_sse(G, w_base)

    # ---- (1a) unconstrained affine over 5 arms ----
    w_free = affine_box(G, n, ARM, lo=None, hi=None)
    rows.append(full(w_free, 'affine_free_5arm'))
    # ---- (1b) box affine (convex-ish: pers in [-0.3,0], others in [-0.1, 0.9]) ----
    w_box = affine_box(G, n, ['pf', 'hgb', 'cnn', 'warp'], lo=0.0, hi=0.9)
    # append pers shrink search on top of the convex 4-arm optimum
    best = None
    for pe in np.arange(0.0, -0.301, -0.02):
        # renormalize convex 4-arm part to (1-pe), pers = pe
        conv = np.array([w_box[IDX[a]] for a in ['pf', 'hgb', 'cnn', 'warp']])
        conv = conv / conv.sum() * (1 - pe)
        wv = np.zeros(NA)
        for a, c in zip(['pf', 'hgb', 'cnn', 'warp'], conv):
            wv[IDX[a]] = c
        wv[IDX['pers']] = pe
        cr = BL.cv_of(G, n, wv)[0]
        if best is None or cr < best[0]:
            best = (cr, wv)
    rows.append(full(best[1], 'box_convex4+persShrink'))

    # ---- (2) hierarchical multi-stage ----
    # block1 = decorr(pf⊕warp): tail-sensitive 2手法を先に脱相関。block2 = batch(hgb⊕cnn)。
    # outer = grid over (block1 内 r, block2 内 s, outer 3値 pf-block/batch-block + pers shrink)
    hres = []
    for r in np.arange(0.0, 1.01, 0.1):            # warp share in tail block
        b1 = np.zeros(NA); b1[IDX['pf']] = 1 - r; b1[IDX['warp']] = r
        for s in np.arange(0.0, 1.01, 0.1):        # cnn share in batch block
            b2 = np.zeros(NA); b2[IDX['hgb']] = 1 - s; b2[IDX['cnn']] = s
            for pe in [0.0, -0.05, -0.10, -0.15]:
                for u in np.arange(0.0, 1.01, 0.1):  # tail-block weight in outer
                    w = (1 - pe) * (u * b1 + (1 - u) * b2)
                    w[IDX['pers']] = pe
                    cr = BL.cv_of(G, n, w)[0]
                    hres.append((cr, r, s, u, pe, w))
    hres.sort(key=lambda x: x[0])
    cr, r, s, u, pe, w = hres[0]
    rows.append(full(w, f'hier_tail(pf,warp;r={r:.1f})+batch(hgb,cnn;s={s:.1f})+outer(u={u:.1f},pe{pe:+.2f})'))

    # ---- (3) per-well collapse-gated rescue ----
    # anchor = box_convex4+persShrink(頑健な global). rescue = より安全な arm へ(高不一致井のみ)。
    anchor = best[1]
    sse_anchor = well_sse(G, anchor)
    # 崩壊信号候補(leak-free): アーム間不一致
    signals = {
        'dis_pf_hgb': well_dis(G, n, IDX['pf'], IDX['hgb']),      # tail vs batch collapse
        'dis_pf_warp': well_dis(G, n, IDX['pf'], IDX['warp']),    # 2手法 tail 内不一致
        'dis_warp_hgb': well_dis(G, n, IDX['warp'], IDX['hgb']),
        'dis_anchor_pers': well_dis(G, n, anchor, IDX['pers']),   # 動き量(anchor が pers から離れる)
    }
    rescues = {
        'hgb': np.eye(NA)[IDX['hgb']],
        'cnn': np.eye(NA)[IDX['cnn']],
        'pers': np.eye(NA)[IDX['pers']],
        'hgbcnn': (np.eye(NA)[IDX['hgb']] + np.eye(NA)[IDX['cnn']]) / 2,
    }
    gate_rows = []
    for sname, sig in signals.items():
        for rname, rw in rescues.items():
            for alpha in [0.10, 0.15, 0.25]:
                for tau in [1.0, 1.5, 2.0]:
                    p, sse_g, g = gated_rescue_oof(G, n, sig, anchor, rw, alpha, tau, group)
                    n_fire = int((g > 0).sum())
                    gate_rows.append(dict(sig=sname, rescue=rname, alpha=alpha, tau=tau,
                                          pooled=p, n_fire=n_fire, sse=sse_g))
    gdf = pd.DataFrame(gate_rows).sort_values('pooled')
    anchor_pooled = pooled(G, n, anchor)
    print(f'\n=== gate: anchor(box_convex4) pooled(raw)={anchor_pooled:.4f} ===')
    print(gdf[['sig', 'rescue', 'alpha', 'tau', 'pooled', 'n_fire']].head(8).to_string(index=False))
    gbest = gdf.iloc[0]
    # gated winner を projection 込みで(per-well weight を組んで eval)
    sig = signals[gbest['sig']]
    _, _, g = gated_rescue_oof(G, n, sig, anchor, rescues[gbest['rescue']],
                               gbest['alpha'], gbest['tau'], group)
    Wpw = (1 - g)[:, None] * anchor[None, :] + g[:, None] * rescues[gbest['rescue']][None, :]
    # projection を per-well 重みで厳密に評価(eval_perwell)。anchor_proj も同じ経路で。
    gate_proj = B.eval_perwell(ctx, Wpw, project=True)
    anchor_proj = B.eval_perwell(ctx, np.tile(anchor, (len(n), 1)), project=True)
    print(f'  gate projected: anchor={anchor_proj:.4f} -> gated={gate_proj:.4f} (Δ{gate_proj-anchor_proj:+.4f})')
    rows.append(dict(name=f"gated[{gbest['sig']}->{gbest['rescue']},a{gbest['alpha']},t{gbest['tau']},fire{int(gbest['n_fire'])}]",
                     cv_raw=gbest['pooled'], cv_proj=gate_proj,
                     pub=np.nan, priv=np.nan, w='per-well'))

    # ---- bootstrap transfer of the best flat blend vs exp209_dropin ----
    print('\n=== 主要候補(projection 込み)===')
    rdf = pd.DataFrame(rows)
    print(rdf[['name', 'cv_raw', 'cv_proj', 'pub', 'priv']].to_string(index=False))

    # bootstrap: box_convex4 vs exp209_dropin
    sse_cand = well_sse(G, best[1])
    bt_w = boot_transfer(sse_cand, sse_base, n, group=None)
    bt_g = boot_transfer(sse_cand, sse_base, n, group=group)
    print(f'\n=== bootstrap: box_convex4 vs exp209_dropin(warp0) ===')
    print(f'  well-iid : Δ={bt_w["mean"]:+.4f}  P(改善)={bt_w["p_improve"]:.3f}  CI[{bt_w["ci"][0]:+.3f},{bt_w["ci"][1]:+.3f}]  p95={bt_w["p95"]:+.3f}')
    print(f'  group    : Δ={bt_g["mean"]:+.4f}  P(改善)={bt_g["p_improve"]:.3f}  CI[{bt_g["ci"][0]:+.3f},{bt_g["ci"][1]:+.3f}]  p95={bt_g["p95"]:+.3f}')

    rdf.to_csv(os.path.join(HERE, f'strategies_{pf_source}.csv'), index=False)
    gdf.drop(columns=['sse']).to_csv(os.path.join(HERE, f'gates_{pf_source}.csv'), index=False)
    print(f'\nsaved strategies_{pf_source}.csv / gates_{pf_source}.csv')
    return ctx, rdf, gdf


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pf', choices=['exp211', 'exp169c'], default='exp211')
    ap.parse_args()
    run(ap.parse_args().pf)
