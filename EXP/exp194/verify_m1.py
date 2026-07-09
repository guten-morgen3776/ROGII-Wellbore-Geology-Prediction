"""
exp194 — a5 M1(balanced-centered per-well rescue)の deploy 価値を厳密検証。

問い: M1 は exp178 balanced を honest CV で LB-safe(pf 高いまま)に改善するが、
その利得は「per-well 集中(高不一致井だけ wall へ寄せる)」由来か、それとも単に
「balanced→wall へ global に寄せた」だけか? 後者なら per-well の付加価値はゼロ。

→ 同じ mean-pf(=LB-safety 同等)の GLOBAL balanced↔wall 補間と M1 を突き合わせる。
   さらに thin-tail(top-N 集中)/ easy-harm / group-bootstrap で転移性を確認。
"""
import os, sys
import numpy as np
import lib194 as L

HERE = L.HERE
D = L.load()
G, n, wid, fold, grp, W = D['G'], D['n'], D['wid'], D['fold'], D['grp'], D['W']
FOLDS = sorted(set(fold.tolist()))
feats = D['feats']
W_BAL = L.W_BALANCED
Gsum = G.sum(0)


def sse_of(w):
    w = np.asarray(w, float)
    return np.einsum('a,wab,b->w', w, G, w) if w.ndim == 1 else np.einsum('wa,wab,wb->w', w, G, w)


def sse_rows(w, rows):
    return np.einsum('wa,wab,wb->w', w, G[rows], w)


def rmse(sse, m=None):
    return float(np.sqrt((sse if m is None else sse[m]).sum() / (n if m is None else n[m]).sum()))


# fold-wall (hgb-heavy global affine per fold)
Wall_fold = {te: L.affine_qp(G[fold != te].sum(0)) for te in FOLDS}
SSE_WALL = np.zeros(W); W_WALL_OOF = np.zeros((W, L.K))
for te in FOLDS:
    tem = fold == te
    W_WALL_OOF[tem] = Wall_fold[te]; SSE_WALL[tem] = sse_of(Wall_fold[te])[tem]
WALL = rmse(SSE_WALL)
SSE_BAL = sse_of(W_BAL)
BAL = rmse(SSE_BAL)

# difficulty strata (by fold-wall per-well RMSE)
diff_w = np.sqrt(SSE_WALL / np.maximum(n, 1))
EASY = diff_w < 6
easy_bal = rmse(SSE_BAL, EASY); easy_wall = rmse(SSE_WALL, EASY)


def diag(tag, sse, Wmat, ref_sse):
    """tag の honest OOF, mean weights, easy-harm(vs ref), top-N gain 集中, group-bootstrap。"""
    cv = rmse(sse); mw = Wmat.mean(0) if Wmat is not None else None
    dsse = ref_sse - sse                       # gain vs ref (>0 improve)
    tot = dsse.sum()
    o = np.argsort(dsse)[::-1]
    top = {k: (dsse[o[:k]].sum() / tot * 100 if tot > 0 else np.nan) for k in (5, 10, 50)}
    nhurt = int((dsse < -1e-6).sum()); nimp = int((dsse > 1e-6).sum())
    easy_h = rmse(sse, EASY) - rmse(ref_sse, EASY)
    # group bootstrap (typewell groups ~ LB spatial draw), 30% groups
    ug = np.unique(grp); rng = np.random.default_rng(0)
    dd = np.empty(4000)
    for i in range(4000):
        gs = rng.choice(ug, max(1, int(len(ug) * 0.30)), replace=True)
        m = np.isin(grp, gs)
        dd[i] = rmse(sse, m) - rmse(ref_sse, m)
    pimp = float((dd < 0).mean())
    mws = '' if mw is None else 'meanW=[' + ','.join(f'{x:.3f}' for x in mw) + '] '
    print(f'  {tag:34s} raw={cv:.4f} Δref={cv-rmse(ref_sse):+.4f} {mws}easyH={easy_h:+.3f} '
          f'top5/10/50={top[5]:.0f}/{top[10]:.0f}/{top[50]:.0f}% hurt={nhurt} P(imp|grp)={pimp*100:.0f}%')
    return cv


# ---------------------------------------------------------------- M1 honest (nested α/τ)
def m1_oof(score_name, alpha, tau):
    oof = np.zeros(W); Wout = np.zeros((W, L.K))
    sc = feats[score_name]
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        wr = Wall_fold[te]
        mu, sd = sc[tr].mean(), sc[tr].std() + 1e-9
        z = (sc - mu) / sd
        g = np.clip(alpha * (z - tau), 0.0, 1.0)
        r = np.where(tem)[0]
        w = (1 - g[r])[:, None] * W_BAL[None, :] + g[r][:, None] * wr[None, :]
        Wout[tem] = w; oof[tem] = sse_rows(w, r)
    return oof, Wout


def m1_nested():
    """inner typewell CV で (score, α, τ) を選ぶ honest M1。"""
    grid = [(s, a, t) for s in ['spread3', 'dis_pf_hgb', 'dis_pf_cnn']
            for a in [0.1, 0.2, 0.3, 0.5, 0.8] for t in [0.5, 1.0, 1.5]]
    oof = np.zeros(W); Wout = np.zeros((W, L.K)); chosen = []
    for te in FOLDS:
        tr_folds = [f for f in FOLDS if f != te]
        best = (1e9, None)
        for (s, a, t) in grid:
            # inner OOF over tr_folds
            in_sse = 0.0; in_n = 0
            for vf in tr_folds:
                inner_tr = np.isin(fold, [f for f in tr_folds if f != vf])
                wr = L.affine_qp(G[inner_tr].sum(0))
                sc = feats[s]; mu, sd = sc[inner_tr].mean(), sc[inner_tr].std() + 1e-9
                vm = fold == vf; r = np.where(vm)[0]
                z = (sc - mu) / sd; g = np.clip(a * (z - t), 0, 1)
                w = (1 - g[r])[:, None] * W_BAL[None, :] + g[r][:, None] * wr[None, :]
                in_sse += sse_rows(w, r).sum(); in_n += n[vm].sum()
            v = np.sqrt(in_sse / in_n)
            if v < best[0]:
                best = (v, (s, a, t))
        s, a, t = best[1]; chosen.append(best[1])
        # apply to outer holdout with train=all tr_folds
        tr = fold != te; tem = fold == te
        wr = Wall_fold[te]; sc = feats[s]; mu, sd = sc[tr].mean(), sc[tr].std() + 1e-9
        r = np.where(tem)[0]; z = (sc - mu) / sd; g = np.clip(a * (z - t), 0, 1)
        w = (1 - g[r])[:, None] * W_BAL[None, :] + g[r][:, None] * wr[None, :]
        Wout[tem] = w; oof[tem] = sse_rows(w, r)
    return oof, Wout, chosen


# ---------------------------------------------------------------- global balanced↔wall 補間
def global_interp(beta):
    """(1-β)balanced + β*fold-wall を全井一律に適用(per-well 集中なし)= 公正な baseline。"""
    oof = np.zeros(W); Wout = np.zeros((W, L.K))
    for te in FOLDS:
        tem = fold == te; r = np.where(tem)[0]
        w = (1 - beta) * W_BAL + beta * Wall_fold[te]
        Wout[tem] = w; oof[tem] = sse_rows(np.tile(w, (len(r), 1)), r)
    return oof, Wout


def main():
    print('=' * 108)
    print(f'a5 M1 検証 — balanced={BAL:.4f}  wall={WALL:.4f}  (easy: bal={easy_bal:.3f} wall={easy_wall:.3f})')
    print('=' * 108)

    print('\n[基準] vs balanced を ref にした転移診断')
    diag('balanced (ref)', SSE_BAL, np.tile(W_BAL, (W, 1)), SSE_BAL)
    diag('wall (hgb-heavy, CV最適)', SSE_WALL, W_WALL_OOF, SSE_BAL)

    print('\n[M1] balanced-centered per-well rescue')
    oof_m1, W_m1, chosen = m1_nested()
    print(f'    nested-selected (score,α,τ) per fold: {chosen}')
    cv_m1 = diag('M1 honest nested', oof_m1, W_m1, SSE_BAL)
    mean_pf_m1 = W_m1[:, 0].mean()

    print(f'\n[公正比較] M1 と同じ mean-pf(={mean_pf_m1:.3f})の GLOBAL balanced↔wall 補間')
    # find beta s.t. mean pf of interp == mean_pf_m1.  pf_interp = (1-β)*0.374 + β*mean(wall pf)
    wall_pf = W_WALL_OOF[:, 0].mean()
    beta_match = (W_BAL[0] - mean_pf_m1) / (W_BAL[0] - wall_pf)
    beta_match = float(np.clip(beta_match, 0, 1))
    oof_gi, W_gi = global_interp(beta_match)
    diag(f'GLOBAL interp β={beta_match:.3f}', oof_gi, W_gi, SSE_BAL)

    # sweep global interp for reference
    print('\n[参考] GLOBAL balanced↔wall 補間スイープ(per-well 集中なし)')
    for b in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        oof_b, W_b = global_interp(b)
        print(f'    β={b:.2f}  raw={rmse(oof_b):.4f}  mean_pf={W_b[:,0].mean():.3f}')

    print('\n[projection 実測 CV]')
    for tag, Wm in [('balanced', np.tile(W_BAL, (W, 1))), ('wall', W_WALL_OOF),
                    ('M1 nested', W_m1), (f'GLOBAL interp β={beta_match:.3f}', W_gi)]:
        cv, _ = L.project_cv(D, Wm)
        print(f'    {tag:28s} projCV={cv:.4f}')

    print('\n[判定] M1 の per-well 付加価値 = M1 − (同 mean-pf の GLOBAL 補間):')
    print(f'    raw: M1 {rmse(oof_m1):.4f} vs GLOBAL {rmse(oof_gi):.4f}  → per-well 寄与 {rmse(oof_m1)-rmse(oof_gi):+.4f}')

    # deploy frontier: global balanced<->wall interp の (mean_pf, raw, proj) を保存(図用)
    betas = np.linspace(0, 1, 11)
    fr_pf, fr_raw, fr_proj = [], [], []
    for b in betas:
        oof_b, W_b = global_interp(b)
        cvp, _ = L.project_cv(D, W_b)
        fr_pf.append(float(W_b[:, 0].mean())); fr_raw.append(rmse(oof_b)); fr_proj.append(cvp)
    cv_m1_proj, _ = L.project_cv(D, W_m1)

    np.savez(os.path.join(HERE, 'verify_m1.npz'),
             SSE_BAL=SSE_BAL, SSE_WALL=SSE_WALL, oof_m1=oof_m1, W_m1=W_m1,
             oof_gi=oof_gi, W_gi=W_gi, beta_match=beta_match, mean_pf_m1=mean_pf_m1,
             m1_raw=rmse(oof_m1), m1_proj=cv_m1_proj, m1_pf=mean_pf_m1,
             bal_pf=float(W_BAL[0]), bal_proj=8.0779, wall_pf=float(W_WALL_OOF[:, 0].mean()), wall_proj=7.9938,
             fr_pf=np.array(fr_pf), fr_raw=np.array(fr_raw), fr_proj=np.array(fr_proj))
    print('\nsaved verify_m1.npz')


if __name__ == '__main__':
    main()
