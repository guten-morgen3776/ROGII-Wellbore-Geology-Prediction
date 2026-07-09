"""
exp194 Phase 2 — leak-free per-well ブレンド gate/ML の nested typewell 5-fold OOF 評価。

土台の問い(ユーザ): exp178 balanced(global 固定 3アーム+pers)を well ごとに最適 blend すれば
より良くなるはず。gate / ridge / ML で per-well 重みを定める。

全モデルは:
  - 特徴が leak-free(arm 不一致 dis_ab, spread, 幾何)= 真値非依存。
  - パラメータは train fold のみで fit → holdout に適用(nested OOF)= honest。
  - honest 773 pooled CV は wᵀG_well w(Gram, PF/CNN 再実行ゼロ)。

比較する global baseline:
  - exp178 balanced(LB 操作点, pf寄せ)raw 8.2575
  - global optimal affine(CV最適, hgb寄せ)5-fold OOF raw 8.1551 ← per-well が超えるべき壁

モデル:
  R) ridge honest-objective per-well: w_i = w_g + D·(M x_i)。honest SSE を直接最小化 + λ‖M‖²。
     λ が diffuse↔sharp(thin-tail)ノブ。exp124 の教訓「gate は diffuse に保て」を λ で制御。
  G) rescue gate(exp168 式): w=(1-g)w_g + g·w_rescue, g=clip(α(z-τ))。no-harm frontier で α 選択。
  B) binned: 不一致 score で bin, bin ごとに train-fit 最適 blend(非パラメトリック)。
  H) diffuse GBDT stacker(depth3/leaf, exp041 式): 参考。thin-tail 注意。

出力: 各モデル OOF raw CV / 層別(easy no-harm)/ thin-tail bootstrap / +projection 実測。
"""
import os, sys
import numpy as np
import pandas as pd
import lib194 as L

D = L.load()
G, n, wid, fold, W, N = D['G'], D['n'], D['wid'], D['fold'], D['W'], D['Ntot']
FOLDS = sorted(set(fold.tolist()))
feats = D['feats']

# gate 入力特徴(leak-free のみ)
FEAT_KEYS = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
             'n_eval', 'md_span', 'absdz_mean', 'dz_std']
Xraw = np.column_stack([feats[k] for k in FEAT_KEYS])          # (W, p)

# 難易度軸 = global affine の per-well RMSE(層別・no-harm 用ラベル。truth 由来=評価のみ)
Gsum = G.sum(axis=0)
W_GAFF = L.affine_qp(Gsum)
diff_w = np.sqrt(np.einsum('a,wab,b->w', W_GAFF, G, W_GAFF) / np.maximum(n, 1))


def sse_of(w):
    w = np.asarray(w, float)
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)


def rmse(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / n.sum()))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))


# 難易度 5 層(global affine per-well RMSE)
BANDS = [('easy<6', diff_w < 6), ('6-9', (diff_w >= 6) & (diff_w < 9)),
         ('9-14', (diff_w >= 9) & (diff_w < 14)), ('14-22', (diff_w >= 14) & (diff_w < 22)),
         ('div>22', diff_w >= 22)]


def strata(sse):
    out = {name: rmse(sse, m) for name, m in BANDS}
    out['ALL'] = rmse(sse)
    return out


# ---------------------------------------------------------------- 基準 SSE
SSE_BAL = sse_of(L.W_BALANCED)
# global affine の honest 5-fold OOF(per-well OOF 重み行列も保持=projection 用)
SSE_GAFF_OOF = np.zeros(W)
W_GAFF_OOF = np.zeros((W, L.K))
Wg_fold = {}
for te in FOLDS:
    tr = fold != te
    wg = L.affine_qp(G[tr].sum(axis=0))
    Wg_fold[te] = wg
    SSE_GAFF_OOF[fold == te] = sse_of(wg)[fold == te]
    W_GAFF_OOF[fold == te] = wg


# ============================================================ (R) ridge honest-objective
def _tangent_basis(k):
    """Σ=0 部分空間(次元 k-1)の正規直交基底 D (k, k-1)。列和=0。"""
    Dm = np.zeros((k, k - 1))
    for j in range(k - 1):
        v = np.zeros(k); v[:j + 1] = 1.0; v[j + 1] = -(j + 1)
        Dm[:, j] = v / np.linalg.norm(v)
    return Dm


DBASIS = _tangent_basis(L.K)   # (K, K-1)


def ridge_fit(tr_mask, lam, mu, sd, clip_real=None):
    """train fold で per-well ridge の係数 M ((K-1)*p) を解く。
      w_i = w_g_train + D (M x_i)。honest SSE + λ‖M‖² を最小化(閉形式線形系)。
    """
    idx = np.where(tr_mask)[0]
    wg = L.affine_qp(G[tr_mask].sum(axis=0))       # train-fold global affine を中心に
    p = Xraw.shape[1]; km1 = L.K - 1
    Xz = (Xraw - mu) / sd
    Hsum = np.zeros((km1 * p, km1 * p)); bsum = np.zeros(km1 * p)
    for i in idx:
        Gi = G[i]
        b_i = DBASIS.T @ (Gi @ wg)                 # (km1,)
        H_i = DBASIS.T @ Gi @ DBASIS               # (km1,km1)
        x = Xz[i]                                  # (p,)
        # X_i = x^T ⊗ I_{km1}  → a_i = X_i P。X_iᵀH_iX_i = (x xᵀ) ⊗ H_i
        Hsum += np.kron(np.outer(x, x), H_i)
        bsum += np.kron(x, b_i)
    A = Hsum + lam * np.eye(km1 * p)
    P = np.linalg.solve(A, -bsum)                  # (km1*p,)
    M = P.reshape(p, km1).T                        # (km1, p)
    return dict(wg=wg, M=M, clip_real=clip_real)


def ridge_predict(mdl, mask, mu, sd):
    Xz = (Xraw - mu) / sd
    a = (mdl['M'] @ Xz[mask].T).T                  # (m, km1)
    w = mdl['wg'][None, :] + a @ DBASIS.T          # (m, K)
    if mdl['clip_real'] is not None:
        lo, hi = mdl['clip_real']
        w[:, :3] = np.clip(w[:, :3], lo, hi)
        # 再正規化(Σ=1 維持): pers で吸収
        w[:, 3] = 1.0 - w[:, :3].sum(axis=1)
    return w


def ridge_oof(lam, clip_real=(-0.3, 1.4)):
    oof = np.zeros(W); Wout = np.zeros((W, L.K))
    for te in FOLDS:
        tr = fold != te
        mu, sd = Xraw[tr].mean(0), Xraw[tr].std(0) + 1e-9
        mdl = ridge_fit(tr, lam, mu, sd, clip_real=clip_real)
        tem = fold == te
        w = ridge_predict(mdl, tem, mu, sd)
        Wout[tem] = w
        oof[tem] = sse_of_rows(w, np.where(tem)[0])
    return oof, Wout


def sse_of_rows(w_rows, rows):
    return np.einsum('wa,wab,wb->w', w_rows, G[rows], w_rows)


# ============================================================ (B) binned
def binned_oof(score, Kbin):
    oof = np.zeros(W); Wout = np.zeros((W, L.K))
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        edges = np.quantile(score[tr], np.linspace(0, 1, Kbin + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        b = np.clip(np.digitize(score, edges) - 1, 0, Kbin - 1)
        for k in range(Kbin):
            trk = tr & (b == k); tek = tem & (b == k)
            if trk.sum() == 0:
                continue
            wk = L.affine_qp(G[trk].sum(axis=0))
            if tek.sum() > 0:
                r = np.where(tek)[0]
                oof[tek] = sse_of_rows(np.tile(wk, (len(r), 1)), r)
                Wout[tek] = wk
    return oof, Wout


# ============================================================ (G) rescue gate (exp168 式)
def gate_oof(score, alpha, tau=1.0, rescue_q=0.85):
    """w=(1-g)w_g + g w_rescue, g=clip(α(z-τ)). w_rescue=train の高score井の最適blend。"""
    oof = np.zeros(W); gg = np.zeros(W); Wout = np.zeros((W, L.K))
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        wg = Wg_fold[te]
        mu, sd = score[tr].mean(), score[tr].std() + 1e-9
        thr = np.quantile(score[tr], rescue_q)
        hi = tr & (score >= thr)
        wr = L.affine_qp(G[hi].sum(axis=0)) if hi.sum() > 5 else wg
        z = (score - mu) / sd
        g = np.clip(alpha * (z - tau), 0.0, 1.0)
        r = np.where(tem)[0]
        w = (1 - g[r])[:, None] * wg[None, :] + g[r][:, None] * wr[None, :]
        Wout[tem] = w; gg[tem] = g[r]
        oof[tem] = sse_of_rows(w, r)
    return oof, gg, Wout


# ============================================================ (H) diffuse GBDT stacker
def _oracle_convex_weights():
    """per-well 凸 oracle 重み(reliable simplex_qp, 3実アーム, pers=0)= GBDT の target。"""
    Wo = np.zeros((W, L.K))
    for i in range(W):
        Wo[i, :3] = L.simplex_qp(G[i][:3, :3])
    return Wo


W_ORACLE = _oracle_convex_weights()


def gbdt_oof(max_depth=3, max_iter=200, min_leaf=30, l2=1.0):
    """GBDT stacker: leak-free 特徴 → per-well tangent 偏差(oracle 凸重み)を回帰。
    diffuse(exp041/exp124 の教訓: shallow/sharp は thin-tail 過学習 → LB 逆噴射)。leak-free OOF。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    oof = np.zeros(W); Wout = np.zeros((W, L.K))
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        wg = Wg_fold[te]
        A_tgt = (W_ORACLE - wg[None, :]) @ DBASIS          # (W, K-1) tangent coords of oracle dev
        w_pred = np.tile(wg, (tem.sum(), 1)).astype(float)
        for j in range(L.K - 1):
            m = HistGradientBoostingRegressor(max_depth=max_depth, max_iter=max_iter,
                                              min_samples_leaf=min_leaf, l2_regularization=l2,
                                              learning_rate=0.05, random_state=0)
            m.fit(Xraw[tr], A_tgt[tr, j])
            w_pred += m.predict(Xraw[tem])[:, None] * DBASIS[:, j][None, :]
        Wout[tem] = w_pred
        oof[tem] = sse_of_rows(w_pred, np.where(tem)[0])
    return oof, Wout


# ============================================================ thin-tail bootstrap
def boot(sse_new, sse_ref, ndraw=52, iters=20000):
    rng = np.random.default_rng(0)
    d = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, W, ndraw)
        d[i] = np.sqrt(sse_new[idx].sum() / n[idx].sum()) - np.sqrt(sse_ref[idx].sum() / n[idx].sum())
    return dict(mean=float(d.mean()), std=float(d.std()),
                p_improve=float((d < 0).mean()), p5=float(np.quantile(d, .05)),
                p95=float(np.quantile(d, .95)))


def thintail(sse_new, sse_ref):
    dsse = sse_ref - sse_new
    tot = dsse.sum()
    if tot <= 0:
        return {'top10': np.nan, 'top50': np.nan, 'nimp': int((dsse > 0).sum())}
    o = np.argsort(dsse)[::-1]
    return {f'top{k}': float(dsse[o[:k]].sum() / tot * 100) for k in (10, 50)} | \
           {'nimp': int((dsse > 1e-6).sum()), 'nhurt': int((dsse < -1e-6).sum())}


def show(tag, sse, ref=SSE_GAFF_OOF):
    st = strata(sse)
    harm = st['easy<6'] - strata(ref)['easy<6']
    line = '  '.join(f'{st[c]:6.3f}' for _, c in [(b[0], b[0]) for b in BANDS]) if False else \
           '  '.join(f'{st[b[0]]:6.3f}' for b in BANDS)
    print(f'  {tag:30s} ALL={st["ALL"]:.4f}  [{line}]  easyHarm={harm:+.3f}')
    return st


def main():
    print('=' * 100)
    print('exp194 Phase2 — leak-free per-well ブレンド gate/ML honest 5-fold OOF')
    print('=' * 100)
    cols = ' '.join(f'{b[0]:>6s}' for b in BANDS)
    print(f'\n{"model":30s} {"ALL":>6s}  [{cols}]  easyHarm  (raw Gram, projection 前)')

    print('\n[global baselines]  (+proj = exp094 projection 実測 CV)')
    show('exp178 balanced (fixed)', SSE_BAL)
    show('global affine OOF (壁)', SSE_GAFF_OOF)
    cv_gaff_proj, _ = L.project_cv(D, W_GAFF_OOF)
    cv_bal_proj, _ = L.project_cv(D, L.W_BALANCED)
    print(f'    +proj: exp178 balanced={cv_bal_proj:.4f}   global affine OOF(壁)={cv_gaff_proj:.4f}')

    print('\n[R] ridge honest-objective per-well (λ スイープ; Hessian~3e8 なので大 λ で壁へ収束)')
    ridge_res = {}
    for lam in [1e12, 3e10, 1e10, 3e9, 1e9, 3e8, 1e8, 3e7]:
        oof, Wout = ridge_oof(lam)
        st = show(f'ridge λ={lam:.0e}', oof)
        ridge_res[lam] = (oof, Wout, st['ALL'])

    print('\n[B] binned (score × Kbin)')
    bin_res = {}
    for sname in ['spread3', 'dis_hgb_cnn', 'dis_pf_hgb']:
        for Kb in [3, 5, 8]:
            oof, Wout = binned_oof(feats[sname], Kb)
            st = show(f'binned {sname}|K={Kb}', oof)
            bin_res[(sname, Kb)] = (oof, Wout, st['ALL'])

    print('\n[G] rescue gate exp168式 (score=spread3, τ=1, α スイープ; no-harm frontier)')
    gate_res = {}
    for alpha in [0.1, 0.2, 0.3, 0.5, 0.8]:
        oof, gg, Wout = gate_oof(feats['spread3'], alpha)
        st = show(f'gate α={alpha}', oof)
        gate_res[alpha] = (oof, gg, Wout, st['ALL'])

    print('\n[H] diffuse GBDT stacker (features→oracle偏差, leak-free OOF; diffuse↔sharp)')
    gbdt_res = {}
    for md, mi, ml in [(2, 150, 60), (3, 200, 30), (3, 400, 15), (4, 400, 10)]:
        oof, Wout = gbdt_oof(max_depth=md, max_iter=mi, min_leaf=ml)
        st = show(f'gbdt d{md}/it{mi}/leaf{ml}', oof)
        gbdt_res[(md, mi, ml)] = (oof, Wout, st['ALL'])

    # ---- 勝者候補の thin-tail / bootstrap / projection ----
    print('\n' + '=' * 100)
    print('勝者候補の転移特性(vs global affine OOF 8.1551)')
    print('=' * 100)
    best_ridge = min(ridge_res, key=lambda k: ridge_res[k][2])
    best_bin = min(bin_res, key=lambda k: bin_res[k][2])
    cand = {
        'exp178 balanced': (SSE_BAL, L.W_BALANCED, True),
        'global affine OOF': (SSE_GAFF_OOF, W_GAFF_OOF, False),
        f'ridge λ={best_ridge:.0e}': (ridge_res[best_ridge][0], ridge_res[best_ridge][1], False),
        f'binned {best_bin}': (bin_res[best_bin][0], bin_res[best_bin][1], False),
    }
    for tag, (sse, w, _) in cand.items():
        tt = thintail(sse, SSE_GAFF_OOF)
        bt = boot(sse, SSE_GAFF_OOF)
        print(f'\n  {tag}: rawCV={rmse(sse):.4f}  Δvs壁={rmse(sse)-rmse(SSE_GAFF_OOF):+.4f}')
        print(f'    thin-tail: 改善top10={tt.get("top10",float("nan")):.0f}% top50={tt.get("top50",float("nan")):.0f}% '
              f'  改善井={tt["nimp"]} 悪化井={tt.get("nhurt","-")}')
        print(f'    52井boot vs壁: mean={bt["mean"]:+.3f} P改善={bt["p_improve"]*100:.0f}% '
              f'p5={bt["p5"]:+.2f} p95={bt["p95"]:+.2f}')
        if w is not None:
            cv, _ = L.project_cv(D, w)
            print(f'    +projection 実測 CV = {cv:.4f}')

    np.savez(os.path.join(L.HERE, 'gate_oof.npz'),
             sse_bal=SSE_BAL, sse_gaff=SSE_GAFF_OOF, diff_w=diff_w, wid=wid, fold=fold,
             W_gaff=W_GAFF,
             best_ridge_lam=best_ridge, ridge_oof=ridge_res[best_ridge][0], ridge_W=ridge_res[best_ridge][1],
             best_bin=str(best_bin), bin_oof=bin_res[best_bin][0], bin_W=bin_res[best_bin][1])
    print('\nsaved gate_oof.npz')


if __name__ == '__main__':
    main()
