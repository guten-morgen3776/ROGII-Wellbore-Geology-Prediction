"""
exp168 Phase 2 — leak-free per-well gate を 5-fold OOF で評価。

設計指針(ユーザ): 「簡単な部分(易井)を悪化させず、崩壊(発散井)を軽減する」。
→ leak-free な arm 不一致スコア(easy=arms 一致→base 維持 / collapse=arms 乖離→combined/kde で救済)で
  per-well にブレンド重みをルーティングする。

2 つの gate を比較(どちらも fold で train/holdout 分離=leak-free):
 (A) 区分ブレンド (binned): score を train 分位で K bin に切り, 各 bin の最適凸ブレンドを
     train で fit → holdout に適用。非パラメトリック・解釈容易(「どの regime で どの blend」)。
 (B) 平滑ゲート (smooth): w = (1-g)·d + g·r,  g=sigmoid(a(score-b)),
     d=default(base/t8 の凸), r=rescue(combined/kde/t8 の凸)。train で全パラ同時 fit。

集計健全性: K=1(全井共通ブレンド)の OOF が解析 [1] の 10.194 に近いことを確認。
易井 no-harm: 各 gate の「base<8 層」OOF pooled が base 4.791 を超えないかを必ず併記。
"""
import os
import numpy as np
import blend_lib as B
from scipy.optimize import minimize

L = np.load(os.path.join(B.HERE, 'landscape.npz'))
D = B.load()
G, n, fold = D['G'], D['n'], D['fold']
W = D['W']
base_w = L['base_w']                      # per-well base RMSE (層別ラベル用; truth 由来=評価のみ)
FOLDS = sorted(set(fold.tolist()))
N = n.sum()

# ---- leak-free スコア候補(全て真値非依存) ----
feats = B.leakfree_features(D)
SCORES = {
    'spread4': feats['spread4'],
    'dis_base_combined': feats['dis_base_combined'],
    'dis_base_kde': feats['dis_base_kde'],
    # 2 信号 logistic 風: combined-guard と kde-wander の和(標準化して加算)
}
def _z(x):
    return (x - x.mean()) / (x.std() + 1e-9)
SCORES['combo'] = _z(feats['dis_base_combined']) + 0.5 * _z(feats['spread4'])


# ============================================================ 層別 pooled レポート
def strata_report(sse_well, tag=''):
    bands = [('易<8', base_w < 8), ('8-12', (base_w >= 8) & (base_w < 12)),
             ('12-18', (base_w >= 12) & (base_w < 18)), ('18-30', (base_w >= 18) & (base_w < 30)),
             ('発散>30', base_w >= 30)]
    out = {}
    for name, m in bands:
        out[name] = float(np.sqrt(sse_well[m].sum() / n[m].sum()))
    out['ALL'] = float(np.sqrt(sse_well.sum() / N))
    return out


# 各 arm / global の基準層別(比較用)
BASE_STRATA = strata_report(G[:, 0, 0])
GLOBAL_W = L['global_w']
GLOBAL_STRATA = strata_report(B.well_sse(G, GLOBAL_W))


# ============================================================ (A) 区分ブレンド
def binned_oof(score, K, arms=(0, 1, 2, 3), min_floor=None):
    """score の train 分位で K bin, 各 bin の最適凸ブレンドを train で fit → holdout に適用。
    min_floor: dict 形式 {bin_idx: 最低 (base+t8) 重み} で易 bin の no-harm 制約(任意)。
    返り: OOF per-well SSE (W,), 学習済 bin->weights(全 fold 平均, 参考)。"""
    arms = list(arms)
    oof_sse = np.zeros(W)
    wlog = np.zeros((K, B.NPF))
    wcnt = np.zeros(K)
    for te in FOLDS:
        tr_mask = fold != te
        te_mask = fold == te
        s_tr = score[tr_mask]
        edges = np.quantile(s_tr, np.linspace(0, 1, K + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        bin_tr = np.clip(np.digitize(score, edges) - 1, 0, K - 1)
        for k in range(K):
            tr_k = tr_mask & (bin_tr == k)
            te_k = te_mask & (bin_tr == k)
            if tr_k.sum() == 0:
                continue
            Gk = G[tr_k][:, arms][:, :, arms].sum(axis=0)   # (|arms|,|arms|)
            wk_sub = B._simplex_qp(Gk)
            wk = np.zeros(B.NPF)
            wk[arms] = wk_sub
            # 易 bin no-harm: base+t8 重みの下限を課す(rescue 比率を上限制限)
            if min_floor is not None and k in min_floor:
                fl = min_floor[k]
                safe = wk[0] + wk[1]
                if safe < fl and safe > 0:
                    # base/t8 を fl まで引き上げ, combined/kde を比例縮小
                    scale_safe = fl / safe
                    wk[0] *= scale_safe; wk[1] *= scale_safe
                    rest = 1 - fl
                    rsum = wk[2] + wk[3]
                    if rsum > 0:
                        wk[2] *= rest / rsum; wk[3] *= rest / rsum
                elif safe == 0:
                    wk = np.array([fl, 0, (1 - fl) * wk[2] / max(wk[2] + wk[3], 1e-9),
                                   (1 - fl) * wk[3] / max(wk[2] + wk[3], 1e-9)])
            if te_k.sum() > 0:
                oof_sse[te_k] = B.well_sse(G[te_k], wk)
            wlog[k] += wk * tr_k.sum(); wcnt[k] += tr_k.sum()
    wlog = wlog / np.maximum(wcnt[:, None], 1)
    return oof_sse, wlog


# ============================================================ (B) 平滑ゲート
def smooth_oof(score, default=(0, 1), rescue=(2, 3, 1)):
    """w = (1-g)·d + g·r, g=sigmoid(a(zscore-b))。train で同時 fit, holdout で評価。"""
    nd, nr = len(default), len(rescue)

    def unpack(p):
        a = np.log1p(np.exp(p[0]))                       # softplus>0
        b = p[1]
        d = np.zeros(B.NPF); d[list(default)] = _softmax(p[2:2 + nd])
        r = np.zeros(B.NPF); r[list(rescue)] = _softmax(p[2 + nd:2 + nd + nr])
        return a, b, d, r

    def weights(p, z):
        a, b, d, r = unpack(p)
        g = 1.0 / (1.0 + np.exp(-a * (z - b)))           # (W,)
        return (1 - g)[:, None] * d[None, :] + g[:, None] * r[None, :]

    oof_sse = np.zeros(W)
    for te in FOLDS:
        tr_mask = fold != te
        te_mask = fold == te
        mu, sd = score[tr_mask].mean(), score[tr_mask].std() + 1e-9
        z = (score - mu) / sd
        Gtr = G[tr_mask]; ztr = z[tr_mask]

        def obj(p):
            w = weights(p, ztr)
            return B.well_sse(Gtr, w).sum() / 1e6
        p0 = np.array([0.0, 0.5] + [0.0] * nd + [0.0] * nr)
        best = None
        for b0 in (-0.5, 0.5, 1.5):
            p0[1] = b0
            r = minimize(obj, p0, method='Nelder-Mead',
                         options={'maxiter': 4000, 'xatol': 1e-6, 'fatol': 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        wte = weights(best.x, z[te_mask])
        oof_sse[te_mask] = B.well_sse(G[te_mask], wte)
    return oof_sse


def _softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


# ============================================================ main
def main():
    print('=' * 92)
    print('exp168 Phase2 — leak-free per-well gate の 5-fold OOF honest CV')
    print('=' * 92)
    print(f'\n基準: base ALL={BASE_STRATA["ALL"]:.4f}  easy<8={BASE_STRATA["易<8"]:.4f}  発散>30={BASE_STRATA["発散>30"]:.3f}')
    print(f'      global固定blend ALL={GLOBAL_STRATA["ALL"]:.4f}  easy<8={GLOBAL_STRATA["易<8"]:.4f}'
          f'  発散>30={GLOBAL_STRATA["発散>30"]:.3f}  (易井 {GLOBAL_STRATA["易<8"]-BASE_STRATA["易<8"]:+.3f} = no-harm 違反)')
    cols = '易<8 8-12 12-18 18-30 発散>30 ALL'.split()

    def show(tag, sse):
        st = strata_report(sse)
        harm = st['易<8'] - BASE_STRATA['易<8']
        line = '  '.join(f'{st[c]:6.3f}' for c in cols)
        print(f'  {tag:34s} {line}   易harm={harm:+.3f}')

    # K=1 健全性(全井共通ブレンド OOF ≈ 解析 10.194)
    print('\n[健全性] binned K=1 (=全井共通 OOF) は解析 global 10.194 と一致すべき')
    s1, _ = binned_oof(SCORES['spread4'], 1)
    print(f'    K=1 OOF ALL = {np.sqrt(s1.sum()/N):.4f}')

    print('\n[A] 区分ブレンド(binned, leak-free 5-fold OOF) — score × K スイープ')
    print(f'  {"gate":34s} {"  ".join(f"{c:>6s}" for c in cols)}   易harm')
    best = {}
    for sname in ['spread4', 'dis_base_combined', 'combo', 'dis_base_kde']:
        for K in [3, 5, 8, 12]:
            sse, wlog = binned_oof(SCORES[sname], K)
            tag = f'{sname}|K={K}'
            show(tag, sse)
            best[tag] = (np.sqrt(sse.sum() / N), sse, wlog, sname, K)
        print()

    # 易井 no-harm 制約版(最良 score で, 低 score bin に base+t8 下限)
    print('[A2] 易井 no-harm 制約(低 score 2 bin に base+t8>=0.95 を強制)')
    sname_best = min(best, key=lambda t: best[t][0]).split('|')[0]
    for K in [5, 8]:
        floor = {0: 0.95, 1: 0.9}
        sse, wlog = binned_oof(SCORES[sname_best], K, min_floor=floor)
        show(f'{sname_best}|K={K}|floor', sse)
    print()

    print('[B] 平滑ゲート(smooth sigmoid, leak-free 5-fold OOF)')
    for sname in ['spread4', 'dis_base_combined', 'combo']:
        sse = smooth_oof(SCORES[sname])
        show(f'smooth|{sname}|d=base,t8 r=comb,kde,t8', sse)
    print()

    # 最良 binned の bin→blend テーブル(「どの regime でどの blend」=ユーザの問い)
    topt = min(best, key=lambda t: best[t][0])
    val, sse, wlog, sname, K = best[topt]
    print(f'[結論テーブル] 最良 binned gate = {topt}  OOF ALL={val:.4f}')
    print(f'  score={sname} の {K} bin それぞれで train-fit された平均ブレンド重み:')
    print(f'    {"bin":4s} {"base":>7s} {"t8":>7s} {"combined":>9s} {"kde":>7s}')
    for k in range(K):
        print(f'    {k:<4d} {wlog[k,0]:7.3f} {wlog[k,1]:7.3f} {wlog[k,2]:9.3f} {wlog[k,3]:7.3f}')

    np.savez(os.path.join(B.HERE, 'gate_cv.npz'),
             best_tag=topt, best_oof=sse, best_wlog=wlog, score_name=sname, K=K)


if __name__ == '__main__':
    main()
