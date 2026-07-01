"""
exp168 Phase 1 — ブレンド地形の解析(Gram のみ・PF 再実行なし)。

問う:
 (1) 全井共通の最適凸ブレンド w*(leak-free・deployable な床)はどこまで行くか。
 (2) per-well oracle(best single arm / best convex blend)の天井はどこか。
 (3) その oracle gain は「どの難度/code の井」で生まれるか(=崩壊井か易井か)。
 (4) leak-free 信号(arm 不一致 spread4 等)は「崩壊井 / combined が勝つ井」を当てられるか(AUC)。
 (5) oracle 重みは leak-free spread と単調に動くか(=単調 gate で近似可能か)。
"""
import os
import numpy as np
import blend_lib as B

np.set_printoptions(precision=4, suppress=True)


def auc(score, label):
    """簡易 ROC-AUC(Mann-Whitney)。score 大 → label=1 を予測。"""
    label = label.astype(bool)
    p, q = score[label], score[~label]
    if len(p) == 0 or len(q) == 0:
        return float('nan')
    # rank-based
    allv = np.concatenate([p, q])
    order = allv.argsort()
    ranks = np.empty_like(order, float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # tie 平均
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = {}
    start = 0
    for k, c in enumerate(cnt):
        avg[k] = (start + 1 + start + c) / 2.0
        start += c
    ranks = np.array([avg[i] for i in inv])
    r1 = ranks[:len(p)].sum()
    u = r1 - len(p) * (len(p) + 1) / 2.0
    return u / (len(p) * len(q))


def main():
    D = B.load()
    G, n = D['G'], D['n']
    N = n.sum()
    base_w = B.arm_well_rmse(G, n, 0)   # per-well base RMSE (難度)
    feats = B.leakfree_features(D)

    print('=' * 78)
    print(f'exp168 ブレンド地形解析 | {D["W"]} wells | {N} pts | 4 PF arm {B.PF_ARMS}')
    print('=' * 78)

    # ---- (0) 単一 arm pooled(再掲・健全性) ----
    print('\n[0] 単一 arm pooled RMSE')
    for a in range(B.NPF):
        print(f'    {B.PF_ARMS[a]:9s} {B.arm_pooled(G, n, a):.4f}')

    # ---- (1) 全井共通 最適凸ブレンド(leak-free deployable) ----
    wg, rg = B.global_blend(G, n)
    print('\n[1] 全井共通 最適凸ブレンド w*(leak-free・全井同一重み=deployable な床)')
    print('    w* =', {B.PF_ARMS[a]: round(float(wg[a]), 3) for a in range(B.NPF)})
    print(f'    pooled = {rg:.4f}   (vs base 10.7248 = {rg-10.7248:+.4f}, vs combined 10.5195 = {rg-10.5195:+.4f})')

    # ---- (2) per-well oracle 天井 ----
    best_arm, r_bs = B.best_single_arm(G, n)
    wor, r_ob = B.oracle_blend(G, n)
    print('\n[2] per-well oracle 天井(truth を覗いた上限)')
    print(f'    oracle best-single-arm  pooled = {r_bs:.4f}   ({r_bs-10.7248:+.4f} vs base)')
    print(f'    oracle convex-blend     pooled = {r_ob:.4f}   ({r_ob-10.7248:+.4f} vs base)')
    cnt = np.bincount(best_arm, minlength=B.NPF)
    print('    best-single-arm 井数:', {B.PF_ARMS[a]: int(cnt[a]) for a in range(B.NPF)})
    # oracle 凸重みの平均と「base 主体(w_base>=0.9)」割合
    wmean = wor.mean(axis=0)
    print('    oracle 凸重み 平均:', {B.PF_ARMS[a]: round(float(wmean[a]), 3) for a in range(B.NPF)})
    near_base = (wor[:, 0] >= 0.9).mean()
    print(f'    oracle で base 主体(w_base>=0.9)な井: {near_base*100:.1f}%  (=ほとんど触らない井)')

    # ---- (3) oracle gain はどの難度層で出るか ----
    print('\n[3] oracle convex-blend の gain は どの難度層 か(per-well dSSE = base SSE - oracle SSE)')
    bands = [('易 <8', base_w < 8), ('8-12', (base_w >= 8) & (base_w < 12)),
             ('12-18', (base_w >= 12) & (base_w < 18)), ('18-30', (base_w >= 18) & (base_w < 30)),
             ('発散 >30', base_w >= 30)]
    base_sse = G[:, 0, 0]
    or_sse = B.well_sse(G, wor)
    glob_sse = B.well_sse(G, wg)
    tot_gain_or = base_sse.sum() - or_sse.sum()
    tot_gain_gl = base_sse.sum() - glob_sse.sum()
    print(f'    {"層":8s} {"井数":>5s} {"点%":>6s} {"base":>7s} {"oracle":>7s} {"global":>7s} {"oracleΔ%ofTot":>13s}')
    for name, m in bands:
        nn = n[m].sum()
        b = np.sqrt(base_sse[m].sum() / nn)
        o = np.sqrt(or_sse[m].sum() / nn)
        gl = np.sqrt(glob_sse[m].sum() / nn)
        share = (base_sse[m].sum() - or_sse[m].sum()) / tot_gain_or * 100
        print(f'    {name:8s} {int(m.sum()):5d} {nn/N*100:5.1f}% {b:7.3f} {o:7.3f} {gl:7.3f} {share:12.1f}%')

    # ---- (4) leak-free 信号は崩壊井 / rescue 対象を当てられるか(AUC) ----
    print('\n[4] leak-free 信号の判別力(AUC)')
    lab_div = base_w >= 30          # 発散井(14)
    lab_hard = base_w >= 18         # 難井(54)
    # combined が base を大きく救う井(rescue 対象, truth ラベル)
    comb_w = B.arm_well_rmse(G, n, 2)
    lab_resc = (base_w - comb_w) >= 3.0
    print(f'    rescue ラベル: combined が base を >=3ft 改善 = {int(lab_resc.sum())} 井')
    signals = {'spread4': feats['spread4'],
               'dis_base_combined': feats['dis_base_combined'],
               'dis_base_kde': feats['dis_base_kde'],
               'dis_base_t8': feats['dis_base_t8'],
               'z_span': D['z_span'], 'n_eval': n.astype(float)}
    print(f'    {"signal":20s} {"AUC(div>30)":>12s} {"AUC(hard>18)":>13s} {"AUC(rescue)":>12s}')
    for name, s in signals.items():
        print(f'    {name:20s} {auc(s, lab_div):12.3f} {auc(s, lab_hard):13.3f} {auc(s, lab_resc):12.3f}')

    # ---- (5) oracle 重みは leak-free spread と単調か(=単調 gate で近似可能?) ----
    print('\n[5] leak-free spread4 5分位ごとの oracle 凸重み平均(単調 gate の素地)')
    sp = feats['spread4']
    q = np.quantile(sp, [0, .2, .4, .6, .8, 1.0])
    print(f'    {"spread4 5分位":18s} {"井数":>5s} {"base":>6s} {"baseRMSE":>9s} '
          + ' '.join(f'{a:>9s}' for a in B.PF_ARMS))
    for k in range(5):
        lo, hi = q[k], q[k + 1]
        m = (sp >= lo) & (sp <= hi) if k == 4 else (sp >= lo) & (sp < hi)
        wm = wor[m].mean(axis=0)
        print(f'    Q{k+1} [{lo:5.1f},{hi:5.1f}] {int(m.sum()):5d} {base_w[m].mean():6.2f} '
              f'{"":9s}' + ' '.join(f'{wm[a]:9.3f}' for a in range(B.NPF)))

    # 保存(後段 gate 用)
    save = dict(base_w=base_w, best_arm=best_arm, oracle_w=wor,
                global_w=wg, n=n, fold=D['fold'], code=D['code'], z_span=D['z_span'])
    save.update({f'feat_{k}': v for k, v in feats.items()})   # 'feat_spread4' 等 (衝突回避)
    np.savez(os.path.join(B.HERE, 'landscape.npz'), **save)
    print('\nsaved landscape.npz')


if __name__ == '__main__':
    main()
