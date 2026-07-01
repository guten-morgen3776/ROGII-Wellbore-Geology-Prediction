"""exp169 図: (1) ブレンド比較 (2) rescue フロンティア (3) 層別比較。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
import blend_lib6 as L
import blendA_mincv as A
import blendB_rescue as B

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    D = L.load()
    G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    pf_pooled = L.pfblend_pooled(D)
    wA = L.global_affine(G, subset=list(L.ARMS), lo=-0.5, hi=1.5)
    cvA = A.eval_global_oof(D, list(L.ARMS), folds)[0]
    _, sseB, _ = B.oof_gate(D, 'dis_base_combined', 'uk', 1.0, 1.0, folds)
    cvB = float(np.sqrt(sseB.sum() / n.sum()))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

    # (1) ブレンド比較 bar
    names = ['pers', 'beam', 'base', 'uk', 'combined', 'selector', 'PF-blend\n(exp168)',
             'Blend B\n(rescue)', 'exp041\n(旧parts)', 'Blend A\n(min-CV)']
    vals = [L.arm_pooled(G, n, L.IDX['pers']), L.arm_pooled(G, n, L.IDX['beam']),
            L.arm_pooled(G, n, L.IDX['base']), L.arm_pooled(G, n, L.IDX['uk']),
            L.arm_pooled(G, n, L.IDX['combined']), L.arm_pooled(G, n, L.IDX['selector']),
            pf_pooled, cvB, 8.396, cvA]
    colors = ['#bbb', '#bbb', '#88a', '#8a8', '#88a', '#88a', '#4a90d9', '#2ca02c',
              '#999', '#d62728']
    b = ax[0].bar(range(len(names)), vals, color=colors)
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, fontsize=8, rotation=0)
    ax[0].set_ylabel('honest 773 pooled RMSE (ft)')
    ax[0].set_title('(1) 単一arm と 2ブレンドの CV')
    for r, v in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 0.1, f'{v:.2f}', ha='center', fontsize=7)
    ax[0].axhline(8.396, ls='--', c='#999', lw=0.8)

    # (2) Blend B rescue フロンティア: α sweep で easy-harm vs 全体Δ
    pf_sse = L.well_sse(G, L.pfblend_weights(D))
    alphas = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    eh = []; dall = []
    for al in alphas:
        r, sse, g = B.oof_gate(D, 'dis_base_combined', 'uk', al, 1.0, folds)
        e, _ = B.easy_harm(D, sse, pf_sse)
        eh.append(e); dall.append(r - pf_pooled)
    ax[1].plot(dall, eh, '-o', color='#2ca02c')
    for al, x, y in zip(alphas, dall, eh):
        ax[1].annotate(f'α={al}', (x, y), fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax[1].axhline(0, ls='--', c='r', lw=0.8, label='易harm=0 (原則境界)')
    ax[1].set_xlabel('全体 ΔRMSE vs PF-blend (負=改善)')
    ax[1].set_ylabel('易井(<8) harm (負=改善)')
    ax[1].set_title('(2) Blend B rescue フロンティア\n(易harm≤0 を保ちつつ全体改善)')
    ax[1].legend(fontsize=8)

    # (3) 層別 (base難易度) 比較
    strata_pf = L.strata(D, L.pfblend_weights(D))
    sig = B.gate_signal(D, 'dis_base_combined'); mu = sig.mean(); sd = sig.std() + 1e-9
    WB, _ = B.apply_gate(D, sig, mu, sd, 1.0, 1.0, B.rescue_weights(D, 'uk'), L.pfblend_weights(D))
    strata_B = L.strata(D, WB)
    strata_A = L.strata(D, wA)
    labels = [s[0] for s in strata_pf]
    x = np.arange(len(labels)); w = 0.25
    ax[2].bar(x - w, [s[2] for s in strata_pf], w, label='PF-blend', color='#4a90d9')
    ax[2].bar(x, [s[2] for s in strata_B], w, label='Blend B (rescue)', color='#2ca02c')
    ax[2].bar(x + w, [s[2] for s in strata_A], w, label='Blend A (min-CV)', color='#d62728')
    ax[2].set_xticks(x); ax[2].set_xticklabels([f'{l}\n(n={s[1]})' for l, s in zip(labels, strata_pf)], fontsize=8)
    ax[2].set_ylabel('層内 pooled RMSE (ft)')
    ax[2].set_title('(3) base難易度層別:\nA=易井犠牲で全域改善 / B=易井保護し崩壊のみ救済')
    ax[2].legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_blends.png')
    plt.savefig(out, dpi=120)
    print('saved', out)
    print(f'Blend A tw-OOF={cvA:.4f}  Blend B tw-OOF={cvB:.4f}  PF-blend={pf_pooled:.4f}')


if __name__ == '__main__':
    main()
