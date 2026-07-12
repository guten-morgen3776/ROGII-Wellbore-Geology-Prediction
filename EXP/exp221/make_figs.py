"""exp221 — UK 救済 vs exp195(k16)救済の比較図。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    for fam in ['Hiragino Sans', 'Hiragino Kaku Gothic Pro', 'AppleGothic', 'Arial Unicode MS']:
        try:
            matplotlib.rcParams['font.family'] = fam; break
        except Exception:
            continue
matplotlib.rcParams['axes.unicode_minus'] = False

import blend_lib11 as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    D = L.load(); G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    anchor = L.exp219_anchor(); sig = L.winner_sig(D)
    uk_cv, sse_uk, g_uk = L.rescue_oof(D, sig, anchor, L.onehot('uk'), 1.0, folds)
    k16_cv, sse_k, g_k = L.rescue_oof(D, sig, anchor, L.onehot('k16'), 1.0, folds)
    fire = g_uk > 0

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    # (1) 全体 honest CV: exp219 winner(UK) vs exp221(k16)
    labels = ['exp211 winner\n(UK, anchor無cseg)', 'exp219 winner\n(UK rescue)', 'exp221\n(exp195 rescue)']
    vals = [9.5710, uk_cv, k16_cv]
    colors = ['#bbb', '#1f77b4', '#d62728']
    b = ax[0, 0].bar(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v + 0.008, f'{v:.4f}', ha='center', fontsize=11, fontweight='bold')
    ax[0, 0].set_ylim(9.15, 9.62)
    ax[0, 0].set_ylabel('honest CV (tw-OOF, ft)')
    ax[0, 0].set_title(f'崩壊井救済アーム UK→exp195 差替\nΔ = {k16_cv-uk_cv:+.4f}ft (anchor/gate 不変・61井発火)')

    # (2) 発火61井: 救済アーム standalone + ブレンド後
    arms = ['uk', 'k16', 'combined', 'selector_decorr', 'cseg']
    svals = [float(np.sqrt(G[fire, L.IDX[a], L.IDX[a]].sum() / n[fire].sum())) for a in arms]
    xa = np.arange(len(arms))
    bar_c = ['#1f77b4', '#d62728', '#999', '#999', '#999']
    ax[0, 1].bar(xa, svals, color=bar_c)
    for i, v in enumerate(svals):
        ax[0, 1].text(i, v + 0.1, f'{v:.2f}', ha='center', fontsize=9)
    ax[0, 1].set_xticks(xa); ax[0, 1].set_xticklabels(arms, rotation=20)
    bu = float(np.sqrt(sse_uk[fire].sum() / n[fire].sum()))
    bk = float(np.sqrt(sse_k[fire].sum() / n[fire].sum()))
    ax[0, 1].axhline(bu, color='#1f77b4', ls='--', lw=1.5, label=f'blend(UK) {bu:.2f}')
    ax[0, 1].axhline(bk, color='#d62728', ls='--', lw=1.5, label=f'blend(k16) {bk:.2f}')
    ax[0, 1].set_ylabel('pooled RMSE (ft)')
    ax[0, 1].set_title('発火61井(崩壊井)での救済アーム実力\nexp195=10.3 < UK=12.4 が利得の源')
    ax[0, 1].legend(fontsize=9)

    # (3) R2 β 掃引: rescue=(1-β)uk + β k16
    betas = np.linspace(0, 1, 11)
    ys = [L.rescue_oof(D, sig, anchor, L.rescue_mix(bb), 1.0, folds)[0] for bb in betas]
    ax[1, 0].plot(betas, ys, 'o-', color='#d62728')
    ax[1, 0].axhline(uk_cv, color='#1f77b4', ls=':', label=f'UK only {uk_cv:.4f}')
    ax[1, 0].set_xlabel('β  (rescue = (1-β)·UK + β·exp195)')
    ax[1, 0].set_ylabel('honest CV (ft)')
    ax[1, 0].set_title('併用救済 β 掃引: exp195 が単調に優(β=1 最良)')
    ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=0.3)

    # (4) 難易度層別 UK vs k16
    W_uk = (1 - g_uk)[:, None] * anchor[None, :] + g_uk[:, None] * L.onehot('uk')[None, :]
    W_k = (1 - g_k)[:, None] * anchor[None, :] + g_k[:, None] * L.onehot('k16')[None, :]
    s_uk = L.strata(D, W_uk); s_k = L.strata(D, W_k)
    bands = [r[0] for r in s_uk]; nb = [r[1] for r in s_uk]
    ru = [r[2] for r in s_uk]; rk = [r[2] for r in s_k]
    xb = np.arange(len(bands)); w = 0.38
    ax[1, 1].bar(xb - w / 2, ru, w, color='#1f77b4', label='UK rescue')
    ax[1, 1].bar(xb + w / 2, rk, w, color='#d62728', label='exp195 rescue')
    for i in range(len(bands)):
        ax[1, 1].text(i, max(ru[i], rk[i]) + 0.3, f'Δ{rk[i]-ru[i]:+.2f}', ha='center', fontsize=8)
    ax[1, 1].set_xticks(xb)
    ax[1, 1].set_xticklabels([f'{b}\n(n={c})' for b, c in zip(bands, nb)])
    ax[1, 1].set_ylabel('pooled RMSE (ft)')
    ax[1, 1].set_title('難易度層別(base per-well RMSE 帯)\n崩壊尾 >30 で −1.24ft')
    ax[1, 1].legend(fontsize=9)

    fig.suptitle('exp221  崩壊井救済 UK → exp195(K16-spline+kNN)差替  |  '
                 f'honest CV {uk_cv:.4f} → {k16_cv:.4f} ({k16_cv-uk_cv:+.4f})  P(改善)=0.97-0.99',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(HERE, 'exp221_uk_vs_exp195_rescue.png')
    fig.savefig(out, dpi=120)
    print(f'[saved] {out}')


if __name__ == '__main__':
    main()
