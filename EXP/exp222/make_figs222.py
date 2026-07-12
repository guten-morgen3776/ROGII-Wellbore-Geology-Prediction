"""exp222 — 差替解析の要約図(swap 内訳 / thin-tail drop-N / warp sweep / nested-OOS)。"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp213'))
import blend222 as B222
import blend213 as B213
import strategies213 as S
BL = B222.BL
ARM = B222.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}
W_SAFE = np.array([0.22, 0.495, 0.22, 0.165, -0.10])
W_PRIV = np.array([0.1725, 0.5175, 0.23, 0.23, -0.15])


def main():
    c222 = B222.context()
    G222, n = c222['G'], c222['n']
    A213 = B213.assemble('exp211'); B213.BL.ARM_NAMES = ARM
    G213, _, _ = B213.BL.build_gram(A213)

    # per-well SSE(safe/private)
    sse222_s = S.well_sse(G222, W_SAFE); sse213_s = S.well_sse(G213, W_SAFE)
    sse222_p = S.well_sse(G222, W_PRIV); sse213_p = S.well_sse(G213, W_PRIV)

    fig = plt.figure(figsize=(15, 9))

    # (1) swap 内訳(safe raw-CV)
    ax = fig.add_subplot(2, 3, 1)
    def mixed(pf_new, hgb_new):
        A = dict(well=c222['A']['well'], target=c222['A']['target'],
                 arms=dict(pf=(c222['A']['arms']['pf'] if pf_new else A213['arms']['pf']),
                           hgb=(c222['A']['arms']['hgb'] if hgb_new else A213['arms']['hgb']),
                           cnn=c222['A']['arms']['cnn'], warp=c222['A']['arms']['warp'],
                           pers=c222['A']['arms']['pers']))
        G, _, _ = BL.build_gram(A)
        return BL.cv_of(G, n, W_SAFE)[0]
    labels = ['exp213\n(base)', 'pf→exp219\nのみ', 'hgb→CB\nのみ', 'both\n(exp222)']
    vals = [mixed(False, False), mixed(True, False), mixed(False, True), mixed(True, True)]
    bars = ax.bar(labels, vals, color=['gray', 'tab:blue', 'tab:orange', 'tab:green'])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f'{v:.4f}', ha='center', fontsize=9)
    ax.set_ylim(7.60, 7.76); ax.set_ylabel('safe raw-CV'); ax.grid(alpha=0.3, axis='y')
    ax.set_title('差替の内訳(safe 重み)\npf(exp219)が主因 −0.045 / CB −0.014')

    # (2) thin-tail drop-N(safe/private)
    ax = fig.add_subplot(2, 3, 2)
    for sse222, sse213, lab, col in [(sse222_s, sse213_s, 'safe', 'tab:green'),
                                     (sse222_p, sse213_p, 'private', 'tab:red')]:
        d = sse222 - sse213; order = np.argsort(d)
        Ns = [0, 5, 10, 20, 30, 50]
        dps = []
        for k in Ns:
            keep = np.ones(len(n), bool); keep[order[:k]] = False
            dps.append(np.sqrt(sse222[keep].sum() / n[keep].sum()) - np.sqrt(sse213[keep].sum() / n[keep].sum()))
        ax.plot(Ns, dps, 'o-', label=lab, color=col)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('除外する「最も改善した井」数 N'); ax.set_ylabel('Δpooled(exp222−exp213)')
    ax.set_title('thin-tail: 上位改善井を抜くと符号反転\n(利得は ~10 発散井に集中)'); ax.legend(); ax.grid(alpha=0.3)

    # (3) warp sweep(hgb=0.50 固定)
    ax = fig.add_subplot(2, 3, 3)
    br0 = np.sqrt(G222[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1)); easy = br0 < 8.0
    warps = np.arange(0.0, 0.361, 0.03); raws = []; easys = []
    for wq in warps:
        rest = 1.10 - 0.50 - wq
        w = np.zeros(5); w[IDX['hgb']] = 0.50; w[IDX['warp']] = wq
        w[IDX['pf']] = rest * 0.5; w[IDX['cnn']] = rest * 0.5; w[IDX['pers']] = -0.10
        raws.append(BL.cv_of(G222, n, w)[0])
        sse = S.well_sse(G222, w); easys.append(np.sqrt(sse[easy].sum() / n[easy].sum()))
    ax.plot(warps, raws, 'o-', color='tab:purple', label='全体 raw-CV')
    ax.axvline(0.165, color='green', ls='--', lw=1, label='safe 0.165')
    ax.axvline(0.23, color='red', ls='--', lw=1, label='private 0.23')
    ax.set_xlabel('warp 重み'); ax.set_ylabel('raw-CV', color='tab:purple')
    ax2 = ax.twinx(); ax2.plot(warps, easys, 's--', color='tab:brown', alpha=0.7, label='易井(<8)RMSE')
    ax2.set_ylabel('易井(<8)RMSE', color='tab:brown')
    ax.set_title('warp 露出フロンティア\nCV最適~0.23 / safe 0.165(易harm 最小)'); ax.legend(fontsize=7, loc='upper center'); ax.grid(alpha=0.3)

    # (4) arm CV exp213→exp222
    ax = fig.add_subplot(2, 3, 4)
    arm_cv222 = np.array([BL.cv_of(G222, n, np.eye(5)[i])[0] for i in range(5)])
    arm_cv213 = np.array([BL.cv_of(G213, n, np.eye(5)[i])[0] for i in range(5)])
    x = np.arange(5); wd = 0.38
    ax.bar(x - wd/2, arm_cv213, wd, label='exp213 arm', color='gray')
    ax.bar(x + wd/2, arm_cv222, wd, label='exp222 arm', color='tab:green')
    for i in range(5):
        if abs(arm_cv222[i] - arm_cv213[i]) > 0.01:
            ax.annotate(f'{arm_cv222[i]-arm_cv213[i]:+.2f}', (i, max(arm_cv213[i], arm_cv222[i]) + 0.2),
                        ha='center', fontsize=8, color='red')
    ax.set_xticks(x); ax.set_xticklabels(['pf', 'hgb', 'cnn', 'warp', 'pers']); ax.set_ylim(7, 16)
    ax.set_title('アーム standalone CV\npf 9.58→9.36 / hgb 8.35→8.26(CB)'); ax.legend(); ax.grid(alpha=0.3, axis='y')

    # (5) 操作点 CV+proj バー(exp213 vs exp222 同一重み)
    ax = fig.add_subplot(2, 3, 5)
    pts = {'safe': (7.640, 7.586), 'private': (7.572, 7.540)}
    x = np.arange(2); wd = 0.38
    ax.bar(x - wd/2, [pts['safe'][0], pts['private'][0]], wd, label='exp213(旧アーム)', color='gray')
    ax.bar(x + wd/2, [pts['safe'][1], pts['private'][1]], wd, label='exp222(新アーム)', color='tab:green')
    ax.axhline(7.348, color='blue', ls='--', lw=1, label='exp213 safe 実LB 7.348')
    for i, k in enumerate(['safe', 'private']):
        ax.text(i - wd/2, pts[k][0] + 0.01, f'{pts[k][0]:.3f}', ha='center', fontsize=8)
        ax.text(i + wd/2, pts[k][1] + 0.01, f'{pts[k][1]:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['safe', 'private']); ax.set_ylim(7.2, 7.75)
    ax.set_ylabel('honest CV+proj'); ax.set_title('同一重みでの差替効果\nsafe −0.054 / private −0.032'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

    # (6) 井別 ΔRMSE 分布(safe)
    ax = fig.add_subplot(2, 3, 6)
    dr = np.sqrt(sse222_s / np.maximum(n, 1)) - np.sqrt(sse213_s / np.maximum(n, 1))
    ax.hist(np.clip(dr, -1.5, 1.5), bins=60, color='steelblue', alpha=0.8)
    ax.axvline(0, color='r', lw=1); ax.axvline(np.median(dr), color='k', ls='--', lw=1, label=f'median {np.median(dr):+.3f}')
    n_imp = int((dr < 0).sum())
    ax.set_title(f'井別 ΔRMSE(safe, exp222−exp213)\n改善 {n_imp}/{len(n)} 井(51.6%)、tail が pooled を主導')
    ax.set_xlabel('Δ well-RMSE(負=改善)'); ax.legend(fontsize=8)

    fig.suptitle('exp222 — 差替解析: pf(exp211→exp219 cseg) ⊕ hgb(exp202→exp218 CB)。'
                 'safe honest CV+proj 7.586(exp213 7.640→−0.054)、SHIP-WITH-CAVEAT(利得は薄く tail 集中)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    figp = os.path.join(HERE, 'exp222_swap_analysis.png')
    fig.savefig(figp, dpi=110); print('saved', figp)


if __name__ == '__main__':
    main()
