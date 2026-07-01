"""exp168 図: (1) ブレンド地形+gate の効き / (2) arm の得意不得意と使い分け。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import blend_lib as B
import final_gate as fg     # module import で Gram ロード済(BASE, oof_for_alpha, base_w 等)

HERE = B.HERE
D = B.load(); G, n = D['G'], D['n']
base_w = fg.base_w
L = np.load(os.path.join(HERE, 'landscape.npz'))
F = np.load(os.path.join(HERE, 'final_gate.npz'))

ARMN = ['base', 't8', 'combined', 'kde']
COL = {'base': '#444', 't8': '#1f77b4', 'combined': '#2ca02c', 'kde': '#d62728', 'gate': '#9467bd'}
BANDS = [('易<8', base_w < 8), ('8-12', (base_w >= 8) & (base_w < 12)),
         ('12-18', (base_w >= 12) & (base_w < 18)), ('18-30', (base_w >= 18) & (base_w < 30)),
         ('発散>30', base_w >= 30)]


def arm_strata(a):
    return [np.sqrt(G[m, a, a].sum() / n[m].sum()) for _, m in BANDS]


# =========================================================== Figure 1
def fig1():
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle('exp168 — base/t8/combined/kde の per-well leak-free ブレンド gate', fontsize=15, y=0.99)

    # (a) easy-harm ↔ ALL フロンティア
    a = ax[0, 0]
    alphas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
    harms, alls = [], []
    for al in alphas:
        oof, _ = fg.oof_for_alpha(al); s = fg.strata(oof)
        harms.append(s['easy'] - fg.BASE['easy']); alls.append(s['ALL'])
    a.plot(harms, alls, '-o', color=COL['gate'], label='gate(α掃引, OOF)', zorder=3)
    irec = alphas.index(0.2)
    a.scatter([harms[irec]], [alls[irec]], s=220, marker='*', color='gold',
              edgecolor='k', zorder=5, label='推奨 α=0.2')
    # 基準点
    a.scatter([0], [fg.BASE['ALL']], s=80, color=COL['base'], zorder=4)
    a.annotate('base', (0, fg.BASE['ALL']), textcoords='offset points', xytext=(6, 4))
    for arm, nm in [(2, 'combined'), (3, 'kde')]:
        w = np.zeros(4); w[arm] = 1; s = fg.strata(B.well_sse(G, w))
        a.scatter([s['easy'] - fg.BASE['easy']], [s['ALL']], s=80, color=COL[nm], zorder=4)
        a.annotate(nm, (s['easy'] - fg.BASE['easy'], s['ALL']), textcoords='offset points', xytext=(6, -2))
    gw = L['global_w']; s = fg.strata(B.well_sse(G, gw))
    a.scatter([s['easy'] - fg.BASE['easy']], [s['ALL']], s=110, marker='s', color='tab:orange', zorder=4)
    a.annotate('global固定blend\n(原則違反)', (s['easy'] - fg.BASE['easy'], s['ALL']),
               textcoords='offset points', xytext=(-72, -2), fontsize=9, color='tab:orange')
    a.axvline(0, color='gray', ls=':', lw=1)
    a.set_xlabel('易井(<8)harm (ft, →右=易井を悪化)'); a.set_ylabel('全 773 honest CV (ft)')
    a.set_title('(a) easy-harm ↔ ALL フロンティア\n推奨= 易 harm≈0 を保つ最大 rescue'); a.legend(fontsize=9); a.grid(alpha=.3)

    # (b) 難易度層別: base vs gate
    a = ax[0, 1]
    oof, _ = fg.oof_for_alpha(0.2)
    gate_st = [np.sqrt(oof[m].sum() / n[m].sum()) for _, m in BANDS]
    base_st = arm_strata(0)
    x = np.arange(len(BANDS)); w = 0.38
    a.bar(x - w/2, base_st, w, color=COL['base'], label='base')
    a.bar(x + w/2, gate_st, w, color=COL['gate'], label='gate(α=0.2 OOF)')
    for i, (b, g_) in enumerate(zip(base_st, gate_st)):
        a.annotate(f'{g_-b:+.2f}', (i, max(b, g_)), textcoords='offset points', xytext=(0, 3),
                   ha='center', fontsize=8, color='darkred' if g_ > b else 'darkgreen')
    a.set_xticks(x); a.set_xticklabels([f'{nm}\n{int(m.sum())}井' for nm, m in BANDS])
    a.set_ylabel('層別 pooled RMSE (ft)')
    a.set_title('(b) 難易度層別: 易井は不変, 崩壊井で改善\n(易<8: harm≈0 / 発散>30: −2.2ft)'); a.legend(); a.grid(alpha=.3, axis='y')

    # (c) leak-free 信号の判別力(AUC)
    a = ax[1, 0]
    from analyze_landscape import auc
    feats = B.leakfree_features(D)
    lab_div = base_w >= 30; comb_w = B.arm_well_rmse(G, n, 2); lab_resc = (base_w - comb_w) >= 3.0
    sigs = ['dis_base_combined', 'spread4', 'dis_base_kde', 'dis_base_t8']
    sname = ['dis(base,comb)', 'spread4', 'dis(base,kde)', 'dis(base,t8)']
    au_r = [auc(feats[s], lab_resc) for s in sigs]
    au_d = [auc(feats[s], lab_div) for s in sigs]
    # geometry baseline
    sname += ['z_span', 'n_eval']; au_r += [auc(D['z_span'], lab_resc), auc(n.astype(float), lab_resc)]
    au_d += [auc(D['z_span'], lab_div), auc(n.astype(float), lab_div)]
    y = np.arange(len(sname)); w = 0.38
    a.barh(y + w/2, au_r, w, color='tab:green', label='combined 救済(≥3ft)を予測')
    a.barh(y - w/2, au_d, w, color='tab:red', label='発散(>30)を予測')
    a.axvline(0.5, color='gray', ls=':'); a.set_yticks(y); a.set_yticklabels(sname)
    a.set_xlabel('AUC'); a.set_xlim(0.4, 1.0)
    a.set_title('(c) leak-free 信号は崩壊/救済を当てられる\narm 不一致は AUC 0.94-0.98(幾何は無力 ≈0.5)')
    a.legend(fontsize=9, loc='lower right'); a.grid(alpha=.3, axis='x')

    # (d) per-well: base 難度 vs gate g(発火は崩壊井のみ)
    a = ax[1, 1]
    gdep = F['g_dep']
    sc = a.scatter(base_w, gdep, c=feats['dis_base_combined'], cmap='viridis', s=18, alpha=.7)
    a.axvline(8, color='gray', ls=':'); a.set_xscale('log')
    a.set_xlabel('base per-well RMSE (ft, log)'); a.set_ylabel('gate g (rescue 強度, deploy)')
    a.set_title(f'(d) gate は崩壊井でのみ発火\ng>0: {int((gdep>0).sum())}/{len(gdep)}井(易井<8 は {int((gdep[base_w<8]>0).sum())}井のみ)')
    plt.colorbar(sc, ax=a, label='dis(base,combined)')
    a.grid(alpha=.3)

    fig.tight_layout(rect=[0, 0, 1, 0.975])
    p = os.path.join(HERE, 'fig_blend_gate.png'); fig.savefig(p, dpi=110); print('wrote', p)


# =========================================================== Figure 2
def fig2():
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('exp168 — 4 arm の得意不得意と「いつどれを使うか」', fontsize=15)

    # (a) arm RMSE by 難易度層(どの難度でどの arm が効くか)
    a = ax[0]
    x = np.arange(len(BANDS))
    for arm, nm in enumerate(ARMN):
        a.plot(x, arm_strata(arm), '-o', color=COL[nm], label=nm)
    oof, _ = fg.oof_for_alpha(0.2)
    a.plot(x, [np.sqrt(oof[m].sum() / n[m].sum()) for _, m in BANDS], '-D', color=COL['gate'],
           lw=2.5, label='gate(本exp)')
    a.set_xticks(x); a.set_xticklabels([nm for nm, _ in BANDS])
    a.set_ylabel('層別 pooled RMSE (ft)'); a.set_xlabel('base 難易度層')
    a.set_title('(a) 難度ごとの arm 成績\n易=base最良 / 崩壊=combined,kde が救済'); a.legend(); a.grid(alpha=.3)

    # (b) Δ vs base ヒートマップ(arm × 層)= 使い分けの根拠
    a = ax[1]
    base_st = np.array(arm_strata(0))
    M = []
    for arm in range(4):
        M.append(np.array(arm_strata(arm)) - base_st)
    M = np.array(M)
    im = a.imshow(M, cmap='RdYlGn_r', aspect='auto', vmin=-3, vmax=1.2)
    a.set_xticks(range(len(BANDS))); a.set_xticklabels([nm for nm, _ in BANDS])
    a.set_yticks(range(4)); a.set_yticklabels(ARMN)
    for i in range(4):
        for j in range(len(BANDS)):
            a.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center',
                   color='white' if abs(M[i, j]) > 1.5 else 'black', fontsize=9)
    a.set_title('(b) 各 arm の Δ vs base(緑=改善, 赤=悪化)\n→ base=易井, combined/kde=崩壊井, t8≈中立')
    plt.colorbar(im, ax=a, label='Δ RMSE vs base (ft)')
    # 使い分けテキスト
    fig.text(0.5, -0.02,
             '使い分け: 易井(arms一致)=base / 崩壊井(arms乖離)=combined(安全)+kde(同一gateで共発火→易井に触れず) / t8=本blendでは冗長',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    p = os.path.join(HERE, 'fig_usecases.png'); fig.savefig(p, dpi=110, bbox_inches='tight'); print('wrote', p)


if __name__ == '__main__':
    fig1(); fig2()
