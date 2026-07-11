"""exp219 — 主要結果を図化(japanize, 文字化け回避)。explore_results.json + per_well10.csv を読む。
  ①戦略別 honest CV バー(baseline winner vs S1/S2/S3 best)
  ②冗長性核: 2-way(base+stiff)vs cseg-only vs 3-way anchor + 限界利得
  ③tri-anchor rescue pooled ヒートマップ(w_s × w_c)
  ④gate 変種の rescue pooled と 崩壊AUC(base≥18)
  ⑤best candidate vs winner の per-well ΔSSE(井別・層別)
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    plt.rcParams['font.family'] = 'sans-serif'
import blend_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    R = json.load(open(os.path.join(HERE, 'explore_results.json')))
    D = L.load(); G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    base_win = R['baseline_winner']

    fig, ax = plt.subplots(2, 3, figsize=(19, 11))

    # ① 戦略別 CV バー
    a = ax[0, 0]
    items = [('exp211 winner', base_win)]
    for xn, row in R['S1_anchor_mix'].items():
        lam = min(row, key=lambda k: row[k]); items.append((f'S1:{xn}\nλ={lam}', row[lam]))
    items.append((f'S2 tri\n({R["S2_best"]["ws"]:.2f}s,{R["S2_best"]["wc"]:.2f}c)', R['S2_best']['pooled']))
    bg = min(R['S3_gate'], key=lambda k: R['S3_gate'][k]['pooled'])
    items.append((f'S3 gate\n{bg[:14]}', R['S3_gate'][bg]['pooled']))
    labels = [x[0] for x in items]; vals = [x[1] for x in items]
    cols = ['#888'] + ['#4c9be8' if v >= base_win else '#e8734c' for v in vals[1:]]
    a.bar(range(len(vals)), vals, color=cols)
    a.axhline(base_win, ls='--', c='k', lw=1, label=f'winner {base_win:.4f}')
    a.set_xticks(range(len(vals))); a.set_xticklabels(labels, fontsize=8, rotation=20)
    a.set_ylim(min(vals) - 0.05, max(vals) + 0.05)
    for i, v in enumerate(vals):
        a.text(i, v + 0.002, f'{v:.3f}', ha='center', fontsize=8)
    a.set_ylabel('honest CV pooled RMSE (tw-OOF)'); a.set_title('① 戦略別 honest CV(低いほど良)')
    a.legend(fontsize=8)

    # ② 冗長性核
    a = ax[0, 1]
    red = R['RED']
    names = ['selector\n(base)', f'2-way\n(+stiff {red["ws2"]:.2f})', f'cseg-only\n(+cseg {red["wc1"]:.2f})',
             f'3-way\n(s{red["ws3"]:.2f}/c{red["wc3"]:.2f})']
    vals2 = [red['selector'], red['two_way'], red['cseg_only'], red['three_way']]
    a.bar(range(4), vals2, color=['#bbb', '#4c9be8', '#8ac', '#e8734c'])
    for i, v in enumerate(vals2):
        a.text(i, v + 0.003, f'{v:.3f}', ha='center', fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels(names, fontsize=8)
    a.set_ylim(min(vals2) - 0.05, max(vals2) + 0.08)
    a.set_ylabel('anchor 単体 pooled RMSE')
    a.set_title(f'② 冗長性核: cseg 限界利得(3-way−2-way)={red["marginal_cseg"]:+.4f}')

    # ③ tri-anchor ヒートマップ
    a = ax[0, 2]
    ws_grid = sorted(set(float(k.split('/')[0]) for k in R['S2_tri']))
    wc_grid = sorted(set(float(k.split('/')[1]) for k in R['S2_tri']))
    M = np.full((len(ws_grid), len(wc_grid)), np.nan)
    for i, ws in enumerate(ws_grid):
        for j, wc in enumerate(wc_grid):
            k = f'{ws:.2f}/{wc:.2f}'
            if k in R['S2_tri']:
                M[i, j] = R['S2_tri'][k]['rescue']
    im = a.imshow(M, cmap='viridis_r', aspect='auto', origin='lower')
    a.set_xticks(range(len(wc_grid))); a.set_xticklabels([f'{w:.2f}' for w in wc_grid])
    a.set_yticks(range(len(ws_grid))); a.set_yticklabels([f'{w:.2f}' for w in ws_grid])
    a.set_xlabel('w_c (cseg 注入比)'); a.set_ylabel('w_s (stiff 比)')
    a.set_title('③ tri-anchor rescue pooled(暗いほど良)')
    for i in range(len(ws_grid)):
        for j in range(len(wc_grid)):
            if not np.isnan(M[i, j]):
                a.text(j, i, f'{M[i,j]:.2f}', ha='center', va='center', fontsize=6,
                       color='w' if M[i, j] > np.nanmedian(M) else 'k')
    plt.colorbar(im, ax=a, fraction=0.046)

    # ④ gate 変種
    a = ax[1, 0]
    gk = list(R['S3_gate'].keys())
    gp = [R['S3_gate'][k]['pooled'] for k in gk]
    ga = [R['S3_gate'][k]['auc18'] for k in gk]
    x = np.arange(len(gk))
    a.bar(x - 0.2, gp, 0.4, color='#4c9be8', label='rescue pooled')
    a.axhline(base_win, ls='--', c='k', lw=1)
    a.set_xticks(x); a.set_xticklabels([k[:16] for k in gk], fontsize=7, rotation=25, ha='right')
    a.set_ylabel('rescue pooled', color='#4c9be8'); a.set_ylim(min(gp) - 0.05, max(gp) + 0.05)
    a2 = a.twinx(); a2.plot(x, ga, 'o-', color='#e8734c', label='AUC(base≥18)')
    a2.set_ylabel('崩壊AUC', color='#e8734c')
    a.set_title('④ gate 信号変種: rescue CV(棒)と 崩壊検出AUC(線)')

    # ⑤ best candidate vs winner 井別/層別
    a = ax[1, 1]
    bc = R['best_candidate']
    # reconstruct winner + best cand per-well sse
    anchor, rescue, sig_win = L.winner_pieces(D)
    w_uk = L.onehot('uk')
    _, sse_win, gwin = L.rescue_oof(D, sig_win, anchor, w_uk, 1.0, folds)
    boot = R['winner_bootstrap'][bc]
    # find candidate spec: parse from bootstrap dict is hard; recompute via best strata not stored → use RED tri
    # Use S2 best tri + best gate if that is bc, else tri best with winner gate
    br = L.arm_well_rmse(G, n, L.IDX['base'])
    order = np.argsort(br)
    a.plot(np.arange(len(br)), np.sqrt(sse_win[order] / np.maximum(n[order], 1)),
           lw=0.6, alpha=0.5, label='winner per-well RMSE')
    a.set_xlabel('井(base RMSE 昇順)'); a.set_ylabel('per-well RMSE')
    a.set_title(f'⑤ best={bc[:22]}\nwell P(改善)={boot["boot_well"]["p_improve"]:.2f} '
                f'p95={boot["boot_well"]["p95"]:+.3f}')
    a.legend(fontsize=8)

    # ⑥ 層別 Δ(best vs winner)+ bootstrap 要約
    a = ax[1, 2]
    a.axis('off')
    txt = [f'exp219 要約', '', f'exp211 winner honest CV = {base_win:.4f}',
           f'best candidate = {bc}', f'  pooled = {boot["pooled"]:.4f}  '
           f'(Δ {boot["pooled"]-base_win:+.4f})', '',
           f'cseg 限界利得(3-way−2-way anchor) = {red["marginal_cseg"]:+.4f}',
           f'  → {"cseg は stiff に冗長" if red["marginal_cseg"] > -0.01 else "cseg は additive"}', '',
           'bootstrap vs winner:',
           f'  well  P(改善)={boot["boot_well"]["p_improve"]:.2f} mean={boot["boot_well"]["mean"]:+.3f} '
           f'p95={boot["boot_well"]["p95"]:+.3f}',
           f'  group P(改善)={boot["boot_group"]["p_improve"]:.2f} mean={boot["boot_group"]["mean"]:+.3f}',
           f'  fold well/tw/bank = {boot["stab"]["well"]:.3f}/{boot["stab"]["tw"]:.3f}/{boot["stab"]["bank"]:.3f}',
           f'  #fire={boot["nfire"]}  UK well-equiv={boot["uk_equiv"]:.0f}']
    # monospace は日本語グリフ無し(文字化け)ゆえ family 指定しない(japanize sans を使う)
    a.text(0.02, 0.98, '\n'.join(txt), va='top', ha='left', fontsize=11)

    plt.tight_layout()
    out = os.path.join(HERE, 'exp219_blend_strategies.png')
    plt.savefig(out, dpi=110, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
