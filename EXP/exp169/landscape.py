"""
exp169 Phase1 — ブレンド地形。単一 arm / PF-blend / 各種 affine 大域最適 / per-well oracle 天井 /
leak-free 不一致信号の判別力(AUC)を出す。まず parity(単一 arm が exp166 と一致)を確認。

  EXP/exp008/.venv/bin/python EXP/exp169/landscape.py
"""
import os
import numpy as np
import blend_lib6 as L

HERE = os.path.dirname(os.path.abspath(__file__))

# 大域 affine を測る arm 部分集合(名前)
SUBSETS = {
    'pers+uk            (uk only, last anchor)':      ['pers', 'uk'],
    'pers+base':                                      ['pers', 'base'],
    'pers+selector+uk   (exp041 analog)':             ['pers', 'selector', 'uk'],
    'pers+base+uk':                                   ['pers', 'base', 'uk'],
    'pers+combined+uk':                               ['pers', 'combined', 'uk'],
    'pers+base+combined+uk':                          ['pers', 'base', 'combined', 'uk'],
    'pers+base+combined+beam+uk (all PF+uk)':         ['pers', 'base', 'combined', 'beam', 'uk'],
    'pers+selector+beam+uk':                          ['pers', 'selector', 'beam', 'uk'],
    'ALL6':                                           list(L.ARMS),
}


def auc(score, label):
    """label(1=positive) を score 昇順で判別する AUC。"""
    from scipy.stats import rankdata
    m = np.isfinite(score) & np.isfinite(label)
    s, y = score[m], label[m].astype(int)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    D = L.load()
    G, n = D['G'], D['n']
    print(f'wells={D["W"]}  pts={D["Ntot"]}\n')

    print('== single arm pooled (parity vs exp166) ==')
    exp166 = dict(base=10.7248, combined=10.5195, beam=15.6972, selector=10.1683,
                  pers=15.9099, uk=10.6414)
    for a in L.ARMS:
        p = L.arm_pooled(G, n, L.IDX[a])
        ref = exp166[a]
        print(f'  {a:9s} = {p:8.4f}   (exp166 {ref:8.4f}, Δ {p - ref:+.4f})')

    print(f'\nPF-blend (exp168 2-blend, base+combined gate, deploy μ,σ,α) = '
          f'{L.pfblend_pooled(D):.4f}   (exp168 honest ~10.46)')

    print('\n== 大域 affine 最適 (Σw=1) : closed-form(自由) と box[-0.5,1.5] ==')
    print(f'  {"subset":48s} {"free":>8s} {"box":>8s}   weights(box)')
    for name, sub in SUBSETS.items():
        w_free = L.global_affine(G, subset=sub)
        w_box = L.global_affine(G, subset=sub, lo=-0.5, hi=1.5)
        pf = L.pooled(G, n, w_free); pb = L.pooled(G, n, w_box)
        ws = '  '.join(f'{a}:{w_box[L.IDX[a]]:+.2f}' for a in sub)
        print(f'  {name:48s} {pf:8.4f} {pb:8.4f}   {ws}')

    print('\n== per-well oracle affine 天井 (truth を覗く, box[-0.5,1.5]) ==')
    for name, sub in [('pers+base+combined+beam+uk', ['pers', 'base', 'combined', 'beam', 'uk']),
                      ('pers+selector+uk', ['pers', 'selector', 'uk']),
                      ('ALL6', list(L.ARMS))]:
        _, po = L.oracle_affine(D, sub)
        print(f'  {name:32s} oracle = {po:.4f}')

    print('\n== leak-free 不一致信号の判別力 (AUC) ==')
    # collapse label: base per-well RMSE > 18 (難/発散). rescue label: base>18 かつ uk がそこで base より良い
    br = L.arm_well_rmse(G, n, L.IDX['base'])
    ur = L.arm_well_rmse(G, n, L.IDX['uk'])
    collapse = (br > 18).astype(int)
    uk_rescues = ((br > 18) & (ur < br - 2)).astype(int)  # base 崩壊 & uk が明確に良い
    F = L.leakfree_features(D)
    for sig in ['dis_base_uk', 'dis_base_combined', 'dis_combined_uk', 'dis_selector_uk',
                'dis_base_pers', 'spread_all']:
        s = F[sig]
        print(f'  {sig:22s} AUC(collapse>18)={auc(s, collapse):.3f}  AUC(uk-rescues)={auc(s, uk_rescues):.3f}')
    # PF-blend vs uk 不一致(rescue gate の主信号候補)
    dpu = L.dis(G, n, L.IDX['base'], L.IDX['uk'])  # base≈PF-blend の代理
    print(f'  {"dis(base,uk) [gate cand]":22s} AUC(collapse>18)={auc(dpu, collapse):.3f}  '
          f'AUC(uk-rescues)={auc(dpu, uk_rescues):.3f}')

    print(f'\n  #collapse(base>18)={int(collapse.sum())}  #uk-rescues={int(uk_rescues.sum())}  of {D["W"]}')


if __name__ == '__main__':
    main()
