"""
exp169 Blend C — selector-PF anchor + 崩壊井 UK 救済(ユーザ質問「UK 効いてない?」への回答も兼ねる)。

Blend B(PF-blend anchor)が selector と並んで見えたのは anchor が弱かっただけで UK は効いている。
本スクリプトで (1) UK の寄与分解 (2) selector anchor + UK 救済 = 9.77 を全 fold で確定。

  EXP/exp008/.venv/bin/python EXP/exp169/blendC_selector_uk.py
"""
import numpy as np
import blend_lib6 as L
import blendB_rescue as B


def oof_anchor(D, sig, anchor_w, rescue_w, alpha, folds, tau=1.0):
    G, n = D['G'], D['n']
    sse = np.zeros(D['W']); gall = np.zeros(D['W'])
    for te in sorted(set(folds.tolist())):
        tr = folds != te; teM = folds == te
        mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd; g = np.clip(alpha * (z - tau), 0, 1)
        aw = anchor_w[teM] if anchor_w.ndim == 2 else anchor_w[None, :]   # per-well or 共通
        W = (1 - g)[:, None] * aw + g[:, None] * rescue_w[None, :]
        sse[teM] = L.well_sse(G[teM], W); gall[teM] = g
    return float(np.sqrt(sse.sum() / n.sum())), sse, gall


def main():
    D = L.load()
    G, n = D['G'], D['n']
    sig = B.gate_signal(D, 'dis_base_combined')
    w_sel = np.zeros(L.NA); w_sel[L.IDX['selector']] = 1.0
    w_uk = np.zeros(L.NA); w_uk[L.IDX['uk']] = 1.0
    w_pers = np.zeros(L.NA); w_pers[L.IDX['pers']] = 1.0
    sel = L.arm_pooled(G, n, L.IDX['selector'])
    pf = L.pfblend_pooled(D)
    pf_W = L.pfblend_weights(D)

    # (1) UK の寄与分解: 崩壊井での arm 別 pooled
    mu, sd = sig.mean(), sig.std()
    fire = np.clip(1.0 * ((sig - mu) / sd - 1), 0, 1) > 1e-6
    print(f'== (1) 崩壊{int(fire.sum())}井での arm 別 pooled(UK が救済に値するか)==')
    for nm, w in [('PF-blend', pf_W), ('selector', w_sel), ('base', np.eye(L.NA)[0]),
                  ('uk', w_uk), ('pers', w_pers)]:
        s = L.well_sse(G, w)
        print(f'   {nm:9s} = {np.sqrt(s[fire].sum() / n[fire].sum()):.3f}')

    # (2) rescue 標的 ablation(PF-blend anchor)
    print('\n== (2) rescue 標的 ablation(PF-blend anchor, tw-fold OOF)==')
    folds = L.make_folds(D, 'tw')
    for tgt, w in [('uk', w_uk), ('pers', w_pers)]:
        r, _, _ = oof_anchor(D, sig, pf_W, w, 1.0, folds)
        print(f'   rescue->{tgt:5s}: {r:.4f}  (Δ vs PF-blend {r - pf:+.4f})')

    # (3) Blend C: selector + UK rescue, 全 fold + bootstrap + strata
    print('\n== (3) Blend C = selector + UK rescue(α=1.0)==')
    sel_sse = L.well_sse(G, w_sel)
    for k in ('well', 'tw', 'bank'):
        f = L.make_folds(D, k)
        r, sse, g = oof_anchor(D, sig, w_sel, w_uk, 1.0, f)
        br = L.arm_well_rmse(G, n, 0); em = br < 8
        eh = np.sqrt(sse[em].sum() / n[em].sum()) - np.sqrt(sel_sse[em].sum() / n[em].sum())
        print(f'   {k:5s}-OOF={r:.4f}  (Δ vs selector {r - sel:+.4f})  易harm(vs sel)={eh:+.4f}  #fire={int((g > 1e-6).sum())}')
    r, sse, g = oof_anchor(D, sig, w_sel, w_uk, 1.0, L.make_folds(D, 'tw'))
    tr = B.boot_transfer(sse, sel_sse, n, D['group'])
    print(f'   bootstrap vs selector: P(改善)={tr["p_improve"]:.2f} mean={tr["mean"]:+.3f} p95={tr["p95"]:+.3f}')
    # deploy strata
    z = (sig - mu) / sd; gg = np.clip(1.0 * (z - 1), 0, 1)
    Wd = (1 - gg)[:, None] * w_sel[None, :] + gg[:, None] * w_uk[None, :]
    print('   層別(Blend C vs selector):')
    for (nm, c, rv), (_, _, ra) in zip(L.strata(D, Wd), L.strata(D, w_sel)):
        print(f'     {nm:6s} n={c:4d} selector={ra:7.3f} BlendC={rv:7.3f} Δ={rv - ra:+.3f}')
    print(f'\n   summary: selector {sel:.4f} / PF-blend {pf:.4f} / Blend B 10.1277 / ★Blend C {r:.4f}')


if __name__ == '__main__':
    main()
