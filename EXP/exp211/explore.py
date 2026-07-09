"""
exp211 — decorr-PF blend を exp169 Blend C に組み込むブレンド方法の網羅探索(PF 再実行ゼロ)。

exp169 Blend C = selector-PF anchor + 崩壊井 UK 救済(gate=dis_base_combined, α=1.0, τ=1.0)= honest 9.7727。
本 exp では decorr blend(exp201: 0.65 base + 0.35 stiff)を以下の色々な形で注入し honest CV を比較:
  A) anchor 品質単体(rescue 無し): selector vs selector_decorr(r) vs decorr_blend(r_s)
  B) ★ユーザ仮説: Blend C の anchor を selector_decorr(r) に置換 + 同じ UK 救済
  C) 別 anchor + UK 救済: decorr_blend, base, PF-blend
  D) gate 信号変種(dis_base_combined / dis_decorr_combined / dis_base_stiff)
  E) global affine landscape(decorr arm を含む subset)
  F) 非冗長性: Blend C に stiff/decorr を追加 arm として上乗せ(writeup Lesson7 検証)
  → 勝者を bootstrap(well/group)+ strata + 図で確定。

判定軸 = honest CV(773 フル, CLAUDE.md 鉄則)。thin-tail は bootstrap で評価
([[feedback-thin-tail-is-variance-not-zero-expectation]])。
"""
import os
import json
import numpy as np
import blend_lib8 as L

HERE = os.path.dirname(os.path.abspath(__file__))
PRIMARY_FOLD = 'tw'   # conservative typewell-group fold(exp169 と同じ主指標)


def main():
    D = L.load()
    G, n = D['G'], D['n']
    R = {}   # results
    print(f'=== exp211 explore | wells={D["W"]} pts={D["Ntot"]} ===\n')

    # ---- parity anchors ----
    print('-- 単一 arm pooled(パリティ)--')
    for a in L.ARMS:
        print(f'   {a:16s} = {L.arm_pooled(G, n, L.IDX[a]):.4f}')
    decorr = L.decorr_vec(L.DECORR_R)
    print(f'   decorr_blend(0.65/0.35) = {L.pooled(G, n, decorr):.4f}  (exp201 anchor 10.5480)')
    pfW = L.pfblend_weights(D)
    print(f'   PF-blend(exp168 2-blend) = {L.pooled(G, n, pfW):.4f}  (exp169 anchor 10.4696)')

    w_sel = L.onehot('selector'); w_uk = L.onehot('uk'); w_pers = L.onehot('pers')
    sel_pooled = L.arm_pooled(G, n, L.IDX['selector'])
    sel_sd_pooled = L.arm_pooled(G, n, L.IDX['selector_decorr'])
    R['anchors'] = dict(base=L.arm_pooled(G, n, 0), combined=L.arm_pooled(G, n, 1),
                        selector=sel_pooled, selector_decorr035=sel_sd_pooled,
                        decorr_blend=L.pooled(G, n, decorr), pfblend=L.pooled(G, n, pfW),
                        stiff=L.arm_pooled(G, n, L.IDX['stiff']), uk=L.arm_pooled(G, n, 5))

    sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])          # exp169/exp168 gate
    folds = L.make_folds(D, PRIMARY_FOLD)

    # baseline Blend C parity (selector + UK rescue)
    bc_pooled, bc_sse, _ = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds)
    print(f'\n-- baseline Blend C(selector+UK rescue, gate=dis_base_combined)= {bc_pooled:.4f}  (exp169: 9.7727) --')
    R['blendC_baseline'] = bc_pooled

    # =============================================================== A) anchor quality
    print('\n== A) anchor 品質(rescue 無し, 直接 pooled)==')
    print(f'   selector                 = {sel_pooled:.4f}')
    rs_grid = [0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    A_sd = {}
    for r in rs_grid:
        p = L.pooled(G, n, L.selector_decorr_vec(r))
        A_sd[r] = p
        print(f'   selector_decorr(r={r:.2f})    = {p:.4f}   (Δ vs selector {p - sel_pooled:+.4f})')
    A_dc = {}
    print('   -- decorr_blend(base+stiff) 単体 --')
    for rsw in [0.20, 0.30, 0.35, 0.45, 0.55]:
        p = L.pooled(G, n, L.decorr_vec(rsw))
        A_dc[rsw] = p
        print(f'   decorr_blend(stiff={rsw:.2f}) = {p:.4f}')
    R['A_selector_decorr'] = A_sd; R['A_decorr_blend'] = A_dc
    r_best_sd = min(A_sd, key=A_sd.get)

    # =============================================================== B) user hypothesis
    print('\n== B) ★ユーザ仮説: Blend C anchor = selector_decorr(r) + UK 救済(gate=dis_base_combined)==')
    B_res = {}
    for r in rs_grid:
        aw = L.selector_decorr_vec(r)
        p, sse, g = L.rescue_oof(D, sig_bc, aw, w_uk, 1.0, folds)
        B_res[r] = p
        print(f'   anchor=selector_decorr(r={r:.2f}) + UK = {p:.4f}   (Δ vs Blend C {p - bc_pooled:+.4f})')
    R['B_selector_decorr_rescue'] = B_res
    r_star = min(B_res, key=B_res.get)
    print(f'   → 最良 r={r_star:.2f}: {B_res[r_star]:.4f}')

    # =============================================================== C) alt anchors + UK rescue
    print('\n== C) 別 anchor + UK 救済(gate=dis_base_combined)==')
    C_res = {}
    for nm, aw in [('base', L.onehot('base')), ('decorr_blend', decorr),
                   ('pfblend', pfW), ('selector', w_sel)]:
        p, _, _ = L.rescue_oof(D, sig_bc, aw, w_uk, 1.0, folds)
        C_res[nm] = p
        print(f'   anchor={nm:14s} + UK = {p:.4f}')
    R['C_alt_anchor_rescue'] = C_res

    # =============================================================== D) gate signal variants (best anchor)
    print(f'\n== D) gate 信号変種(anchor=selector_decorr(r={r_star:.2f}))==')
    aw_star = L.selector_decorr_vec(r_star)
    # dis_decorr_combined: decorr blend vs combined の内部不一致(= base を decorr に置換した gate)
    sig_dc = L.dis_w(G, n, decorr, L.onehot('combined'))
    sig_bs = L.dis(G, n, L.IDX['base'], L.IDX['stiff'])
    D_res = {}
    for nm, sig in [('dis_base_combined', sig_bc), ('dis_decorr_combined', sig_dc),
                    ('dis_base_stiff', sig_bs)]:
        p, _, _ = L.rescue_oof(D, sig, aw_star, w_uk, 1.0, folds)
        D_res[nm] = p
        print(f'   gate={nm:20s} = {p:.4f}')
    R['D_gate_variants'] = D_res

    # =============================================================== E) global affine landscapes
    print('\n== E) global affine landscape(in-sample & tw-OOF）==')
    subsets = {
        'pers+selector+uk (exp169)': ['pers', 'selector', 'uk'],
        'pers+selector_decorr+uk': ['pers', 'selector_decorr', 'uk'],
        'pers+combined+uk (exp169)': ['pers', 'combined', 'uk'],
        'pers+base+stiff+combined+uk': ['pers', 'base', 'stiff', 'combined', 'uk'],
        'pers+selector+selector_decorr+uk': ['pers', 'selector', 'selector_decorr', 'uk'],
        'ALL8': L.ARMS,
    }
    E_res = {}
    for nm, sub in subsets.items():
        w = L.global_affine(G, subset=sub, lo=-0.5, hi=1.5)
        ins = L.pooled(G, n, w)
        # tw-OOF: fit on train folds, eval on test (affine の固定重みなので簡易 OOF)
        oof_sse = np.zeros(D['W'])
        for te in sorted(set(folds.tolist())):
            tr = folds != te
            wf = L.global_affine(G[tr], subset=sub, lo=-0.5, hi=1.5)
            oof_sse[folds == te] = L.well_sse(G[folds == te], wf)
        oof = float(np.sqrt(oof_sse.sum() / n.sum()))
        E_res[nm] = dict(insample=ins, oof=oof, w={a: float(w[L.IDX[a]]) for a in sub})
        print(f'   {nm:34s} in={ins:.4f}  tw-OOF={oof:.4f}')
    R['E_global_affine'] = E_res

    # =============================================================== F) non-redundancy: extra arm on Blend C
    print('\n== F) 非冗長性: Blend C に decorr/stiff を追加 arm として上乗せ(小重み掃引)==')
    # Blend C の per-well 重み(anchor=selector, gate rescue→uk)を作り、そこへ (stiff-base) 方向を注入
    _, _, gC = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds)
    W_bc = (1 - gC)[:, None] * w_sel[None, :] + gC[:, None] * w_uk[None, :]   # (W,NA)
    F_res = {}
    d_dir = L.decorr_vec(1.0) - L.decorr_vec(0.0)   # = stiff - base 方向
    for eps in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        W2 = W_bc + eps * d_dir[None, :]            # Σw 保存(方向は Σ=0)
        p = L.pooled(G, n, W2)
        F_res[eps] = p
        print(f'   Blend C + {eps:.2f}*(stiff-base) = {p:.4f}   (Δ {p - bc_pooled:+.4f})')
    R['F_extra_arm'] = F_res

    # =============================================================== WINNER + bootstrap + strata
    # 候補: baseline Blend C / B 最良 / D 最良 gate / E 最良 OOF
    print('\n== WINNER 選定 + bootstrap(vs baseline Blend C)==')
    cands = {'blendC_baseline': (bc_pooled, w_sel, sig_bc, 'selector')}
    cands['B_sd_rstar'] = (B_res[r_star], aw_star, sig_bc, f'selector_decorr(r={r_star:.2f})')
    best_gate = min(D_res, key=D_res.get)
    sig_best = {'dis_base_combined': sig_bc, 'dis_decorr_combined': sig_dc, 'dis_base_stiff': sig_bs}[best_gate]
    cands['D_bestgate'] = (D_res[best_gate], aw_star, sig_best, f'selector_decorr(r={r_star:.2f})+{best_gate}')

    # baseline sse for bootstrap ref
    _, ref_sse, _ = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds)
    boot = {}
    for k, (val, aw, sig, desc) in cands.items():
        _, sse_k, gk = L.rescue_oof(D, sig, aw, w_uk, 1.0, folds)
        # stability across folds
        stab = {}
        for fk in ('well', 'tw', 'bank'):
            f = L.make_folds(D, fk)
            pv, _, _ = L.rescue_oof(D, sig, aw, w_uk, 1.0, f)
            stab[fk] = pv
        bt_well = L.boot_transfer(sse_k, ref_sse, n, None)
        bt_grp = L.boot_transfer(sse_k, ref_sse, n, D['group'])
        boot[k] = dict(desc=desc, pooled=val, stab=stab,
                       boot_well=bt_well, boot_group=bt_grp)
        print(f'   {k:18s} {desc:42s} pooled={val:.4f}  '
              f'well/tw/bank={stab["well"]:.3f}/{stab["tw"]:.3f}/{stab["bank"]:.3f}')
        print(f'       vs Blend C: well P(改善)={bt_well["p_improve"]:.2f} mean={bt_well["mean"]:+.3f} p95={bt_well["p95"]:+.3f} | '
              f'group P={bt_grp["p_improve"]:.2f} mean={bt_grp["mean"]:+.3f}')
    R['winner_bootstrap'] = boot

    # strata for B winner vs baseline
    print('\n== strata: B 最良(selector_decorr rescue)vs baseline Blend C ==')
    _, _, gW = L.rescue_oof(D, sig_bc, aw_star, w_uk, 1.0, folds)
    W_win = (1 - gW)[:, None] * aw_star[None, :] + gW[:, None] * w_uk[None, :]
    W_base = (1 - gC)[:, None] * w_sel[None, :] + gC[:, None] * w_uk[None, :]
    for (nm, c, rv), (_, _, ra) in zip(L.strata(D, W_win), L.strata(D, W_base)):
        print(f'   {nm:6s} n={c:4d} BlendC={ra:7.3f} B-win={rv:7.3f} Δ={rv - ra:+.3f}')

    with open(os.path.join(HERE, 'explore_results.json'), 'w') as f:
        json.dump(R, f, indent=2, default=float)
    print('\nsaved -> explore_results.json')
    return R


if __name__ == '__main__':
    main()
