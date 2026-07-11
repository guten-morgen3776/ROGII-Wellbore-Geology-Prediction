"""
exp219 — C_segment_pf(exp212 軸C)を exp211 winner(selector_decorr anchor + dis(decorr,combined)
gate + UK 崩壊救済, honest 9.5710 / public LB 8.271)へ組み込む最適ブレンド戦略の網羅探索(PF 再実行ゼロ)。

判定軸 = honest CV(773 フル, tw-group fold 主指標)。中心の問い =
  「cseg は winner に既に入っている stiff の上に、更に何かを足すか(非冗長性)?」
  exp212 敵対検証は "cseg は exp201/203 の stiffening 再パラメータ化ゆえ冗長公算" と警告 → ここで直接測る。

戦略:
  S1  最終 anchor mix     : anchor=(1-λ)·selector_decorr + λ·{cseg | selector_cseg}, winner gate+UK
  S2  tri-decorr anchor   : selector base_s → w_b·base+w_s·stiff+w_c·Cseg(w_c=cseg 注入比)
  S3  gate 変種(cseg)    : dis(cseg,combined)/dis(tri,combined) 等が崩壊検出をより綺麗にするか(AUC)
  S4  global affine       : cseg/selector_cseg を含む subset の affine 上界 + 重み(冗長性)
  S5  非冗長 extra-arm     : winner に (cseg-base)/(selector_cseg-selector) 方向を微小注入
  RED 冗長性核            : 2-way(base+stiff)vs 3-way(+cseg)anchor の限界利得 = cseg 固有価値
  → 勝者を bootstrap(well/group)+ strata + fold 安定性 + block-HO で確定。
"""
import os
import json
import numpy as np
import blend_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
PRIMARY_FOLD = 'tw'


def auc_collapse(sig, br, thr=18.0):
    """崩壊(base≥thr)を sig がどれだけ分離するか(AUC, leak-free 信号)。"""
    y = (br >= thr).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    order = np.argsort(sig)
    ranks = np.empty(len(sig)); ranks[order] = np.arange(1, len(sig) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    D = L.load()
    G, n = D['G'], D['n']
    folds = L.make_folds(D, PRIMARY_FOLD)
    br = L.arm_well_rmse(G, n, L.IDX['base'])
    R = {}
    print(f'=== exp219 explore | wells={D["W"]} pts={D["Ntot"]} ===\n')

    # ---- parity ----
    print('-- 単一 arm pooled(パリティ)--')
    for a in L.ARMS:
        print(f'   {a:16s} = {L.arm_pooled(G, n, L.IDX[a]):.4f}')
    assert abs(L.arm_pooled(G, n, 0) - 10.7248) < 1e-3, 'base parity fail'
    assert abs(L.arm_pooled(G, n, L.IDX["cseg"]) - 10.68195) < 2e-3, 'cseg parity fail'
    R['arm_pooled'] = {a: L.arm_pooled(G, n, L.IDX[a]) for a in L.ARMS}

    # ---- baseline: exp211 winner ----
    anchor, rescue, sig_win = L.winner_pieces(D)
    w_uk = L.onehot('uk')
    base_win, sse_win, g_win = L.rescue_oof(D, sig_win, anchor, w_uk, 1.0, folds)
    print(f'\n-- baseline exp211 winner = {base_win:.4f}  (target 9.5710, #fire={(g_win>0).sum()}) --')
    R['baseline_winner'] = base_win
    REF_SSE = sse_win  # bootstrap reference

    # =============================================================== S1 最終 anchor mix
    print('\n== S1) anchor=(1-λ)·selector_decorr + λ·X + winner gate + UK ==')
    S1 = {}
    for xname in ['cseg', 'selector_cseg']:
        row = {}
        for lam in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
            aw = (1 - lam) * L.onehot('selector_decorr') + lam * L.onehot(xname)
            p, _, _ = L.rescue_oof(D, sig_win, aw, w_uk, 1.0, folds)
            row[lam] = p
        S1[xname] = row
        best = min(row, key=row.get)
        print(f'   X={xname:14s} ' + ' '.join(f'{lam:.2f}:{row[lam]:.4f}' for lam in row)
              + f'  → best λ={best:.2f} Δ={row[best]-base_win:+.4f}')
    R['S1_anchor_mix'] = S1

    # =============================================================== S2 tri-decorr anchor
    print('\n== S2) tri-decorr anchor: selector base_s → w_b·base + w_s·stiff + w_c·Cseg (+winner gate+UK) ==')
    print('   (w_s=stiff 比, w_c=cseg 比, w_b=1-w_s-w_c) — anchor 単体 pooled と rescue 後 pooled')
    S2 = {}
    ws_grid = [0.0, 0.15, 0.25, 0.35, 0.45]
    wc_grid = [0.0, 0.10, 0.20, 0.30, 0.40]
    best_tri = (None, 1e9)
    for ws in ws_grid:
        for wc in wc_grid:
            wb = 1.0 - ws - wc
            if wb < 0:
                continue
            aw = L.tri_anchor_vec(wb, ws, wc)
            anc = L.pooled(G, n, aw)
            p, _, _ = L.rescue_oof(D, sig_win, aw, w_uk, 1.0, folds)
            S2[f'{ws:.2f}/{wc:.2f}'] = dict(anchor=anc, rescue=p, wb=wb)
            if p < best_tri[1]:
                best_tri = ((wb, ws, wc), p)
    # print compact grid of rescue pooled
    print('        w_c→ ' + ' '.join(f'{wc:>7.2f}' for wc in wc_grid))
    for ws in ws_grid:
        cells = []
        for wc in wc_grid:
            k = f'{ws:.2f}/{wc:.2f}'
            cells.append(f'{S2[k]["rescue"]:7.4f}' if k in S2 else '   -   ')
        print(f'   w_s={ws:.2f} ' + ' '.join(cells))
    (wb_b, ws_b, wc_b), tri_best = best_tri
    print(f'   → best tri anchor (w_b,w_s,w_c)=({wb_b:.2f},{ws_b:.2f},{wc_b:.2f}) rescue={tri_best:.4f} '
          f'Δ vs winner={tri_best-base_win:+.4f}')
    R['S2_tri'] = {k: v for k, v in S2.items()}
    R['S2_best'] = dict(wb=wb_b, ws=ws_b, wc=wc_b, pooled=tri_best)

    # =============================================================== S3 gate variants (cseg)
    print('\n== S3) gate 信号変種(anchor=winner selector_decorr)| rescue pooled と 崩壊AUC(base≥18)==')
    gate_cands = {
        'dis(decorr,combined) [winner]': L.dis_w(G, n, L.decorr_vec(L.DECORR_R), L.onehot('combined')),
        'dis(cseg,combined)': L.dis(G, n, L.IDX['cseg'], L.IDX['combined']),
        'dis(base,cseg)': L.dis(G, n, L.IDX['base'], L.IDX['cseg']),
        'dis(decorr_cseg,combined)': L.dis_w(G, n, L.decorr_cseg_vec(0.35), L.onehot('combined')),
        'dis(selector_cseg,selector)': L.dis(G, n, L.IDX['selector_cseg'], L.IDX['selector']),
    }
    S3 = {}
    for nm, sig in gate_cands.items():
        p, _, gg = L.rescue_oof(D, sig, anchor, w_uk, 1.0, folds)
        a18 = auc_collapse(sig, br, 18.0)
        S3[nm] = dict(pooled=p, auc18=a18, nfire=int((gg > 0).sum()))
        print(f'   {nm:34s} rescue={p:.4f} Δ={p-base_win:+.4f}  AUC(≥18)={a18:.3f} #fire={int((gg>0).sum())}')
    R['S3_gate'] = S3

    # =============================================================== S4 global affine
    print('\n== S4) global affine landscape(in-sample & tw-OOF, box[-0.5,1.5])==')
    subsets = {
        'exp211 ALL8': L.ARMS[:8],
        'ALL10 (+cseg,+selector_cseg)': L.ARMS,
        'pers+selector_decorr+uk (exp211 core)': ['pers', 'selector_decorr', 'uk'],
        'pers+selector_decorr+cseg+uk': ['pers', 'selector_decorr', 'cseg', 'uk'],
        'pers+selector_decorr+selector_cseg+uk': ['pers', 'selector_decorr', 'selector_cseg', 'uk'],
        'pers+base+stiff+cseg+combined+uk': ['pers', 'base', 'stiff', 'cseg', 'combined', 'uk'],
        'pers+selector+selector_decorr+selector_cseg+uk':
            ['pers', 'selector', 'selector_decorr', 'selector_cseg', 'uk'],
    }
    S4 = {}
    for nm, sub in subsets.items():
        w = L.global_affine(G, subset=sub, lo=-0.5, hi=1.5)
        ins = L.pooled(G, n, w)
        oof_sse = np.zeros(D['W'])
        for te in sorted(set(folds.tolist())):
            tr = folds != te
            wf = L.global_affine(G[tr], subset=sub, lo=-0.5, hi=1.5)
            oof_sse[folds == te] = L.well_sse(G[folds == te], wf)
        oof = float(np.sqrt(oof_sse.sum() / n.sum()))
        S4[nm] = dict(insample=ins, oof=oof, w={a: float(w[L.IDX[a]]) for a in sub})
        wtxt = ' '.join(f'{a}={w[L.IDX[a]]:+.2f}' for a in sub)
        print(f'   {nm:44s} in={ins:.4f} tw-OOF={oof:.4f}')
        print(f'       w: {wtxt}')
    R['S4_global_affine'] = S4

    # =============================================================== S5 extra-arm non-redundancy
    print('\n== S5) 非冗長性: winner に cseg 方向を微小注入(Σw 保存)==')
    W_win = (1 - g_win)[:, None] * anchor[None, :] + g_win[:, None] * w_uk[None, :]  # (W,NA)
    S5 = {}
    for dname, d_dir in [('(cseg-base)', L.onehot('cseg') - L.onehot('base')),
                         ('(selector_cseg-selector)', L.onehot('selector_cseg') - L.onehot('selector')),
                         ('(cseg-stiff)', L.onehot('cseg') - L.onehot('stiff'))]:
        row = {}
        for eps in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
            W2 = W_win + eps * d_dir[None, :]
            row[eps] = L.pooled(G, n, W2)
        S5[dname] = row
        best = min(row, key=row.get)
        print(f'   winner + eps·{dname:26s} ' + ' '.join(f'{e:.2f}:{row[e]:.4f}' for e in row)
              + f'  best eps={best:.2f} Δ={row[best]-base_win:+.4f}')
    R['S5_extra'] = S5

    # =============================================================== RED redundancy core
    print('\n== RED) 冗長性核: cseg は stiff の上に足すか? (anchor 単体, rescue 無しで純粋に)==')
    # 2-way: selector base→ w_b·base + w_s·stiff (best over w_s)
    two = {}
    for ws in np.linspace(0, 0.6, 13):
        two[round(ws, 3)] = L.pooled(G, n, L.tri_anchor_vec(1 - ws, ws, 0.0))
    ws2 = min(two, key=two.get)
    # 3-way: allow w_c>0 too (best over grid)
    three_best = (None, 1e9)
    for ws in np.linspace(0, 0.6, 13):
        for wc in np.linspace(0, 0.6, 13):
            if ws + wc > 1:
                continue
            p = L.pooled(G, n, L.tri_anchor_vec(1 - ws - wc, ws, wc))
            if p < three_best[1]:
                three_best = ((ws, wc), p)
    (ws3, wc3), p3 = three_best
    # cseg-only: selector base→ w_c·cseg (no stiff)
    csegonly = {}
    for wc in np.linspace(0, 0.6, 13):
        csegonly[round(wc, 3)] = L.pooled(G, n, L.tri_anchor_vec(1 - wc, 0.0, wc))
    wc1 = min(csegonly, key=csegonly.get)
    print(f'   anchor selector(base only)           = {L.arm_pooled(G,n,L.IDX["selector"]):.4f}')
    print(f'   best 2-way (base+stiff)  w_s={ws2:.3f}  = {two[ws2]:.4f}')
    print(f'   best cseg-only (base+cseg) w_c={wc1:.3f} = {csegonly[wc1]:.4f}')
    print(f'   best 3-way (base+stiff+cseg) w_s={ws3:.3f} w_c={wc3:.3f} = {p3:.4f}')
    print(f'   → cseg 固有の限界利得(3-way − 2-way) = {p3 - two[ws2]:+.4f}  '
          f'({"cseg は stiff に冗長" if p3-two[ws2] > -0.01 else "cseg は additive"})')
    R['RED'] = dict(selector=L.arm_pooled(G, n, L.IDX['selector']), two_way=two[ws2], ws2=ws2,
                    cseg_only=csegonly[wc1], wc1=wc1, three_way=p3, ws3=ws3, wc3=wc3,
                    marginal_cseg=p3 - two[ws2])

    # =============================================================== WINNER + bootstrap + strata
    print('\n== WINNER 選定(候補を bootstrap vs exp211 winner)==')
    # 候補を集める: S1 best, S2 best tri, S3 best gate(+ winner anchor)
    cands = {}
    # S1 best
    for xname in S1:
        lam = min(S1[xname], key=S1[xname].get)
        aw = (1 - lam) * L.onehot('selector_decorr') + lam * L.onehot(xname)
        cands[f'S1:{xname}(λ={lam:.2f})'] = dict(anchor=aw, sig=sig_win, val=S1[xname][lam])
    # S2 best tri (+ winner gate)
    aw_tri = L.tri_anchor_vec(wb_b, ws_b, wc_b)
    cands[f'S2:tri({wb_b:.2f},{ws_b:.2f},{wc_b:.2f})'] = dict(anchor=aw_tri, sig=sig_win, val=tri_best)
    # S2 best tri + best cseg gate
    best_gate_nm = min(S3, key=lambda k: S3[k]['pooled'])
    p_trigate, _, _ = L.rescue_oof(D, gate_cands[best_gate_nm], aw_tri, w_uk, 1.0, folds)
    cands[f'S2tri+{best_gate_nm}'] = dict(anchor=aw_tri, sig=gate_cands[best_gate_nm], val=p_trigate)

    boot = {}
    for k, c in cands.items():
        p, sse_k, gk = L.rescue_oof(D, c['sig'], c['anchor'], w_uk, 1.0, folds)
        stab = {}
        for fk in ('well', 'tw', 'bank'):
            f = L.make_folds(D, fk)
            pv, _, _ = L.rescue_oof(D, c['sig'], c['anchor'], w_uk, 1.0, f)
            stab[fk] = pv
        bw = L.boot_transfer(sse_k, REF_SSE, n, None)
        bg = L.boot_transfer(sse_k, REF_SSE, n, D['group'])
        boot[k] = dict(pooled=p, stab=stab, boot_well=bw, boot_group=bg, nfire=int((gk > 0).sum()),
                       uk_equiv=float(gk.sum()))
        print(f'   {k:40s} pooled={p:.4f} (Δ{p-base_win:+.4f}) well/tw/bank='
              f'{stab["well"]:.3f}/{stab["tw"]:.3f}/{stab["bank"]:.3f}')
        print(f'       vs winner: well P={bw["p_improve"]:.2f} mean={bw["mean"]:+.3f} p95={bw["p95"]:+.3f} | '
              f'group P={bg["p_improve"]:.2f} mean={bg["mean"]:+.3f} | #fire={int((gk>0).sum())} uk_eq={gk.sum():.0f}')
    R['winner_bootstrap'] = boot

    # best candidate by tw pooled
    best_cand = min(cands, key=lambda k: cands[k]['val'])
    print(f'\n   ★ best candidate = {best_cand}  pooled={cands[best_cand]["val"]:.4f} '
          f'(Δ vs exp211 winner {cands[best_cand]["val"]-base_win:+.4f})')
    R['best_candidate'] = best_cand

    # strata: best cand vs winner
    print('\n== strata: best candidate vs exp211 winner ==')
    c = cands[best_cand]
    _, _, gwc = L.rescue_oof(D, c['sig'], c['anchor'], w_uk, 1.0, folds)
    W_bc = (1 - gwc)[:, None] * c['anchor'][None, :] + gwc[:, None] * w_uk[None, :]
    for (nm, cnt, rv), (_, _, ra) in zip(L.strata(D, W_bc), L.strata(D, W_win)):
        print(f'   {nm:6s} n={cnt:4d} winner={ra:7.3f} best={rv:7.3f} Δ={rv-ra:+.3f}')

    with open(os.path.join(HERE, 'explore_results.json'), 'w') as f:
        json.dump(R, f, indent=2, default=float)
    print('\nsaved -> explore_results.json')
    return R


if __name__ == '__main__':
    main()
