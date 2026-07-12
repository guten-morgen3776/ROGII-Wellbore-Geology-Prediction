"""
exp221 — exp219 winner の崩壊井救済アーム UK → exp195(k16)差替の網羅探索(PF 再実行ゼロ)。

土台 = exp219 winner:
  anchor = 0.65·selector_decorr + 0.35·cseg
  gate   = dis(decorr,combined)  (α=1, τ=1)
  rescue = uk                    (honest 9.3519 / public LB 8.098)

探索:
  R1  rescue one-swap : uk → k16                              (核心の A/B)
  R2  rescue mix      : (1-β)·uk + β·k16 を掃引                (UK と exp195 の併用救済)
  R3  gate/τ 再設計   : τ 掃引 / k16 を混ぜた崩壊信号            (救済が変われば最適発火点も変わる)
  R4  global affine   : k16 を含む subset の affine 上界(冗長性・public 罰リスク点検)

判定 = honest CV(773 tw-group fold)。thin-tail は bootstrap(well/group)。
"""
import os
import json
import numpy as np
import blend_lib11 as L

HERE = os.path.dirname(os.path.abspath(__file__))
PRIMARY_FOLD = 'tw'


def main():
    D = L.load()
    G, n = D['G'], D['n']
    folds = L.make_folds(D, PRIMARY_FOLD)
    R = {}

    print(f'wells={D["W"]}  pts={D["Ntot"]}')
    print('-- arm standalone pooled --')
    for a in range(L.NA):
        print(f'   {L.ARMS[a]:16s} = {L.arm_pooled(G, n, a):.4f}')
    assert abs(L.arm_pooled(G, n, L.IDX['pers']) - 15.9099) < 1e-3, 'aggregation FAIL'
    assert abs(L.arm_pooled(G, n, L.IDX['k16']) - 9.7766) < 3e-3, 'k16 parity FAIL'

    anchor = L.exp219_anchor()
    sig = L.winner_sig(D)

    # =============================================================== R1 rescue one-swap
    print('\n== R1) exp219 winner の rescue を UK → k16(exp195)に差替(anchor/gate 不変)==')
    uk_cv, sse_uk, g_uk = L.rescue_oof(D, sig, anchor, L.onehot('uk'), 1.0, folds)
    k16_cv, sse_k16, g_k16 = L.rescue_oof(D, sig, anchor, L.onehot('k16'), 1.0, folds)
    print(f'   UK rescue     (exp219 winner) = {uk_cv:.4f}  (target 9.3519, #fire={(g_uk>0).sum()})')
    print(f'   k16 rescue    (exp221)        = {k16_cv:.4f}  Δ vs UK = {k16_cv-uk_cv:+.4f}')
    # gate は共通なので発火井集合は同一(rescue だけ差替)
    print(f'   #fire same? UK={ (g_uk>0).sum() } k16={ (g_k16>0).sum() } (gate 共通 → 同数のはず)')
    R['R1'] = dict(uk=uk_cv, k16=k16_cv, delta=k16_cv - uk_cv, nfire=int((g_uk > 0).sum()))

    # bootstrap thin-tail 判定(k16 - uk)
    bw = L.boot_transfer(sse_k16, sse_uk, n, group=None)
    bg = L.boot_transfer(sse_k16, sse_uk, n, group=D['group'])
    print(f'   bootstrap(well)  Δmean={bw["mean"]:+.4f} P(改善)={bw["p_improve"]:.3f} '
          f'p95={bw["p95"]:+.4f} CI=[{bw["ci"][0]:+.3f},{bw["ci"][1]:+.3f}]')
    print(f'   bootstrap(group) Δmean={bg["mean"]:+.4f} P(改善)={bg["p_improve"]:.3f} '
          f'p95={bg["p95"]:+.4f} CI=[{bg["ci"][0]:+.3f},{bg["ci"][1]:+.3f}]')
    R['R1_boot'] = dict(well=bw, group=bg)

    # 発火井(崩壊井)だけでの救済比較(救済アームの実効誤差)
    fire = g_uk > 0
    print(f'\n   -- 発火 {fire.sum()} 井の救済アーム standalone pooled(崩壊井での実力)--')
    for a in ['uk', 'k16', 'selector_decorr', 'cseg', 'combined', 'pers']:
        i = L.IDX[a]
        pr = float(np.sqrt(G[fire, i, i].sum() / n[fire].sum()))
        print(f'      {a:16s} = {pr:.3f}')
    # 発火井 pooled(ブレンド後)
    def fire_pooled(sse):
        return float(np.sqrt(sse[fire].sum() / n[fire].sum()))
    print(f'      → blend(UK)  発火井 pooled = {fire_pooled(sse_uk):.3f}')
    print(f'      → blend(k16) 発火井 pooled = {fire_pooled(sse_k16):.3f}')
    # 非発火(易井)は不変のはず
    ez = ~fire
    print(f'      易井 pooled: UK={np.sqrt(sse_uk[ez].sum()/n[ez].sum()):.4f} '
          f'k16={np.sqrt(sse_k16[ez].sum()/n[ez].sum()):.4f}(gate 共通→同一)')

    # =============================================================== R2 rescue mix
    print('\n== R2) rescue = (1-β)·uk + β·k16 を掃引(UK と exp195 の併用救済)==')
    R2 = {}
    best = (uk_cv, 0.0)
    for beta in [0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0]:
        rw = L.rescue_mix(beta)
        p, _, _ = L.rescue_oof(D, sig, anchor, rw, 1.0, folds)
        R2[f'{beta:.2f}'] = p
        star = ' *' if p < best[0] else ''
        print(f'   β={beta:.2f}  rescue={p:.4f}  Δ vs UK={p-uk_cv:+.4f}{star}')
        if p < best[0]:
            best = (p, beta)
    R['R2_mix'] = R2
    R['R2_best'] = dict(cv=best[0], beta=best[1])
    print(f'   → best mix: β={best[1]:.2f} rescue={best[0]:.4f} (Δ vs UK={best[0]-uk_cv:+.4f})')

    # =============================================================== R3 gate/tau re-tune
    print('\n== R3) k16 救済で τ(発火閾値)を再調整 + gate 信号変種 ==')
    R3 = {}
    print('   [τ 掃引] rescue=k16, gate=dis(decorr,combined)')
    for tau in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        p, _, gg = L.rescue_oof(D, sig, anchor, L.onehot('k16'), 1.0, folds, tau=tau)
        R3[f'k16_tau{tau:.2f}'] = dict(cv=p, nfire=int((gg > 0).sum()))
        print(f'      τ={tau:.2f}  k16 rescue={p:.4f}  #fire={(gg>0).sum()}')
    # gate 信号変種(救済 k16 固定, τ=1)
    print('   [gate 信号変種] rescue=k16, τ=1')
    gate_variants = {
        'dis(decorr,combined) [winner]': sig,
        'dis(k16,combined)': L.dis_w(G, n, L.onehot('k16'), L.onehot('combined')),
        'dis(k16,selector_decorr)': L.dis_w(G, n, L.onehot('k16'), L.onehot('selector_decorr')),
        'dis(decorr,k16)': L.dis_w(G, n, L.decorr_vec(L.DECORR_R), L.onehot('k16')),
    }
    for name, s in gate_variants.items():
        p, _, gg = L.rescue_oof(D, s, anchor, L.onehot('k16'), 1.0, folds)
        # 崩壊検出 AUC (base>=18)
        br = L.arm_well_rmse(G, n, L.IDX['base'])
        y = (br >= 18).astype(float)
        order = np.argsort(-s)
        yy = y[order]; P = yy.sum(); Nn = len(yy) - P
        auc = float((np.cumsum(yy)[yy == 0]).sum() / (P * Nn)) if P > 0 and Nn > 0 else np.nan
        R3[f'gate::{name}'] = dict(cv=p, nfire=int((gg > 0).sum()), auc=auc)
        print(f'      {name:34s} k16 rescue={p:.4f}  #fire={(gg>0).sum()}  AUC(base>=18)={auc:.3f}')
    R['R3'] = R3

    # =============================================================== R4 global affine
    print('\n== R4) k16 を含む subset の global affine(冗長性 / public 罰リスク点検)==')
    R4 = {}
    subsets = {
        'exp219 core (pers+selector_decorr+cseg+uk)': ['pers', 'selector_decorr', 'cseg', 'uk'],
        '+k16 (pers+selector_decorr+cseg+uk+k16)': ['pers', 'selector_decorr', 'cseg', 'uk', 'k16'],
        'swap uk→k16 (pers+selector_decorr+cseg+k16)': ['pers', 'selector_decorr', 'cseg', 'k16'],
        'ALL11': L.ARMS,
    }
    for name, sub in subsets.items():
        w = L.global_affine(G, subset=sub, lo=-0.5, hi=1.5)
        p = L.pooled(G, n, w)
        ww = {a: round(float(w[L.IDX[a]]), 3) for a in sub}
        R4[name] = dict(cv=p, w=ww)
        print(f'   {name:48s} affine tw-OOF={p:.4f}')
        print(f'        w = {ww}')
    R['R4'] = R4

    # =============================================================== strata (R1 winner)
    print('\n== 難易度層別(base per-well RMSE 帯)UK rescue vs k16 rescue ==')
    W_uk = (1 - g_uk)[:, None] * anchor[None, :] + g_uk[:, None] * L.onehot('uk')[None, :]
    W_k16 = (1 - g_k16)[:, None] * anchor[None, :] + g_k16[:, None] * L.onehot('k16')[None, :]
    s_uk = L.strata(D, W_uk); s_k16 = L.strata(D, W_k16)
    print(f'   {"band":8s} {"n":>5s} {"UK":>8s} {"k16":>8s} {"Δ":>8s}')
    for (nm, c, ru), (_, _, rk) in zip(s_uk, s_k16):
        d = (rk - ru) if (np.isfinite(ru) and np.isfinite(rk)) else np.nan
        print(f'   {nm:8s} {c:5d} {ru:8.3f} {rk:8.3f} {d:+8.3f}')

    with open(os.path.join(HERE, 'explore_results.json'), 'w') as f:
        json.dump(R, f, indent=2, default=float)
    print('\n[saved] explore_results.json')


if __name__ == '__main__':
    main()
