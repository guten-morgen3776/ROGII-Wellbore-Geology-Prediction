"""
exp169 — 両ブレンドの最終数値を全 fold で確定し、deploy 定数を保存。

Blend A(min-CV)= ALL6 大域 affine(box[-0.5,1.5])。exp041 の後継(パーツを最良に差替)。
Blend B(rescue)= PF-blend(exp168 2-blend)+ dis_base_combined gate で崩壊井を UK 救済。

  EXP/exp008/.venv/bin/python EXP/exp169/results.py
"""
import os, json
import numpy as np
import blend_lib6 as L
import blendA_mincv as A
import blendB_rescue as B

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    D = L.load()
    G, n = D['G'], D['n']
    X, names = A.leakfree_feature_matrix(D)
    print(f'wells={D["W"]} pts={D["Ntot"]}')
    print('single arms:', {a: round(L.arm_pooled(G, n, L.IDX[a]), 3) for a in L.ARMS})
    pf_pooled = L.pfblend_pooled(D)
    print(f'PF-blend(exp168 2-blend) = {pf_pooled:.4f}\n')

    folds = {k: L.make_folds(D, k) for k in ('well', 'tw', 'bank')}

    # ------------- Blend A: ALL6 global affine (min-CV) -------------
    subA = list(L.ARMS)
    wA = L.global_affine(G, subset=subA, lo=-0.5, hi=1.5)
    print('== Blend A (min-CV, ALL6 global affine box[-0.5,1.5]) ==')
    print('  weights:', {a: round(wA[L.IDX[a]], 3) for a in L.ARMS})
    print(f'  in-sample = {L.pooled(G, n, wA):.4f}')
    for k in ('well', 'tw', 'bank'):
        r, _ = A.eval_global_oof(D, subA, folds[k])
        print(f'  {k:5s}-OOF = {r:.4f}')
    # exp041-faithful learned variant (pers+selector+uk)
    subA2 = ['pers', 'selector', 'uk']
    rl, ssel, _ = A.eval_learned(D, subA2, X, folds['tw'], 0.3)
    print(f'  [exp041-faithful learned pers+selector+uk λ0.3] tw-OOF = {rl:.4f}')
    # easy-harm of Blend A
    br = L.arm_well_rmse(G, n, L.IDX['base']); em = br < 8
    sseA = L.well_sse(G, wA)
    ehA = np.sqrt(sseA[em].sum() / n[em].sum()) - np.sqrt(G[em, 0, 0].sum() / n[em].sum())
    print(f'  easy(<8) harm vs base = {ehA:+.3f}   (min-CV は易井を犠牲: 転移リスク)')
    print('  strata:', [(s[0], round(s[2], 2)) for s in L.strata(D, wA)])

    # ------------- Blend B: PF-blend + UK rescue (dis_base_combined) -------------
    print('\n== Blend B (rescue: PF-blend + dis_base_combined→uk gate, α=1.0 τ=1.0) ==')
    pf_sse = L.well_sse(G, L.pfblend_weights(D))
    for k in ('well', 'tw', 'bank'):
        r, sse, g = B.oof_gate(D, 'dis_base_combined', 'uk', 1.0, 1.0, folds[k])
        eh, _ = B.easy_harm(D, sse, pf_sse)
        print(f'  {k:5s}-OOF = {r:.4f}  (Δ vs PF-blend {r - pf_pooled:+.4f})  easy-harm={eh:+.4f}  '
              f'#fire={int((g > 1e-6).sum())}')
    # deploy behavior (full-data μ,σ)
    sig = B.gate_signal(D, 'dis_base_combined'); mu = float(sig.mean()); sd = float(sig.std())
    Wdep, gdep = B.apply_gate(D, sig, mu, sd, 1.0, 1.0, B.rescue_weights(D, 'uk'), L.pfblend_weights(D))
    sseB = L.well_sse(G, Wdep)
    print(f'  deploy(full μ,σ) pooled = {np.sqrt(sseB.sum() / n.sum()):.4f}  #fire={int((gdep > 1e-6).sum())}')
    print('  strata (new vs PF-blend):')
    for (nm, cnt, rv), (_, _, ra) in zip(L.strata(D, Wdep), L.strata(D, L.pfblend_weights(D))):
        print(f'    {nm:6s} n={cnt:4d} PFblend={ra:7.3f} rescue={rv:7.3f} Δ={rv - ra:+.3f}')
    tr = B.boot_transfer(sseB, pf_sse, n, D['group'])
    print(f'  bootstrap: P(improve)={tr["p_improve"]:.2f} mean={tr["mean"]:+.3f} '
          f'p5={tr["p5"]:+.3f} p95={tr["p95"]:+.3f}')

    # ------------- save deploy params -------------
    # deployed Blend A = pers+combined+uk(submission_blendA_nb.ipynb が使う版)。ALL6 は解析上の天井。
    subA_dep = ['pers', 'combined', 'uk']
    wA_dep = L.global_affine(G, subset=subA_dep, lo=-0.5, hi=1.5)
    cfg = dict(
        blendA=dict(kind='global_affine_deployed', arms=subA_dep,
                    weights={a: float(wA_dep[L.IDX[a]]) for a in subA_dep},
                    cv_twoof=float(A.eval_global_oof(D, subA_dep, folds['tw'])[0]),
                    note='shipped NB uses pers+combined+uk (UK=exp117 augment); ALL6 ceiling below',
                    all6_ceiling=dict(weights={a: float(wA[L.IDX[a]]) for a in L.ARMS},
                                      cv_insample=float(L.pooled(G, n, wA)),
                                      cv_twoof=float(A.eval_global_oof(D, subA, folds['tw'])[0]),
                                      easy_harm_vs_base=float(ehA))),
        blendB=dict(kind='pfblend_uk_rescue',
                    pfblend=L.PFBLEND, gate_signal='dis_base_combined', rescue='uk',
                    alpha=1.0, tau=1.0, mu=mu, sigma=sd,
                    cv_deploy=float(np.sqrt(sseB.sum() / n.sum())),
                    anchor_pfblend_cv=float(pf_pooled),
                    n_fire=int((gdep > 1e-6).sum()),
                    p_improve=float(tr['p_improve'])),
    )
    with open(os.path.join(HERE, 'deploy_params.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
    print('\nsaved -> EXP/exp169/deploy_params.json')


if __name__ == '__main__':
    main()
