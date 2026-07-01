"""
exp169 Blend B — 「PF ができている井を崩さず、崩壊井を救う」rescue ブレンド(exp168 の philosophy を UK/pers で拡張)。

anchor = PF-blend(exp168 2-blend, base+combined gate)。
leak-free な arm 不一致が立つ崩壊井でのみ rescue arm(uk / pers / それらの混合)へ gate 注入。
易井(arms 一致)は PF-blend のまま(g=0)= no-harm。CV>LB の PF を主役に保ち、UK(CV<LB)は
崩壊井限定で使う → CV 最小化(=UK に寄る)と違い、PF の good draw を壊さない転移志向の設計。

  gate: z=(sig-μ)/σ(train fit)、g=clip(α(z-τ),0,1)、w=(1-g)·PF-blend + g·rescue。
  operating point: 易 harm ≤ 0 を保つ最大 α(exp168 と同じ; pooled-SSE で fit しない)。

  EXP/exp008/.venv/bin/python EXP/exp169/blendB_rescue.py
"""
import os
import numpy as np
import blend_lib6 as L

HERE = os.path.dirname(os.path.abspath(__file__))


def gate_signal(D, name):
    """leak-free gate 信号 (W,)。大きいほど崩壊/救済候補。"""
    G, n, se = D['G'], D['n'], D['se']
    if name == 'dis_base_combined':
        return L.dis(G, n, L.IDX['base'], L.IDX['combined'])
    if name == 'dis_base_uk':
        return L.dis(G, n, L.IDX['base'], L.IDX['uk'])
    if name == 'dis_pers_base':          # PF が last から大きく動いた量(過剰移動=発散兆候)
        return L.dis(G, n, L.IDX['pers'], L.IDX['base'])
    if name == 'spread_all':
        return L.leakfree_features(D)['spread_all']
    if name == 'combo_pf_uk':            # PF内部不一致 と PF-UK不一致 の標準化和
        a = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
        b = L.dis(G, n, L.IDX['base'], L.IDX['uk'])
        za = (a - a.mean()) / (a.std() + 1e-9); zb = (b - b.mean()) / (b.std() + 1e-9)
        return za + zb
    raise ValueError(name)


def rescue_weights(D, name):
    """rescue arm の affine 重み (NA,)。"""
    w = np.zeros(L.NA)
    if name == 'uk':
        w[L.IDX['uk']] = 1.0
    elif name == 'pers':
        w[L.IDX['pers']] = 1.0
    elif name == 'uk+pers':
        w[L.IDX['uk']] = 0.5; w[L.IDX['pers']] = 0.5
    elif name == 'uk+beam':
        w[L.IDX['uk']] = 0.5; w[L.IDX['beam']] = 0.5
    elif name == 'uk+pers+combined':
        w[L.IDX['uk']] = 0.4; w[L.IDX['pers']] = 0.3; w[L.IDX['combined']] = 0.3
    else:
        raise ValueError(name)
    return w


def apply_gate(D, sig, mu, sigma, alpha, tau, w_rescue, w_anchor):
    """per-well gate 適用 → 重み (W,NA) と g (W,)。"""
    z = (sig - mu) / sigma
    g = np.clip(alpha * (z - tau), 0.0, 1.0)
    W = (1 - g)[:, None] * w_anchor + g[:, None] * w_rescue[None, :]
    return W, g


def easy_harm(D, sse_new, sse_anchor, easy_thresh=8.0):
    """易井(base per-well RMSE<8)の pooled RMSE 変化(新-anchor)。"""
    G, n = D['G'], D['n']
    br = L.arm_well_rmse(G, n, L.IDX['base'])
    m = br < easy_thresh
    ra = np.sqrt(sse_anchor[m].sum() / n[m].sum())
    rn = np.sqrt(sse_new[m].sum() / n[m].sum())
    return float(rn - ra), int(m.sum())


def oof_gate(D, signame, rescuename, alpha, tau, folds, easy_thresh=8.0):
    """honest OOF: fold ごとに μ,σ を train で fit、test に gate 適用。返り pooled, sse(W,), g(W,)。"""
    G, n = D['G'], D['n']
    w_anchor = L.pfblend_weights(D)          # (W,NA) PF-blend per-well
    w_rescue = rescue_weights(D, rescuename)
    sig = gate_signal(D, signame)
    sse = np.zeros(D['W']); gall = np.zeros(D['W'])
    for te in sorted(set(folds.tolist())):
        tr = folds != te; teM = folds == te
        mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd
        g = np.clip(alpha * (z - tau), 0.0, 1.0)
        W = (1 - g)[:, None] * w_anchor[teM] + g[:, None] * w_rescue[None, :]
        sse[teM] = L.well_sse(G[teM], W); gall[teM] = g
    return float(np.sqrt(sse.sum() / n.sum())), sse, gall


def boot_transfer(sse_new, sse_anchor, n, groups, n_boot=2000, seed=1):
    """group-bootstrap の (new-anchor) pooled 差の分布。"""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups.tolist())))
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in gs])
        rn = np.sqrt(sse_new[idx].sum() / n[idx].sum()); ra = np.sqrt(sse_anchor[idx].sum() / n[idx].sum())
        diffs.append(rn - ra)
    diffs = np.array(diffs)
    return dict(mean=diffs.mean(), p_improve=float((diffs < 0).mean()),
                p5=np.percentile(diffs, 5), p95=np.percentile(diffs, 95), std=diffs.std())


def main():
    D = L.load()
    G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    groups = D['group']
    pf_W = L.pfblend_weights(D)
    pf_sse = L.well_sse(G, pf_W)
    pf_pooled = float(np.sqrt(pf_sse.sum() / n.sum()))
    print(f'wells={D["W"]}  anchor PF-blend(exp168 2-blend) pooled = {pf_pooled:.4f}')
    print('anchor strata:', L.strata(D, pf_W))

    print('\n== rescue gate 探索(tw-fold OOF, α=0.2 τ=1.0 固定でスクリーン) ==')
    print(f'  {"signal":18s} {"rescue":14s} {"OOF":>8s} {"Δvsanchor":>10s} {"easyharm":>9s} {"#fire":>6s}')
    best = None
    for signame in ['dis_base_combined', 'dis_base_uk', 'dis_pers_base', 'spread_all', 'combo_pf_uk']:
        for rescuename in ['uk', 'pers', 'uk+pers', 'uk+beam', 'uk+pers+combined']:
            r, sse, g = oof_gate(D, signame, rescuename, 0.2, 1.0, folds)
            eh, nea = easy_harm(D, sse, pf_sse)
            nfire = int((g > 1e-6).sum())
            row = (signame, rescuename, r, r - pf_pooled, eh, nfire)
            print(f'  {signame:18s} {rescuename:14s} {r:8.4f} {r - pf_pooled:+10.4f} {eh:+9.4f} {nfire:6d}')
            if (eh <= 0.001) and (best is None or r < best[2]):
                best = row
    print(f'\n  best (easy-harm≤0): {best}')

    if best is not None:
        signame, rescuename = best[0], best[1]
        print(f'\n== operating point 選定(signal={signame}, rescue={rescuename}) ==')
        print('  τ=1.0 固定, α を上げて 易harm≤0 を保つ最大点を探す(exp168 と同じ流儀)')
        chosen = None
        for alpha in [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]:
            r, sse, g = oof_gate(D, signame, rescuename, alpha, 1.0, folds)
            eh, _ = easy_harm(D, sse, pf_sse)
            nfire = int((g > 1e-6).sum())
            ok = eh <= 0.0
            print(f'    α={alpha:.2f}  OOF={r:.4f}  Δ={r - pf_pooled:+.4f}  easyharm={eh:+.4f}  #fire={nfire}  '
                  f'{"OK" if ok else "harm"}')
            if ok:
                chosen = (alpha, r, sse, g)
        if chosen:
            alpha, r, sse, g = chosen
            print(f'\n  ★ operating point α={alpha:.2f} τ=1.0: OOF={r:.4f} (Δ vs anchor {r - pf_pooled:+.4f})')
            print('  strata (new vs anchor):')
            # per-well weights at operating point (deploy μ,σ = full-data)
            sig = gate_signal(D, signame); mu = sig.mean(); sd = sig.std() + 1e-9
            Wdep, gdep = apply_gate(D, sig, mu, sd, alpha, 1.0, rescue_weights(D, rescuename), pf_W)
            for (nm, cnt, rv), (_, _, ra) in zip(L.strata(D, Wdep), L.strata(D, pf_W)):
                print(f'    {nm:6s} n={cnt:4d}  anchor={ra:7.3f}  new={rv:7.3f}  Δ={rv - ra:+.3f}')
            tr = boot_transfer(sse, pf_sse, n, groups)
            print(f'  bootstrap(52-group): P(improve)={tr["p_improve"]:.2f} mean={tr["mean"]:+.3f} '
                  f'p5={tr["p5"]:+.3f} p95={tr["p95"]:+.3f}')


if __name__ == '__main__':
    main()
