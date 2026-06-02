"""
exp017 — seed_std_max ramp の較正(再現)+ 本番ゲートの 773 honest CV 検証。

(1) diagnostics_s128_full.csv(773井, per-well seed_std_max + Saa/Sae/See)で
    c_hi=0.78 固定の最適 k を再導出(SSE_i(c)=c^2*Saa+2c*Sae+See を厳密最適化)。
(2) 本番 predict_gated_seedmax.gate_c(=同一式)を全 773 に適用 -> pooled CV が 10.4867 になるか検証。
(3) plain global(0.78) との honest gain(fair: ramp も global も A学習->B適用)。

PF は再実行しない(seed_std_max/Saa/Sae/See は既存 diagnostics を流用)。
seed_std_max の production 値が diagnostics と一致することは validate_seedstd_max.py で別途確認。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.abspath(os.path.join(HERE, '..', 'exp012', 'diagnostics_s128_full.csv'))
sys.path.insert(0, HERE)
from predict_gated_seedmax import gate_c, GATE_MU, GATE_SD, GATE_C_HI, GATE_K, GATE_C_LO


def pooled(sse, n):
    return float(np.sqrt(np.asarray(sse, float).sum() / np.asarray(n, float).sum()))


def sse_shrink(cw, Saa, Sae, See):
    cw = np.asarray(cw, float)
    return cw * cw * Saa + 2.0 * cw * Sae + See


def splits(d):
    h1 = d['wid'].str[-1].apply(lambda c: int(c, 16)).values
    h2 = d['wid'].str[0].apply(lambda c: int(c, 16)).values
    return [('hexlast', h1 >= 8), ('hexfirst', h2 >= 8), ('parity', np.arange(len(d)) % 2 == 0)]


def main():
    d = pd.read_csv(DIAG)
    Saa, Sae, See, n = d.Saa.values, d.Sae.values, d.See.values, d.n.values
    s = d.seed_std_max.values.astype(float)
    raw = pooled(sse_shrink(1.0, Saa, Sae, See), n)
    g078 = pooled(sse_shrink(0.78, Saa, Sae, See), n)
    print(f'== grounding ==  wells={len(d)}  raw PF(c=1)={raw:.4f}  plain global c=0.78={g078:.4f}')
    print(f'   seed_std_max: mean={s.mean():.4f} std={s.std():.4f}  (GATE_MU={GATE_MU} GATE_SD={GATE_SD})')

    # (1) re-derive optimal k with c_hi=0.78 fixed
    mu, sd = s.mean(), s.std()
    z = np.maximum((s - mu) / sd, 0.0)
    best = None
    for k in np.linspace(0, 0.5, 501):
        cw = np.clip(0.78 - k * z, 0.0, 0.78)
        p = pooled(sse_shrink(cw, Saa, Sae, See), n)
        if best is None or p < best[0]:
            best = (p, float(k))
    print(f'\n(1) re-derived optimal: k={best[1]:.4f} -> in-sample {best[0]:.4f}  (production GATE_K={GATE_K})')

    # (2) apply the ACTUAL production gate_c to all 773 -> pooled CV
    cw_prod = np.array([gate_c(sv) for sv in s])
    p_prod = pooled(sse_shrink(cw_prod, Saa, Sae, See), n)
    print(f'\n(2) production gate_c applied to 773: pooled CV = {p_prod:.4f}  (expect ~10.4867)')
    print(f'    c_w: min={cw_prod.min():.3f} p10={np.quantile(cw_prod,.1):.3f} median={np.median(cw_prod):.3f} '
          f'max={cw_prod.max():.3f} | wells c<0.78: {(cw_prod<0.7799).sum()}/{len(cw_prod)} '
          f'| floor-clipped (c==c_lo): {(cw_prod<=GATE_C_LO+1e-9).sum()}')
    print(f'    => exp017 {p_prod:.4f} vs exp012 plain global {g078:.4f}  (delta {g078-p_prod:+.4f}) vs raw PF {raw:.4f}')

    # (3) honest gain vs plain global 0.78 (fair: both fit on A, apply B)
    gains = []
    for name, mB in splits(d):
        for fm, em in [(~mB, mB), (mB, ~mB)]:
            F, E = d[fm], d[em]
            sF, sE = s[fm], s[em]
            muF, sdF = sF.mean(), sF.std() + 1e-9
            zF = np.maximum((sF - muF) / sdF, 0.0)
            zE = np.maximum((sE - muF) / sdF, 0.0)
            bk = None
            for kk in np.linspace(0, 0.5, 201):
                cwF = np.clip(0.78 - kk * zF, GATE_C_LO, 0.78)
                pf = pooled(sse_shrink(cwF, F.Saa.values, F.Sae.values, F.See.values), F.n.values)
                if bk is None or pf < bk[1]:
                    bk = (kk, pf)
            cwE = np.clip(0.78 - bk[0] * zE, GATE_C_LO, 0.78)
            pE = pooled(sse_shrink(cwE, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
            pG = pooled(sse_shrink(0.78, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
            gains.append(pG - pE)
    g = np.array(gains)
    print(f'\n(3) HONEST gain vs plain global 0.78 (fair, both fit-on-A apply-B):')
    print(f'    mean={g.mean():+.4f}  min={g.min():+.4f}  wins {int((g>0).sum())}/6 folds')
    print(f'    per-fold: {np.round(g,4).tolist()}')
    print(f'\nNOTE: 利得は微小・worst-fold 負。pooled だけで採否を決めず勝ち井害(exp012 §3)も併せ判断。')


if __name__ == '__main__':
    main()
