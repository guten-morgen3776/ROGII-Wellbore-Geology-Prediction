"""
exp213 — 敵対検証(easyharm)の指摘を★正しい確定重みで精密再検証。

検証WF の easyharm エージェントは args 渡しバグで fallback 重み(和0.95)を使ってしまったため、
確定した private(grid min_CV, warp0.23)と safe(warp0.165)で以下を再計算:
  - 層別 Δ vs exp209_dropin(warp0)(易harm 定量)
  - 井別 ΔSSE 集中度(top-K 井が net 利得に占める割合 = thin-tail か)
  - warp 分解(warp を抜いて renormalize した blend の利得 → warp 寄与率)
  - group-bootstrap Δ(mean/p05/p95/P)= 符号頑健性

  EXP/exp008/.venv/bin/python EXP/exp213/riskcheck213.py
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend213 as B
import strategies213 as S
BL = B.BL
ARM = B.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}

CANDS = {
    'private(grid min_CV)': np.array([0.1725, 0.5175, 0.23, 0.23, -0.15]),
    'safe(易harm制約)':      np.array([0.22, 0.495, 0.22, 0.165, -0.10]),
}
BASE = np.array([0.374, 0.418, 0.308, 0.0, -0.10])   # exp209_dropin(warp0), pf=exp211


def no_warp_renorm(w):
    """warp を 0 にして pf/hgb/cnn を元の比で (1-pers) までスケール(pers 据置)。"""
    pe = w[IDX['pers']]
    core = np.array([w[IDX[a]] for a in ['pf', 'hgb', 'cnn']])
    core = core / core.sum() * (1 - pe)
    o = np.zeros(len(ARM))
    for a, c in zip(['pf', 'hgb', 'cnn'], core):
        o[IDX[a]] = c
    o[IDX['pers']] = pe
    return o


def main():
    ctx = B.context('exp211')
    G, n, wid = ctx['G'], ctx['n'], ctx['wid']
    group = S.make_folds(wid, kind='group')
    tgt = ctx['A']['target']
    print(f"flat={B.rmse(ctx['A']['arms']['pers'], tgt):.4f}(15.9099)  base(exp209_dropin) pooled={S.pooled(G,n,BASE):.4f}")

    sse_base = S.well_sse(G, BASE)
    br = np.sqrt(G[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1))
    bins = [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]; bn = ['<8', '8-12', '12-18', '18-30', '>30']

    for name, w in CANDS.items():
        sse_w = S.well_sse(G, w)
        pooled_w = np.sqrt(sse_w.sum() / n.sum()); pooled_b = np.sqrt(sse_base.sum() / n.sum())
        print(f"\n{'='*70}\n{name}  w={np.round(w,4)}  pooled(raw)={pooled_w:.4f}  Δvs exp209={pooled_w-pooled_b:+.4f}")

        # ---- strata ----
        print("  strata(pf-rmse bin):  n    exp209   cand     Δ")
        for (lo, hi), nm in zip(bins, bn):
            m = (br >= lo) & (br < hi)
            if m.sum() == 0:
                continue
            rb = np.sqrt(sse_base[m].sum() / n[m].sum()); rw = np.sqrt(sse_w[m].sum() / n[m].sum())
            tag = '  ← easy-harm' if (nm == '<8' and rw > rb) else ''
            print(f"    {nm:6s} {int(m.sum()):4d}  {rb:7.3f}  {rw:7.3f}  {rw-rb:+.3f}{tag}")

        # ---- well-level ΔSSE concentration ----
        dsse = sse_w - sse_base                      # <0 = improvement
        net = dsse.sum()
        order = np.argsort(dsse)                     # most-improved first
        cum = np.cumsum(dsse[order])
        gross_improve = -dsse[dsse < 0].sum(); gross_harm = dsse[dsse > 0].sum()
        for K in [5, 10, 50]:
            share = cum[K - 1] / net if net != 0 else np.nan
            print(f"  net利得の top{K}井 share = {share*100:5.1f}%  (net SSEΔ={net:.3e})")
        print(f"  gross improve SSE={gross_improve:.3e} / gross harm SSE={gross_harm:.3e} "
              f"({int((dsse>0).sum())}/773 井が悪化)")

        # ---- warp decomposition ----
        w_nw = no_warp_renorm(w)
        sse_nw = S.well_sse(G, w_nw)
        edge = pooled_b - pooled_w
        edge_nw = pooled_b - np.sqrt(sse_nw.sum() / n.sum())
        warp_contrib = edge - edge_nw
        print(f"  warp分解: edge(vs exp209)={edge:+.4f} = warp寄与{warp_contrib:+.4f}({warp_contrib/edge*100:.0f}%) "
              f"+ reshape-only{edge_nw:+.4f}({edge_nw/edge*100:.0f}%)")

        # ---- group-bootstrap Δ vs exp209 ----
        bt = S.boot_transfer(sse_w, sse_base, n, group=group, B=4000)
        btw = S.boot_transfer(sse_w, sse_base, n, group=None, B=4000)
        print(f"  bootstrap vs exp209: group Δ{bt['mean']:+.4f} p95{bt['p95']:+.4f} P(改善){bt['p_improve']:.3f} | "
              f"well Δ{btw['mean']:+.4f} p95{btw['p95']:+.4f} P{btw['p_improve']:.3f}")
        # reshape-only robustness (warp 抜き blend vs exp209)
        btnw = S.boot_transfer(sse_nw, sse_base, n, group=group, B=4000)
        print(f"  reshape-only(warp抜き) vs exp209: group Δ{btnw['mean']:+.4f} p95{btnw['p95']:+.4f} P{btnw['p_improve']:.3f}"
              + ('  ← 単独では非頑健(p95>0)' if btnw['p95'] > 0 else '  ← 単独でも頑健'))


if __name__ == '__main__':
    main()
