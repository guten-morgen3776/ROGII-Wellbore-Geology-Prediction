"""
exp004 : 52坑井LBの「最悪ケース(上側裾)」を最小化する設定を探す。

狙い: public は52坑井プール(std≈1.6)。pooled最小(L=40000)は平均最良だが、小標本の
pooled は**少数の大外し坑井に支配される**ため、保守化(L小=flat寄り, wins増)で上側裾
(90/95/99%ile)が下がるなら、LBの下振れリスクを減らせる。各設定で 52坑井ブートストラップの
mean だけでなく上側裾を比較する。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import exp004_offset_spatial as E

rng = np.random.RandomState(7)
FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
print(f"[robust] reference 構築 ({len(FILES)}) ...", flush=True)
REF, CLOUD = E.build_reference(FILES)

print("[robust] 全坑井 preload ...", flush=True)
WELLS = []
for f in FILES:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
        subset=["TVT", "Z", "X", "Y"])
    WELLS.append((w, df))


def perwell_sse(k, blend_l):
    sse, nev, wins = [], [], 0
    for w, df in WELLS:
        out = E.predict_well(df, w, REF, CLOUD, k=k, blend_l=blend_l)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        true = df.TVT.values[ev]
        sp = pred[ev]
        sse.append(float(np.sum((sp - true) ** 2)))
        nev.append(int(true.size))
        if E.rmse(sp, true) < E.rmse(np.full(true.size, anchor), true):
            wins += 1
    return np.array(sse), np.array(nev), wins


def boot(sse, nev, m=52, B=20000):
    idx = np.arange(len(sse))
    out = np.empty(B)
    for b in range(B):
        s = rng.choice(idx, size=m, replace=False)
        out[b] = np.sqrt(sse[s].sum() / nev[s].sum())
    return out


CONFIGS = [(3, 40000.0), (4, 40000.0), (3, 16000.0), (4, 16000.0),
           (3, 8000.0), (4, 8000.0), (3, 4000.0)]

print(f"\n{'K':>3} {'L':>7} | {'pooled773':>9} {'wins':>5} | "
      f"{'boot_mean':>9} {'90%':>6} {'95%':>6} {'99%':>6}  (52坑井 LB分布)")
print("-" * 78)
LB = 14.419
results = []
for k, L in CONFIGS:
    sse, nev, wins = perwell_sse(k, L)
    pooled = np.sqrt(sse.sum() / nev.sum())
    bs = boot(sse, nev)
    p90, p95, p99 = np.percentile(bs, [90, 95, 99])
    results.append((k, L, pooled, wins, bs.mean(), p90, p95, p99))
    print(f"{k:>3} {L:>7.0f} | {pooled:>9.4f} {wins:>5} | "
          f"{bs.mean():>9.3f} {p90:>6.2f} {p95:>6.2f} {p99:>6.2f}")

print("\n解釈: 上側裾(95/99%)が小さい設定ほど『52坑井で大きく外す確率』が低い=LB下振れに強い。")
print(f"参考: 現提出相当のLB={LB}。各設定で LB 以上になる確率も併記:")
for k, L, pooled, wins, mean, p90, p95, p99 in results:
    sse, nev, _ = perwell_sse(k, L)
    bs = boot(sse, nev)
    pr = float((bs >= LB).mean() * 100)
    print(f"  K={k} L={L:>6.0f}: P(52坑井pooled >= {LB}) = {pr:4.1f}%")
