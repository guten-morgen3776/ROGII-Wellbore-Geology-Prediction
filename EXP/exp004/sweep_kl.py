"""
exp004 hyperparameter sweep — K(近傍井数) と L(flatブレンド長) を分離して実測。

目的: README の表(K=10/L=4000 ... K=4/L=40000)は **KとLを同時に動かしている**ため
K単独の効果が交絡している。ここでは
  (A) L を固定して K だけ振る   -> 「Kは本当に小さいほど良いか?(K≤4を含む)」
  (B) K を固定して L だけ振る   -> 「L の効き方(保守化 vs 攻め)」
  (C) 元の表の対角(K,L同時)     -> 再現確認
を、reference 構築を1回だけ共有して高速に測る。

各セルで pooled RMSE / per-well median / wins-vs-flat を出す。
"""
from __future__ import annotations

import glob
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

import exp004_offset_spatial as E  # build_reference, predict_well, rmse, FORMS, INPUT

# --- 1回だけ: reference 構築 + 全坑井の必要列をメモリに preload -----------------
_FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
print(f"[sweep] reference 構築中 ({len(_FILES)} 坑井) ...", flush=True)
REF, CLOUD = E.build_reference(_FILES)

print("[sweep] 全坑井 preload 中 ...", flush=True)
WELLS = []  # (wid, df) のリスト。df は CV と同じ dropna 済み。
for f in _FILES:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
        subset=["TVT", "Z", "X", "Y"]
    )
    WELLS.append((w, df))
print(f"[sweep] preload 完了 ({len(WELLS)} 坑井)\n", flush=True)


def score_config(args):
    """1つの (k, blend_l) で全坑井を回し pooled/pwmed/wins を返す。"""
    k, blend_l = args
    sse = 0.0
    n = 0
    perwell = []
    flatwell = []
    for w, df in WELLS:
        out = E.predict_well(df, w, REF, CLOUD, k=k, blend_l=blend_l)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        true = df.TVT.values[ev]
        sp = pred[ev]
        fl = np.full(ev.sum(), anchor)
        sse += float(np.sum((sp - true) ** 2))
        n += int(true.size)
        perwell.append(E.rmse(sp, true))
        flatwell.append(E.rmse(fl, true))
    perwell = np.array(perwell)
    flatwell = np.array(flatwell)
    return {
        "K": k,
        "L": blend_l,
        "pooled": float(np.sqrt(sse / n)),
        "pwmed": float(np.median(perwell)),
        "wins": int(np.sum(perwell < flatwell)),
        "nwells": int(perwell.size),
    }


def run_grid(name, configs):
    print(f"=== {name} ===", flush=True)
    # fork で REF/CLOUD/WELLS を copy-on-write 共有(macOS の既定 spawn を回避)
    ctx = mp.get_context("fork")
    with ctx.Pool(min(8, len(configs))) as pool:
        rows = pool.map(score_config, configs)
    rows.sort(key=lambda r: (r["K"], r["L"]))
    print(f"{'K':>4} {'L':>9} | {'pooled':>8} {'pwmed':>7} {'wins':>5}")
    print("-" * 42)
    best = min(rows, key=lambda r: r["pooled"])
    for r in rows:
        mark = "  <-- pooled min" if r is best else ""
        print(f"{r['K']:>4} {r['L']:>9.0f} | {r['pooled']:>8.4f} "
              f"{r['pwmed']:>7.4f} {r['wins']:>5}{mark}")
    print(flush=True)
    return rows


if __name__ == "__main__":
    # flat baseline(参考): K を 0 相当にはできないので E の run で別途。ここでは省略。
    # (A) L 固定 = 40000(ブレンドほぼoff)で K を 1..15
    A = [(k, 40000.0) for k in [1, 2, 3, 4, 5, 6, 8, 10, 15]]
    run_grid("A) L=40000 固定で K スイープ (K単独の効果)", A)

    # (B) K 固定 = 4 で L を 500..1e9
    B = [(4, L) for L in [500, 1000, 2000, 4000, 8000, 16000, 40000, 100000, 1e9]]
    run_grid("B) K=4 固定で L スイープ (flatブレンドの効き)", B)

    # (C) 元の表の対角(K,L同時)= 再現確認
    C = [(10, 4000.0), (6, 12000.0), (5, 16000.0), (4, 40000.0)]
    run_grid("C) 元の表の対角 (K,L同時, 再現確認)", C)

    # (D) 小Kでブレンドを強める/弱める: K=2,3 で L を振り、退化を保守化で救えるか
    D = [(k, L) for k in [2, 3] for L in [2000, 8000, 40000]]
    run_grid("D) 小K x L (退化を保守化で救えるか)", D)
