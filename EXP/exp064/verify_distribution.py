"""
exp064 — C2 ギャップ閉じ: 「分布保持は無益か」を直接検証（敵対検証C2の指摘対応）

(A) temp_rel sweep: 相対温度で softmax を強制的に広げ、wmean が改善するか。
    temp=絶対0.5 は704ステップ累積スコア(O(10-100))に対し実質one-hot=best。
    temp_rel*std(scores) で重みを本当に分散させて、それでも pooled が改善しないなら
    「分布保持は(この sharp emission では)無益」が正しく確認される。
(B) per-well beam spread: best 構成で K本パスの点ごと spread を直接測る。
    spread≈0 なら collapse、spread大なのに wmean≈best なら「分布はあるが平均しても無益」。
"""
import numpy as np
import pandas as pd

from decode import load_all, score_preloaded, _decode_one
from beam import beam_decode_future

VIT = 14.8691
BEST = dict(MOM=0.9, KAPPA=0.005, agg="wmean")


def main():
    import time
    data = load_all()
    print(f"[verify_dist] {len(data)} wells", flush=True)

    # (A) temp_rel sweep（best 構成, wmean）
    print("=== (A) temp_rel sweep — 分布を強制的に広げて wmean が改善するか ===", flush=True)
    print(f"  {'config':<28}{'pooled':>10}{'dVit':>9}", flush=True)
    t0 = time.time()
    df, p, _ = score_preloaded(beam_decode_future, data, **BEST)
    print(f"  {'temp=0.5(abs, ~best)':<28}{p:>10.4f}{p-VIT:>+9.4f}   [{time.time()-t0:.0f}s]", flush=True)
    for tr in (0.3, 1.0, 3.0):
        t0 = time.time()
        df, p, _ = score_preloaded(beam_decode_future, data, **{**BEST, "temp_rel": tr})
        print(f"  {'temp_rel='+str(tr):<28}{p:>10.4f}{p-VIT:>+9.4f}   [{time.time()-t0:.0f}s]", flush=True)

    # (B) per-well beam spread（best 構成）— 分布が実在するか直接測る（~155井サンプル）
    print("\n=== (B) per-well beam spread（K本パスの点別 std, 評価ゾーン, 1/5サンプル）===", flush=True)
    spreads, ndistinct = [], []
    for npz in data[::5]:
        sdf = npz["sdf"].astype(np.float32)
        d = beam_decode_future(np.abs(sdf), int(npz["anchor_t_idx"]), 64, npz=npz, return_dist=True, **BEST)
        spreads.append(d["beam_std_mean"])
        ndistinct.append(d["n_distinct_final"])
    spreads = np.array(spreads); ndistinct = np.array(ndistinct)
    print(f"  beam分散(点別std[ft]の井平均): median={np.median(spreads):.3f}  mean={spreads.mean():.3f}  "
          f"p90={np.percentile(spreads,90):.3f}  max={spreads.max():.3f}")
    print(f"  collapse井(spread<0.1ft)= {100*(spreads<0.1).mean():.1f}%   spread>2ft井= {100*(spreads>2).mean():.1f}%")
    print(f"  最終点で異なるパス数: median={int(np.median(ndistinct))}  mean={ndistinct.mean():.1f}  (1=完全collapse)")
    print("\n[解釈] temp_rel で改善しない & beam分散が小 → 分布保持は無益（emission sharp）。")
    print("       beam分散は大なのに wmean≈best → 分布はあるが平均が役立たない（averaging無益）。")


if __name__ == "__main__":
    main()
