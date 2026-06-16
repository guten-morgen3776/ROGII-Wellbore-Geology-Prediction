"""
exp064 Step 6 — 敵対的検証: ビームの「viterbi比 −0.16」は本物の decoder 効果か、
脆いエイリアス flip の reshuffle か。2軸を分離する。

軸1（numerics, 交絡）: fp16(Kaggle ref) → fp32(local) で viterbi がどれだけ動くか
   = ref(oof_per_well_rmse.csv) vs out_gate_a.csv（同じViterbi, SDF精度だけ違う）
軸2（decoder, 本命）: 同一 fp32 SDF 上で beam vs viterbi がどれだけ動くか
   = beam_best_per_well.csv vs out_gate_a.csv（SDF同一, デコーダだけ違う）

軸2が「広く薄く改善」なら本物、「少数井の符号ランダム flip」なら脆い。
さらに pooled 寄与を SSE 分解し、改善が何井に住むかを示す。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = REPO / "EXP/exp064"


def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    m = np.isfinite(rmse) & (n > 0)
    return float(np.sqrt(np.sum((rmse[m] ** 2) * n[m]) / np.sum(n[m])))


def main():
    beam_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "out/beam_best_per_well.csv"
    vit = pd.read_csv(EXP / "out_gate_a.csv")[["well", "rmse", "rmse_pers", "n_eval"]].rename(columns={"rmse": "vit"})
    beam = pd.read_csv(beam_csv)[["well", "rmse"]].rename(columns={"rmse": "beam"})
    ref = pd.read_csv(REPO / "EXP/exp063/results-14/oof_per_well_rmse.csv")[["well", "rmse"]].rename(columns={"rmse": "ref16"})
    w = vit.merge(beam, on="well").merge(ref, on="well")

    print("=" * 72)
    print(f"pooled:  ref(fp16)={pooled(w.ref16,w.n_eval):.4f}  viterbi(fp32)={pooled(w.vit,w.n_eval):.4f}  "
          f"beam(fp32)={pooled(w.beam,w.n_eval):.4f}  pers={pooled(w.rmse_pers,w.n_eval):.4f}")

    print("\n--- 軸1 numerics (fp16->fp32, 同じViterbi) ---")
    d1 = w.vit - w.ref16
    print(f"  per-well Δ: mean={d1.mean():+.3f}  mean|Δ|={d1.abs().mean():.3f}  std={d1.std():.3f}  "
          f">1ft動いた井={100*(d1.abs()>1).mean():.0f}%")

    print("\n--- 軸2 decoder (beam vs viterbi, 同一fp32 SDF) ---")
    d2 = w.beam - w.vit
    print(f"  per-well Δ: mean={d2.mean():+.3f}  mean|Δ|={d2.abs().mean():.3f}  std={d2.std():.3f}  "
          f">1ft動いた井={100*(d2.abs()>1).mean():.0f}%")
    print(f"  beam<viterbi(改善)={100*(d2<0).mean():.1f}%  改善井 mean gain={-d2[d2<0].mean():.2f}  悪化井 mean loss={d2[d2>0].mean():.2f}")

    # 改善の集中度: SSE 分解（pooled は SSE 加重）
    sse_b = (w.beam ** 2) * w.n_eval
    sse_v = (w.vit ** 2) * w.n_eval
    dsse = sse_b - sse_v                       # <0 = beam が SSE を減らした
    tot = sse_v.sum()
    print(f"\n  pooled 改善の SSE 内訳: total ΔSSE/SSE = {dsse.sum()/tot*100:+.2f}%  "
          f"(= pooled {pooled(w.vit,w.n_eval):.3f} -> {pooled(w.beam,w.n_eval):.3f})")
    top = dsse.sort_values().head(10)
    print(f"  改善 top10 井の ΔSSE 寄与 = {top.sum()/abs(dsse[dsse<0].sum())*100:.0f}% of all gains "
          f"(少数集中ならfragile)")

    # 比較: 軸2の effect は軸1のnoise内か
    print("\n[verdict] decoder効果(軸2 mean Δ={:+.3f}) vs numerics noise(軸1 mean|Δ|={:.3f})".format(d2.mean(), d1.abs().mean()))
    if abs(d2.mean()) < 0.5 * d1.abs().mean():
        print("  -> decoder の平均効果は numerics ノイズ床に対し小さい（脆さ/限界的の疑い）")
    else:
        print("  -> decoder の平均効果は numerics ノイズ床を超える（本物の系統効果）")


if __name__ == "__main__":
    main()
