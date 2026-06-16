"""
exp064 Step 3 — honest 773 CV + 粗グリッド sweep（ビーム vs viterbi baseline / persistence）

参照値（同一 fp32 キャッシュ SDF 上）:
  persistence pooled = 15.9099 （公式一致, checksum）
  viterbi   pooled = 14.8691 （現行デコーダ baseline。15.026 でなくこれが apples-to-apples）
  PF                = 11.08  （exp012/exp031, 別手法の到達点。doc §8 のバー）

使い方:
  EXP/exp008/.venv/bin/python run_cv.py default      # 既定パラメータで 773 CV
  EXP/exp008/.venv/bin/python run_cv.py sweep1        # (MOM, KAPPA, agg) 粗グリッド
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from decode import load_all, score_preloaded, viterbi_decode_future, _decode_one
from beam import beam_decode_future

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = REPO / "EXP/exp064/out"
OUT.mkdir(exist_ok=True)

VITERBI_BASE = 14.8691
PERS_BASE = 15.9099
PF_BAR = 11.08

DEFAULT = dict(K=32, K_seed=8, rate_spread=3.0, MOM=0.96, KAPPA=0.05,
               ALPHA=1.0, win=16, COST_CAP=1.0, temp=0.5, div_bucket=2.0, agg="wmean")


def run_one(data, tag, **params):
    p = {**DEFAULT, **params}
    t0 = time.time()
    df, pooled, pp = score_preloaded(beam_decode_future, data, **p)
    win_rate = float((df["rmse"] < df["rmse_pers"]).mean())
    dt = time.time() - t0
    print(f"[{tag}] pooled={pooled:.4f}  (Δvs_viterbi={pooled-VITERBI_BASE:+.4f}, "
          f"Δvs_pers={pooled-PERS_BASE:+.4f})  per-well-median={df.rmse.median():.3f}  "
          f"pers-win%={win_rate*100:.1f}  [{dt:.0f}s]  {params}")
    return df, pooled


def dump_oof(data, out_csv, **params):
    """best 構成で per-point OOF を吐く（id, well, tvt_pred, tvt_true; 評価ゾーンのみ）。
    oof_orthogonality.py（lin2 stack 増分ゲート）の入力。id idx=元行index。"""
    p = {**DEFAULT, **params}
    rows = []
    for npz in data:
        pred_orig, ps, o_len, orig_tvt = _decode_one(npz, beam_decode_future, **p)
        if ps >= o_len - 1:
            continue
        well = npz["__well__"]
        for j in range(ps + 1, o_len):
            rows.append((f"{well}_{j}", well, float(pred_orig[j]), float(orig_tvt[j])))
    odf = pd.DataFrame(rows, columns=["id", "well", "tvt_pred", "tvt_true"])
    odf.to_csv(out_csv, index=False)
    print(f"[dump] wrote {len(odf):,} eval points -> {out_csv}")
    return odf


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "default"
    print(f"[run_cv] loading cache ...")
    data = load_all()
    print(f"[run_cv] {len(data)} wells loaded. baselines: viterbi={VITERBI_BASE} pers={PERS_BASE} PF={PF_BAR}\n")

    if mode == "default":
        df, pooled = run_one(data, "default", **{})
        df.to_csv(OUT / "beam_default_per_well.csv", index=False)

    elif mode == "sweep1":
        # Stage 1: 慣性(MOM) × 平滑(KAPPA) × 集約(agg=wmean固定)。K=32,win=16,CAP=1.0
        results = []
        for MOM in (0.90, 0.95, 0.98):
            for KAPPA in (0.02, 0.05, 0.15, 0.40):
                tag = f"M{MOM}_K{KAPPA}"
                _, pooled = run_one(data, tag, MOM=MOM, KAPPA=KAPPA)
                results.append((MOM, KAPPA, pooled))
        rdf = pd.DataFrame(results, columns=["MOM", "KAPPA", "pooled"]).sort_values("pooled")
        rdf.to_csv(OUT / "sweep1.csv", index=False)
        print("\n[sweep1] best:\n", rdf.head(6).to_string(index=False))

    elif mode == "best":
        # sweep 後に確定した best 構成で per-well + OOF を出力（Step4 診断 / Step5 採否ゲート用）
        BEST = dict(MOM=0.9, KAPPA=0.005, agg="wmean")   # ★拡張sweep 勝者 (pooled 14.7085)
        df, pooled = run_one(data, "best", **BEST)
        df.to_csv(OUT / "beam_best_per_well.csv", index=False)
        dump_oof(data, OUT / "beam_best_oof.csv", **BEST)

    else:
        print(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
