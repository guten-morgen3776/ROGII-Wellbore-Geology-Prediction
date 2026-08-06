#!/usr/bin/env python3
"""C354 チェーン**単体**の smoke テスト(NB 全体を回さずに C354 部分だけ検証する)。

NB の e2e は UPF10 sidecar だけで 60分超かかるので、**C354 の移植が正しいか**を先に切り分ける。
上流4ドリフト(m2 / stride / warp / hmm)を作って `predict_fg2_nupf_a2_m2_geo5` を呼び、
yiyu の Kaggle 実行ログ(3井 visible test)に残る期待値と突合する。

  [M2]     mean=-0.832784 std=7.129217
  [STRIDE] mean=-2.502622 std=10.203408
  [FG2_NUPF_A2] fold0 -1.337290 / fold1 -1.093384 / fold2 -0.765221 / fold3 -0.572362 / fold4 -0.577213

★drift_hmm は **我々の exp224 HMM**(生成 NB のエンジン内 `compute_hmm_exp224_drift`)を使う。
  yiyu 側も同じ exp224 構成だが実装が別なので、C354 の fold 平均は**厳密一致しない**見込み。
  ゲートは「同オーダー・同符号で ±0.05 以内に入るか」で判定する(HMM の重みは A2 49列中の一部)。

使い方: python3 EXP/exp296/deploy/smoke_c354.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
from c354_arm import (GATE_C354_FOLD_MEAN, GATE_M2, GATE_STRIDE, build_test_index,  # noqa: E402
                      predict_c354, predict_m2_yiyu, predict_stride_yiyu, predict_warp_yiyu)

ASSETS = REPO / "yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets"
A2 = ASSETS / "rogii-full249-a2-geo5-deploy-assets-v001"
FG2 = ASSETS / "rogii-fg2-nupf-geo5-deploy-assets-v001"
D = ASSETS / "rogii-cv609-d-geo5-deploy-assets-v001"
WARP = ASSETS / "rogii-physical5fold-warp-arm-v001"
COMP = REPO / "input"
NB = REPO / "EXP/exp296/deploy/submission_exp296_v5_c354_6arm.ipynb"


def our_hmm_drift(test_df: pd.DataFrame) -> np.ndarray:
    """生成 NB のエンジンから `compute_hmm_exp224_drift` だけを取り出して実行する。"""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    engine = "".join(nb["cells"][2]["source"])
    # main() 以降は不要(重い import を避ける)。関数定義だけを exec する。
    head = engine[: engine.index("\ndef main(")]
    g: dict = {"__name__": "_c354_smoke_engine"}
    exec(compile(head, "<engine-head>", "exec"), g)
    t0 = time.time()
    out = np.asarray(g["compute_hmm_exp224_drift"](test_df, COMP), dtype=np.float32)
    print(f"[hmm:ours] total={time.time()-t0:.1f}s mean={out.mean():.6f} std={out.std():.6f}", flush=True)
    return out


def main() -> int:
    df = build_test_index(COMP)
    ids = df["id"].astype(str).to_numpy()
    print(f"[index] rows={len(df)} wells={df.well.nunique()}", flush=True)
    ok = True

    m2 = predict_m2_yiyu(COMP, D, ids)
    g1 = abs(m2.mean() - GATE_M2[0]) < 1e-5 and abs(m2.std() - GATE_M2[1]) < 1e-5
    print(f"[gate] {'OK  ' if g1 else '✗ NG'} M2 vs yiyu ログ"); ok &= g1

    st = predict_stride_yiyu(COMP, A2, ids)
    g2 = abs(st.mean() - GATE_STRIDE[0]) < 1e-5 and abs(st.std() - GATE_STRIDE[1]) < 1e-5
    print(f"[gate] {'OK  ' if g2 else '✗ NG'} STRIDE vs yiyu ログ"); ok &= g2

    wp = predict_warp_yiyu(COMP, WARP, df)
    hm = our_hmm_drift(df)

    c = predict_c354(COMP, A2, FG2, D, ids, wp, hm, st, m2)
    # fold 平均は deploy コードが内部で print する。ここでは全体の妥当性を見る。
    g3 = bool(np.isfinite(c).all()) and c.shape == (len(df),)
    print(f"[gate] {'OK  ' if g3 else '✗ NG'} C354 shape/finite  ({c.shape}, finite={np.isfinite(c).all()})")
    ok &= g3
    exp_mean = float(np.mean(GATE_C354_FOLD_MEAN))
    g4 = abs(c.mean() - exp_mean) < 0.05
    print(f"[gate] {'OK  ' if g4 else '⚠   '} C354 平均 {c.mean():+.6f} vs yiyu fold平均の平均 {exp_mean:+.6f} "
          f"(Δ={c.mean()-exp_mean:+.6f}, 許容 ±0.05)"); ok &= g4

    np.save(HERE / "smoke_c354_drift.npy", c)
    print(f"\n[smoke] -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
