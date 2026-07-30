#!/usr/bin/env python3
"""exp285 STEP0 — SDF 源を canonical 行順・drift 空間・float64 で 1 npz に束ねる。

★_true_abs は必ず exp264(float64)から取る。exp284/arm284_canonical.npz の _true_abs は
  float32 で、build_sidecars.py の `assert max|_true_abs - (target+last_tvt)| < 1e-3` に対し
  マージンが 1.07x しかない(float32 丸めで 4.7e-4)。float64 なら余裕 2.1x。

★復号ハイパラフリーのセルのみを処置に使う(選択バイアスの排除):
  argmin_sg の savgol(101,3) / vit_best の penalty 0.05・seg_w 0 / fused の 0.5-0.5 は
  いずれも **773 井 OOF の上で選ばれた**ハイパラ。片側にだけ選択バイアスが乗るので処置に使わない。
  argmin は「|sdf| の argmin」以外の自由度を持たない。代償は standalone 0.018ft のみ
  (avg_argmin 7.5081 vs avg_argmin_sg 7.4904)。

出力: artifacts/sdf_sources.npz + sdf_sources_meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
E264 = REPO / "EXP/exp264/arm264_canonical.npz"
E284 = REPO / "EXP/exp284/artifacts/arm284_canonical.npz"
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
OUT = REPO / "EXP/exp285/artifacts/sdf_sources.npz"
N = 3_783_989

SRC = {
    "sdf_e264": (E264, "exp264_argmin"),      # v3.1 argmin      = V0 (exp276 現行)
    "sdf_v351": (E284, "e284_v351_argmin"),   # v3.51 argmin     = C1 対照(同品質・別 draw)
    "sdf_avg":  (E284, "e284_avg_argmin"),    # 2版マップ平均     = T1 本命
}
EXPECT_RMSE = {"sdf_e264": 8.0830, "sdf_v351": 8.0256, "sdf_avg": 7.5081}


def main() -> int:
    z264 = np.load(E264, allow_pickle=True)
    true_abs = z264["_true_abs"].astype(np.float64)
    assert true_abs.dtype == np.float64 and true_abs.shape == (N,)

    xy = pd.read_parquet(XY, columns=["well", "target", "last_tvt"])
    assert len(xy) == N and xy["well"].nunique() == 773, f"Xy rows={len(xy)}"
    tgt = xy["target"].to_numpy(np.float64)
    lt = xy["last_tvt"].to_numpy(np.float64)

    d = float(np.max(np.abs(true_abs - (tgt + lt))))
    assert d < 1e-3, f"[G-3 行順] max|Δ|={d:.3e}"
    per = float(np.sqrt(np.mean(tgt ** 2)))
    assert abs(per - 15.9099) < 1e-3, f"[G-5 集計] persistence={per:.4f}"
    print(f"[G-3] 行順 max|Δ| = {d:.3e} (< 1e-3, 余裕 {1e-3/d:.2f}x)")
    print(f"[G-5] flat persistence = {per:.4f} (期待 15.9099)")

    out: dict[str, np.ndarray] = {"_true_abs": true_abs}
    meta: dict = {"row_order_max_abs_dev": d, "persistence": per, "sources": {}}
    for tag, (p, k) in SRC.items():
        v = np.load(p, allow_pickle=True)[k].astype(np.float64)
        assert v.shape == (N,), f"{tag}: shape {v.shape}"
        r = float(np.sqrt(np.mean((v - tgt) ** 2)))
        assert abs(r - EXPECT_RMSE[tag]) < 5e-3, f"[G-4] {tag}: {r:.4f} != {EXPECT_RMSE[tag]}"
        out[tag] = v
        meta["sources"][tag] = {"npz": str(p), "key": k, "rmse": r}
        print(f"  {tag:10s} <- {p.name}:{k:20s} RMSE={r:.4f}")

    # EXT-B 用ヘッジ源(源配列の算術平均 = 列は増えないので dup 多重度は不変)
    out["sdf_half"] = 0.5 * (out["sdf_e264"] + out["sdf_avg"])
    meta["sources"]["sdf_half"] = {
        "key": "0.5*sdf_e264 + 0.5*sdf_avg",
        "rmse": float(np.sqrt(np.mean((out["sdf_half"] - tgt) ** 2)))}
    print(f"  {'sdf_half':10s} <- 0.5*(e264+avg)                    "
          f"RMSE={meta['sources']['sdf_half']['rmse']:.4f}")

    # novelty ゲート専用(学習には渡さない)
    out["ver_abs"] = np.abs(out["sdf_e264"] - out["sdf_v351"])

    # ★G-6 恒久ゲート: sdf_avg は「予測値の縮み」ではなく「マップ平均 → 復号」= 非線形。
    #   これを線形平均と混同すると機序の説明が丸ごと誤りになる。
    lin = float(np.max(np.abs(out["sdf_avg"] - 0.5 * (out["sdf_e264"] + out["sdf_v351"]))))
    assert lin > 10.0, f"[G-6] sdf_avg が線形平均とほぼ一致({lin:.2f}ft)。機序の記述を見直せ"
    meta["avg_vs_arith_mean_max_dev_ft"] = lin
    meta["avg_vs_arith_mean_rms_dev_ft"] = float(
        np.sqrt(np.mean((out["sdf_avg"] - 0.5 * (out["sdf_e264"] + out["sdf_v351"])) ** 2)))
    print(f"[G-6] sdf_avg vs 算術平均: max|Δ|={lin:.2f}ft  rms={meta['avg_vs_arith_mean_rms_dev_ft']:.3f}ft"
          f"  → マップ空間の融合であって縮みではない")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    (OUT.parent / "sdf_sources_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\n[ok] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
