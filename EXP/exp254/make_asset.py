#!/usr/bin/env python3
"""exp254: Kaggle にアップする「leak-free uk / exp195(k16)」資産を作る。

★なぜ uk/k16 は Kaggle で再生成せず既存成果物を使うか:
  - exp254 で GPU 化するのは **PF系(base/stiff/combined/cseg)** のみ。uk(クリギング)/k16(spline+kNN)は PF ではない。
  - exp219/gpu の CV NB は leak-free UK を「tw-group 5-fold で REF を fold 除外」で作るが、
    exp219/gpu/README.md が明記のとおり **これは deploy(全 train 参照)より弱く**、rescue が anchor を悪化させる
    (10.14→10.25。numba の per-well LOO では 10.08→9.57 で改善)。学習特徴に使うと deploy と不整合。
  - 既存の `EXP/exp213/oof_pf_arms.npz` の uk は **per-well LOO(deploy 相当の強さ)**、
    `EXP/exp221/exp195_honest_preds.npz` は **nested-LOO κ** で、いずれも leak-free かつ exp248/exp250 の学習と同一。
  → **PF だけ GPU で作り直し、uk/k16 は据置**が deploy 整合かつ最速。

出力: artifacts/uk_k16_drift.npz {well, id, uk_d, exp195_d}(canonical 順, **drift 空間** = arm_TVT − last_tvt)
  → Kaggle データセット `rogii-exp254-uk-k16-drift` として上げる(~30MB)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
LF = REPO / "EXP/exp248/artifacts/level_feats.parquet"   # exp248 で parity 検証済(drift 空間)
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
OUT = REPO / "EXP/exp254/artifacts/uk_k16_drift.npz"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lf = pd.read_parquet(LF, columns=["uk_d", "exp195_d"])
    wi = pd.read_parquet(XY, columns=["well", "id"])
    assert len(lf) == len(wi), (len(lf), len(wi))

    uk = lf["uk_d"].to_numpy(np.float32)
    k16 = lf["exp195_d"].to_numpy(np.float32)
    assert np.isfinite(uk).all() and np.isfinite(k16).all()
    print(f"rows={len(uk):,}  wells={wi['well'].nunique()}")
    print(f"  uk_d     mean/std = {uk.mean():+.3f}/{uk.std():.3f}")
    print(f"  exp195_d mean/std = {k16.mean():+.3f}/{k16.std():.3f}")

    np.savez_compressed(OUT, well=wi["well"].astype(str).to_numpy(),
                        id=wi["id"].astype(str).to_numpy(), uk_d=uk, exp195_d=k16)
    mb = OUT.stat().st_size / 1e6
    print(f"[saved] {OUT}  ({mb:.1f} MB)")
    print("→ Kaggle データセット `rogii-exp254-uk-k16-drift` として上げる")


if __name__ == "__main__":
    main()
