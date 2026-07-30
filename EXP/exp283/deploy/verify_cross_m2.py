#!/usr/bin/env python3
"""exp283 — deploy の add_cross_m2 が学習側(EXP/exp283/train_modelb.py)と bit 一致することを検証。

deploy 用にコピーした実装が将来ずれるのを防ぐための機械的ゲート。
  python3 verify_cross_m2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_cross_features as dep          # deploy 側
import train_modelb as trn                  # 学習側

NEEDED = ["sg_prop_d", "warp_sg_prop_d", "hmm_sg_prop_d", "sdf_sg_prop_d", "m2_sg_prop_d",
          "memb_prop_best_d", "memb_prop_mean_d", "public_lgb_base_d", "warp_base_d",
          "hmm_base_d", "sdf_base_d", "m2_base_d", "m3_base_d"]

rng = np.random.default_rng(20260727)
n = 5000
base = pd.DataFrame({c: rng.normal(0, 5, n).astype(np.float32) for c in NEEDED})

fails = 0
for with_sg in (False, True):
    a = base.copy(); b = base.copy()
    ca = trn.add_cross_m2(a, "exp249", with_sg)
    cb = dep.add_cross_m2(b, "exp249", with_sg)
    if ca != cb:
        print(f"★列名が不一致 with_sg={with_sg}: train-only={set(ca)-set(cb)} deploy-only={set(cb)-set(ca)}")
        fails += 1
        continue
    worst = max(float(np.max(np.abs(a[c].to_numpy(np.float64) - b[c].to_numpy(np.float64)))) for c in ca)
    ok = worst == 0.0
    fails += 0 if ok else 1
    print(f"  with_sg={with_sg!s:5s} cols={len(ca):2d}  max|Δ|={worst:.3e}  {'PASS(bit一致)' if ok else '★FAIL'}")

print("★verify_cross_m2:", "PASS" if fails == 0 else f"FAIL ({fails})")
raise SystemExit(0 if fails == 0 else 2)
