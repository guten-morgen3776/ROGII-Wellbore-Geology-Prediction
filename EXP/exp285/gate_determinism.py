#!/usr/bin/env python3
"""exp285 G-DET — ★決定性ゲート。

exp285 の build_sidecars.py は exp276 の fork(出力先 + SDF 源の env 化 + --anchor-out-tag)。
**源を exp264 argmin に戻して再生成したものが exp276 の既存資産と一致するか**を確認する。

一致すれば:
  - env パッチ / 出力先変更が計算を1ミリも変えていない
  - sg pass は決定論的(乱数・並列順序に依存しない)
  - よって T1/C1/H1 と V0 の差は **SDF 源の差だけ**に帰属できる
不一致なら:
  - V0(=exp283 の v5na)を原点として使えない → exp285 内で V0 を 3本焼き直す必要がある

ついでに exp276 の資産が汚れていないこと(read-only で使えたこと)も md5 で記録する。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
E276 = REPO / "EXP/exp276/artifacts"
E285 = REPO / "EXP/exp285/artifacts"
TOL = 1e-6


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    res: dict = {}

    # ── anchor npy ───────────────────────────────────────────────────────────
    a276 = np.load(E276 / "anchors" / "sdf_oof.npy")
    a285 = np.load(E285 / "anchors" / "sdf_e264_oof.npy")
    d = float(np.max(np.abs(a276.astype(np.float64) - a285.astype(np.float64))))
    same_bytes = md5(E276 / "anchors" / "sdf_oof.npy") == md5(E285 / "anchors" / "sdf_e264_oof.npy")
    print(f"[anchor] rows {len(a276):,} vs {len(a285):,}  max|Δ|={d:.3e}  md5一致={same_bytes}")
    res["anchor"] = {"max_abs_diff": d, "md5_equal": same_bytes}

    # ── sidecar parquet(値で比較。parquet は圧縮メタが違いうるので md5 は参考) ──
    s276 = pd.read_parquet(E276 / "sidecars" / "sdf_sg_path_features.parquet")
    s285 = pd.read_parquet(E285 / "sidecars" / "sdf_e264_sg_path_features.parquet")
    assert list(s276.columns) == list(s285.columns), "列名/順序が不一致"
    assert len(s276) == len(s285)
    worst = {}
    for c in s276.columns:
        worst[c] = float(np.max(np.abs(s276[c].to_numpy(np.float64) - s285[c].to_numpy(np.float64))))
    mx = max(worst.values())
    bad = {k: v for k, v in worst.items() if v > TOL}
    print(f"[sidecar] {s276.shape} 列一致  max|Δ|(全17列)={mx:.3e}  超過列={len(bad)}")
    for k, v in sorted(bad.items(), key=lambda x: -x[1])[:5]:
        print(f"    {k}: {v:.3e}")
    res["sidecar"] = {"max_abs_diff": mx, "n_cols_over_tol": len(bad), "per_col": worst}

    verdict = bool(d <= TOL and mx <= TOL)
    res["GATE_PASS"] = verdict
    print(f"\n{'='*66}")
    print(f"★G-DET 判定: {'PASS' if verdict else 'FAIL'} "
          f"(源を exp264 に戻すと exp276 と{'一致' if verdict else '不一致'})")
    if verdict:
        print("  → V0 = exp283/v5na を原点として使ってよい。T1/C1/H1 の差は SDF 源のみに帰属する。")
    else:
        print("  → ★V0 を exp285 内で 3本焼き直すこと(+90分)。原点がずれている。")
    print("=" * 66)

    # exp276 資産の md5 スナップショット(汚染検知用)
    snap = {}
    for p in sorted(list((E276 / "anchors").glob("*.npy")) + [E276.parent / "foldmap_geo.json"]):
        snap[str(p.relative_to(REPO))] = md5(p)
    res["exp276_snapshot_md5"] = snap
    (E285 / "gate_determinism.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"wrote {E285/'gate_determinism.json'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
