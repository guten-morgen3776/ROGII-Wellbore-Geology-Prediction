#!/usr/bin/env python3
"""exp295 deploy — 生成した提出 NB を **ローカルで end-to-end 実行**して検証する。

[[exp292-tabm-fifth-arm-is-public-best]]「NB は必ず e2e」/ exp293 §9-4(静的チェック全通過でも
実バグ2件が e2e でのみ出た)を受けた必須手順。

やること: NB の 4 セルを順に exec するだけ(パッチしない = 提出物そのものを走らせる)。
  - COMP_DIR は CONFIG セルのローカル・フォールバックで `EXP/exp262/artifacts/pseudo_root` に解決される
  - 井数は engine の `ROGII_MAX_TEST_WELLS` で絞る(既定 20)

使い方:
  ROGII_MAX_TEST_WELLS=20 EXP/exp008/.venv/bin/python EXP/exp295/deploy/run_e2e.py [NB名]
    NB名 省略時は F6 版(submission_exp295_f6_avg2b.ipynb)。
    V5 版は `run_e2e.py submission_exp295_v5_avg2b.ipynb`。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NB = HERE / (sys.argv[1] if len(sys.argv) > 1 else "submission_exp295_f6_avg2b.ipynb")
TAG = NB.stem.replace("submission_exp295_", "")
os.environ.setdefault("ROGII_MAX_TEST_WELLS", "20")

# NB ごとの期待マーカー(ログ目視用。実判定は submission の検証で行う)
EXPECT = {
    "f6_avg2b": {"folds": "5+5+5", "features": 441, "arms": 6},
    "v5_avg2b": {"folds": "5+5+5", "features": 421, "arms": 5},
}


def train_tvt_range() -> tuple[float, float]:
    """train 773井の TVT 実測レンジ(±200ft の余裕)を返す。判定基準を実データから取る."""
    import glob
    lo, hi = np.inf, -np.inf
    for f in sorted(glob.glob(str(REPO / "input" / "train" / "*__horizontal_well.csv")))[:120]:
        v = pd.read_csv(f, usecols=["TVT"])["TVT"].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = min(lo, v.min()), max(hi, v.max())
    return float(lo - 200), float(hi + 200)


TVT_LO, TVT_HI = train_tvt_range()


def main() -> int:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"[e2e] {NB.name}: code cells = {len(cells)}  "
          f"MAX_TEST_WELLS={os.environ['ROGII_MAX_TEST_WELLS']}", flush=True)

    g: dict = {"__name__": "__main__", "__file__": str(NB)}
    t0 = time.time()
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        print(f"\n{'=' * 70}\n[e2e] cell {i + 1}/{len(cells)}  ({len(src)} chars)\n{'=' * 70}",
              flush=True)
        exec(compile(src, f"<nb-cell-{i + 1}>", "exec"), g)
        print(f"[e2e] cell {i + 1} done ({time.time() - t0:.0f}s)", flush=True)

    # ---- submission の検証 ----
    sub_path = Path("submission.csv")
    if not sub_path.exists():
        print("✗ submission.csv が作られていない")
        return 1
    sub = pd.read_csv(sub_path)
    ok = True
    checks = [
        ("列が id,tvt", list(sub.columns) == ["id", "tvt"]),
        ("行数 > 0", len(sub) > 0),
        ("id が一意", sub["id"].is_unique),
        ("tvt が全て有限", bool(np.isfinite(sub["tvt"].to_numpy()).all())),
        # ★submission の tvt は **drift ではなく絶対 TVT**(train の TVT と同スケール、~1e4 ft)。
        #   2026-08-04 初版で `|tvt|<500` と書いて誤って FAIL を出した。範囲は実データから取る。
        ("tvt が train TVT の範囲内", TVT_LO <= float(sub["tvt"].min()) and float(sub["tvt"].max()) <= TVT_HI),
        ("井内 tvt の std が 100ft 未満(暴れていない)",
         float(sub.assign(w=sub["id"].str.rsplit("_", n=1).str[0]).groupby("w")["tvt"].std().max()) < 100),
    ]
    for name, cond in checks:
        print(f"[sub] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)
    print(f"[sub] rows={len(sub)} wells={sub['id'].str.rsplit('_', n=1).str[0].nunique()} "
          f"tvt mean={sub['tvt'].mean():+.4f} std={sub['tvt'].std():.4f} "
          f"p1={np.percentile(sub['tvt'],1):+.2f} p99={np.percentile(sub['tvt'],99):+.2f}")
    sub.to_csv(HERE / f"e2e_submission_sample_{TAG}.csv", index=False)
    print(f"\n[e2e] elapsed {(time.time() - t0)/60:.1f} min  -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
