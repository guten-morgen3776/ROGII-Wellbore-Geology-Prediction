#!/usr/bin/env python3
"""exp296/exp297 deploy — 生成した提出 NB を **ローカルで end-to-end 実行**して検証する。

[[exp292-tabm-fifth-arm-is-public-best]]「NB は必ず e2e」/ exp293 §9-4(静的チェック全通過でも
実バグ2件が e2e でのみ出た)を受けた必須手順。NB の4セルを順に exec するだけ(パッチしない)。

★本 exp 固有のゲート — yiyu の Kaggle 実行ログ(3井 visible test)に残る期待値と突合する:
    [c354:m2]     mean=-0.832784 std=7.129217
    [c354:stride] mean=-2.502622 std=10.203408
  ※ `input/test`(3井)を COMP_DIR に使ったときのみ有効。pseudo_root を使う場合は参考値。

使い方:
  ROGII_MAX_TEST_WELLS=3 python3 EXP/exp296/deploy/run_e2e.py <NB への相対/絶対パス>
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_NB = HERE / "submission_exp296_v5_c354_6arm.ipynb"
NB = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_NB
TAG = NB.stem.replace("submission_", "")
os.environ.setdefault("ROGII_MAX_TEST_WELLS", "3")

GATES = {"c354:m2": (-0.832784, 7.129217), "c354:stride": (-2.502622, 10.203408)}


def train_tvt_range() -> tuple[float, float]:
    import glob
    lo, hi = np.inf, -np.inf
    for f in sorted(glob.glob(str(REPO / "input" / "train" / "*__horizontal_well.csv")))[:120]:
        v = pd.read_csv(f, usecols=["TVT"])["TVT"].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = min(lo, v.min()), max(hi, v.max())
    return float(lo - 200), float(hi + 200)


def main() -> int:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"[e2e] {NB.name}: code cells={len(cells)} MAX_TEST_WELLS={os.environ['ROGII_MAX_TEST_WELLS']}",
          flush=True)
    tvt_lo, tvt_hi = train_tvt_range()

    g: dict = {"__name__": "__main__", "__file__": str(NB)}
    buf, t0 = io.StringIO(), time.time()

    class _Tee(io.TextIOBase):
        def write(self, s):
            buf.write(s)
            return sys.__stdout__.write(s)

        def flush(self):
            sys.__stdout__.flush()

    with redirect_stdout(_Tee()):
        for i, c in enumerate(cells):
            src = "".join(c["source"])
            print(f"\n{'=' * 70}\n[e2e] cell {i + 1}/{len(cells)} ({len(src)} chars)\n{'=' * 70}", flush=True)
            exec(compile(src, f"<nb-cell-{i + 1}>", "exec"), g)
            print(f"[e2e] cell {i + 1} done ({time.time() - t0:.0f}s)", flush=True)

    log = buf.getvalue()
    ok = True

    # ---- yiyu ログとのゲート突合 ----
    for tag, (em, es) in GATES.items():
        m = re.search(rf"\[{re.escape(tag)}\] mean=(-?[\d.]+) std=([\d.]+)", log)
        if not m:
            print(f"[gate] ✗ NG {tag}: ログに出力が無い")
            ok = False
            continue
        gm, gs = float(m.group(1)), float(m.group(2))
        hit = abs(gm - em) < 1e-5 and abs(gs - es) < 1e-5
        print(f"[gate] {'OK  ' if hit else '⚠   '} {tag}: mean {gm:.6f} (期待 {em}) / "
              f"std {gs:.6f} (期待 {es})" + ("" if hit else "  ※井の集合が3井でない場合は不一致で正常"))

    # ---- submission の検証 ----
    sub_path = Path("submission.csv")
    if not sub_path.exists():
        print("✗ submission.csv が作られていない")
        return 1
    sub = pd.read_csv(sub_path)
    wsplit = sub["id"].str.rsplit("_", n=1).str[0]
    checks = [
        ("列が id,tvt", list(sub.columns) == ["id", "tvt"]),
        ("行数 > 0", len(sub) > 0),
        ("id が一意", sub["id"].is_unique),
        ("tvt が全て有限", bool(np.isfinite(sub["tvt"].to_numpy()).all())),
        ("tvt が train TVT の範囲内",
         tvt_lo <= float(sub["tvt"].min()) and float(sub["tvt"].max()) <= tvt_hi),
        ("井内 tvt の std が 100ft 未満", float(sub.assign(w=wsplit).groupby("w")["tvt"].std().max()) < 100),
    ]
    for name, cond in checks:
        print(f"[sub] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)
    print(f"[sub] rows={len(sub)} wells={wsplit.nunique()} tvt mean={sub['tvt'].mean():+.4f} "
          f"std={sub['tvt'].std():.4f}")
    sub.to_csv(HERE / f"e2e_submission_sample_{TAG}.csv", index=False)
    (HERE / f"e2e_log_{TAG}.txt").write_text(log, encoding="utf-8")
    print(f"\n[e2e] elapsed {(time.time() - t0) / 60:.1f} min -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
