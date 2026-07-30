#!/usr/bin/env python3
"""exp288 — geo_v5na(411列)に `cons_*` を足して学習する.

exp276/train_modelb.py を **1バイトも変えずに** import し、`build_matrix` を wrap して
`cons_*` を追加する(exp286/train_nosdf.py と同型)。

variant:
  none   411列  再現ゲート(geo_v5na の OOF と max|Δ|=0 になるはず)
  msign  415列  median 2 + 符号 2         ← ユーザ仮説の最小形
  msr    418列  mean/std/range 5 + minus 2 ← 対照
  full   422列  上記 11列すべて

使用例:
  python3 train_cons.py --variant msign
  python3 train_cons.py --variant none --n-estimators 30   # 配線確認だけ(速い)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
E276 = REPO / "EXP" / "exp276"

sys.path.insert(0, str(E))
import build_cons_features as bcons  # noqa: E402

EXPECT_COLS = {"none": 411, "msign": 415, "msr": 418, "full": 422}
V5NA_OOF = E276 / "artifacts" / "modelb" / "geo_v5na" / "oof.npy"


def load_tm():
    """exp276/train_modelb.py をモジュールとして読み込む(ファイルは変更しない)."""
    spec = importlib.util.spec_from_file_location("exp276_train_modelb", E276 / "train_modelb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp276_train_modelb"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(EXPECT_COLS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--tag", default=None)
    a, rest = ap.parse_known_args(argv)
    tag = a.tag or f"{a.variant}_s{a.seed}"

    tm = load_tm()
    orig_build = tm.build_matrix
    gate_info: dict = {}

    def build_with_cons(args):
        work, feats, meta = orig_build(args)
        # ---- ゲート2: 除外した4列が本当に既存列と一致するか
        gate_info["dup"] = bcons.verify_duplicates(work)
        new = bcons.add_cons_features(work, a.variant)
        if new:
            # ---- ゲート3: target 相関
            gate_info["leak"] = bcons.leak_check(work, new, work["target"].to_numpy(float))
        meta = dict(meta)
        meta["n_cons"] = len(new)
        meta["cons_variant"] = a.variant
        return work, list(dict.fromkeys(feats + new)), meta

    tm.build_matrix = build_with_cons

    argv2 = [
        "--features", "v5na",
        "--tag", tag,
        "--out-root", str(ART / "modelb"),
        "--expect-cols", str(EXPECT_COLS[a.variant]),
        "--seed", str(a.seed),
        "--n-jobs", str(a.n_jobs),
        "--n-splits", "5",
        "--foldmap-geo", str(E276 / "foldmap_geo.json"),
    ] + rest

    print(f"=== exp288 variant={a.variant} tag={tag} expect_cols={EXPECT_COLS[a.variant]} ===", flush=True)
    rc = tm.main(argv2)

    # ---- ゲート1: variant=none は geo_v5na と bit 一致するはず
    out_dir = ART / "modelb" / tag
    oof = out_dir / "oof.npy"
    if a.variant == "none" and oof.exists() and V5NA_OOF.exists() and not rest:
        import numpy as np
        d = float(np.max(np.abs(np.load(oof) - np.load(V5NA_OOF))))
        gate_info["repro_max_abs_delta_vs_geo_v5na"] = d
        print(f"[gate1] variant=none vs exp276 geo_v5na  max|Δ| = {d:.3e}", flush=True)
        if d > 0.0:
            raise SystemExit(f"再現ゲート失敗: wrapper が既存経路を変えている (max|Δ|={d:.3e})")
        print("[gate1] PASS — wrapper は既存経路を汚していない", flush=True)

    if gate_info and out_dir.exists():
        (out_dir / "exp288_gates.json").write_text(json.dumps(gate_info, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
