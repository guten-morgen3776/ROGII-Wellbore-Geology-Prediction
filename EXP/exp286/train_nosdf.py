#!/usr/bin/env python3
"""exp286 — CNN-SDF を持たない ModelB を学習する(A: naive / B: strict / C: rebuilt).

exp283/train_modelb.py を **書き換えずに** import して使う。
  * A(naive) / B(strict) は --drop-cols だけで実現できるので素通し。
  * C(rebuilt) は build_matrix を wrap して penta 族の SDF 抜き版 5列を足す。

学習条件は exp283 v6arm_s42 と完全に同一(fold=exp276 foldmap_geo / seed=42 /
LGB ハイパラ既定 / n_splits=5)。変わるのは列だけ。

使用例:
  python3 train_nosdf.py --variant naive
  python3 train_nosdf.py --variant strict
  python3 train_nosdf.py --variant rebuilt --n-jobs 6
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
E283 = REPO / "EXP" / "exp283"


def load_tm():
    """exp283/train_modelb.py をモジュールとして読み込む(ファイルは一切変更しない)."""
    spec = importlib.util.spec_from_file_location("exp283_train_modelb", E283 / "train_modelb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp283_train_modelb"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ C: 再構築列

def add_rebuilt_penta(work: pd.DataFrame) -> list[str]:
    """penta 族(add_cross_m2 (c))を **SDF 抜き**で作り直す 5列.

    元:  penta = (sg + warp_sg + hmm_sg + sdf_sg + m2) / 5
         stack = [sg, warp_sg, hmm_sg, sdf_sg, m2, mb, mm, base, warp, hmm, sdf]  (11)
    本:  quadm2 = (sg + warp_sg + hmm_sg + m2) / 4
         stack  = [sg, warp_sg, hmm_sg, m2, mb, mm, base, warp, hmm]              (9)

    ★quad 族(blend_quad_sg_d / src_stack_quad_*)の再構築はしない。sdf を抜いた quad は
      既存の tri 族(blend_tri_sg_d / src_stack_tri_*)と定義が完全一致するため
      (exp283/train_modelb.py:389-395)。二重に足すと純粋な重複列になる。
    """
    cols: list[str] = []

    def add(name, v):
        work[name] = np.asarray(v, dtype=np.float32)
        cols.append(name)

    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    sg, warp_sg, hmm_sg = f("sg_prop_d"), f("warp_sg_prop_d"), f("hmm_sg_prop_d")
    m2 = f("m2_base_d")
    mb, mm = f("memb_prop_best_d"), f("memb_prop_mean_d")
    base, warp, hmm = f("public_lgb_base_d"), f("warp_base_d"), f("hmm_base_d")

    quadm2 = ((sg + warp_sg + hmm_sg + m2) / 4.0).astype(np.float32)
    add("blend_quadm2_sg_d", quadm2)
    add("blend_quadm2_minus_exp249_base", quadm2 - base)
    stack = np.vstack([sg, warp_sg, hmm_sg, m2, mb, mm, base, warp, hmm]).astype(np.float32)
    add("src_stack_quadm2_std", np.nanstd(stack, axis=0))
    add("src_stack_quadm2_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_quadm2_mean", np.nanmean(stack, axis=0))
    print(f"[rebuilt] added {len(cols)} SDF-free penta cols: {cols}", flush=True)
    return cols


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["naive", "strict", "rebuilt"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--tag", default=None)
    a, rest = ap.parse_known_args(argv)

    spec = json.loads((ART / "sdf_columns.json").read_text())
    v = spec["variants"][a.variant]
    tag = a.tag or f"{a.variant}_s{a.seed}"

    tm = load_tm()

    if a.variant == "rebuilt":
        orig_build = tm.build_matrix

        def build_with_rebuilt(args):
            work, feats, meta = orig_build(args)
            new = add_rebuilt_penta(work)
            meta = dict(meta)
            meta["n_rebuilt_penta"] = len(new)
            return work, list(dict.fromkeys(feats + new)), meta

        tm.build_matrix = build_with_rebuilt

    argv2 = [
        "--features", "v6arm",
        "--tag", tag,
        "--out-root", str(ART / "modelb"),
        "--drop-cols", ",".join(v["drop_patterns"]),
        "--expect-cols", str(v["expect_cols"]),
        "--seed", str(a.seed),
        "--n-jobs", str(a.n_jobs),
        "--n-splits", "5",
        "--foldmap-geo", str(REPO / "EXP" / "exp276" / "foldmap_geo.json"),
    ] + rest

    print(f"=== exp286 variant={a.variant} tag={tag} expect_cols={v['expect_cols']} ===", flush=True)
    print(f"    note: {v['note']}", flush=True)
    rc = tm.main(argv2)

    # ---- 事後ゲート: 出来上がった features.json に SDF 依存列が残っていないこと
    fj = ART / "modelb" / tag / "features.json"
    if fj.exists():
        feats = json.loads(fj.read_text())
        leaked_named = [c for c in feats if "sdf" in c.lower()]
        leaked_hidden = [c for c in feats if c in set(spec["hidden_sdf"])]
        print(f"[gate] 残存 名前sdf={len(leaked_named)} 隠れsdf={len(leaked_hidden)}", flush=True)
        if a.variant in ("strict", "rebuilt") and (leaked_named or leaked_hidden):
            raise SystemExit(f"SDF 依存列が残っている: {leaked_named + leaked_hidden}")
        if a.variant == "naive" and not leaked_hidden:
            raise SystemExit("naive なのに隠れ SDF 列が残っていない = 設計の前提が崩れている")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
