#!/usr/bin/env python3
"""exp289 — geo_v5na(411列)に 17列(UPF10 + 生path4 + 差分3)を足して学習する.

[exp276/train_modelb.py](../exp276/train_modelb.py) を **1バイトも変えずに** import し、
`build_matrix` を wrap して列を追加する([exp288/train_cons.py](../exp288/train_cons.py) と同型)。

variant(README §4-2):
  none       411  再現ゲート(geo_v5na の OOF と max|Δ|=0 になるはず)
  upf_path   412  upf_path_d 1列のみ(per-row)        ← 本体は経路か
  upf_stats  420  UPF の残り9列(井ごとの定数)          ← confidence は動かすか
  upf10      421  nested UPF 10列                      ★本命
  path7      418  生 path 4 + 差分 3                   ← 対照
  full17     428  17列すべて                            加算性の検定

使用例:
  EXP/exp008/.venv/bin/python EXP/exp289/train_upf.py --variant none
  EXP/exp008/.venv/bin/python EXP/exp289/train_upf.py --variant upf10 --seed 42
  EXP/exp008/.venv/bin/python EXP/exp289/train_upf.py --variant upf10 --fixed-iter 1200
  EXP/exp008/.venv/bin/python EXP/exp289/train_upf.py --variant none --n-estimators 30  # 配線確認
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
import upf_columns as UC  # noqa: E402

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
    ap.add_argument("--variant", required=True, choices=list(UC.VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--paths-dir", type=Path, default=None,
                    help="Kaggle が出した upf_family_paths_outer{k}.npy の場所")
    ap.add_argument("--fixed-iter", type=int, default=0,
                    help="★README §6-2: early stopping を切って固定 iteration で学習する")
    a, rest = ap.parse_known_args(argv)

    tag = a.tag or f"{a.variant}_s{a.seed}" + (f"_fi{a.fixed_iter}" if a.fixed_iter else "")
    expect = UC.EXPECT_COLS[a.variant]

    tm = load_tm()
    orig_build = tm.build_matrix
    gate_info: dict = {"variant": a.variant, "seed": a.seed, "expect_cols": expect,
                       "upf_outer_mode": "own-fold-out (declared SOFT, README §4-1)"}

    def build_with_upf(args):
        work, feats, meta = orig_build(args)
        new, gates = UC.add_columns(work, a.variant, a.paths_dir)
        gate_info.update(gates)
        meta = dict(meta)
        meta["n_added"] = len(new)
        meta["exp289_variant"] = a.variant
        return work, list(dict.fromkeys(list(feats) + new)), meta

    tm.build_matrix = build_with_upf

    argv2 = [
        "--features", "v5na",
        "--tag", tag,
        "--out-root", str(ART / "modelb"),
        "--expect-cols", str(expect),
        "--seed", str(a.seed),
        "--n-jobs", str(a.n_jobs),
        "--n-splits", "5",
        "--foldmap-geo", str(E276 / "foldmap_geo.json"),
    ]
    if a.fixed_iter:
        argv2 += ["--early-stopping", "0", "--n-estimators", str(a.fixed_iter)]
    argv2 += rest

    print(f"=== exp289 variant={a.variant} tag={tag} expect_cols={expect} "
          f"seed={a.seed}{' fixed_iter=' + str(a.fixed_iter) if a.fixed_iter else ''} ===", flush=True)
    rc = tm.main(argv2)

    # ---- ゲート1: variant=none は geo_v5na と bit 一致するはず
    out_dir = ART / "modelb" / tag
    oof = out_dir / "oof.npy"
    # ★geo_v5na は seed=42 で学習されているので、再現ゲートは seed 42 のときだけ意味を持つ
    if (a.variant == "none" and a.seed == 42 and oof.exists() and V5NA_OOF.exists()
            and not rest and not a.fixed_iter):
        import numpy as np
        d = float(np.max(np.abs(np.load(oof) - np.load(V5NA_OOF))))
        gate_info["repro_max_abs_delta_vs_geo_v5na"] = d
        print(f"[gate1] variant=none vs exp276 geo_v5na  max|Δ| = {d:.3e}", flush=True)
        if d > 0.0:
            raise SystemExit(f"再現ゲート失敗: wrapper が既存経路を変えている (max|Δ|={d:.3e})")
        print("[gate1] PASS — wrapper は既存経路を汚していない", flush=True)

    if out_dir.exists():
        (out_dir / "exp289_gates.json").write_text(
            json.dumps(gate_info, ensure_ascii=False, indent=2, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
