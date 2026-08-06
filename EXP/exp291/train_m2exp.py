#!/usr/bin/env python3
"""exp291 — exp289 ModelB(upf10 = 421列)に M2 を露出量を変えて足して学習する.

[exp276/train_modelb.py](../exp276/train_modelb.py) を **1バイトも変えずに** import し、
`build_matrix` を wrap して
  (1) exp289 の UPF10 列(10列)   ← 常に足す。これが exp291 の土台
  (2) exp291 の M2 列(variant)   ← 露出ラダー
の順で列を追加する([exp289/train_upf.py](../exp289/train_upf.py) と同型)。

variant(README §3):
  none    421  再現ゲート(exp289 upf10_s42 と max|Δ|=0 になるはず)
  abs7    428  ★最小露出。|m2 − peer| 7列のみ = 方向を出さない
  sgn7    428  同じ列数で符号つき(abs7 の対照)
  diff14  435  abs7 + sgn7
  raw1    422  生 m2_base_d 1列のみ
  raw15   436  生 + 差分14(≈ exp283 v6arm − penta5)

使用例:
  EXP/exp008/.venv/bin/python EXP/exp291/train_m2exp.py --variant none
  EXP/exp008/.venv/bin/python EXP/exp291/train_m2exp.py --variant abs7 --seed 42
  EXP/exp008/.venv/bin/python EXP/exp291/train_m2exp.py --variant raw1 --n-estimators 30  # 配線確認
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
E289 = REPO / "EXP" / "exp289"

sys.path.insert(0, str(E))
sys.path.insert(0, str(E289))          # exp289 の upf_columns / build_upf_features を再利用
import m2_columns as MC  # noqa: E402
import upf_columns as UC  # noqa: E402

UPF10_REF_OOF = E289 / "artifacts" / "modelb" / "upf10_s42" / "oof.npy"


def load_tm():
    spec = importlib.util.spec_from_file_location("exp276_train_modelb", E276 / "train_modelb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp276_train_modelb"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(MC.VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--m2-mode", default="loo", choices=["loo", "foldout"])
    ap.add_argument("--paths-dir", type=Path, default=None, help="exp289 UPF の outer path 置き場")
    a, rest = ap.parse_known_args(argv)

    tag = a.tag or f"{a.variant}_s{a.seed}" + ("_fo" if a.m2_mode == "foldout" else "")
    expect = MC.EXPECT_COLS[a.variant]

    tm = load_tm()
    orig_build = tm.build_matrix
    gate_info: dict = {"variant": a.variant, "seed": a.seed, "expect_cols": expect,
                       "m2_mode": a.m2_mode, "base": "exp289 upf10 (421列)",
                       "upf_outer_mode": "own-fold-out (exp289 §4-1 と同一の SOFT 近似)"}

    def build_with_upf_and_m2(args):
        work, feats, meta = orig_build(args)
        # (1) exp289 UPF10 — 土台。ここは exp289 と完全に同じ経路を通す
        upf_new, upf_gates = UC.add_columns(work, "upf10", a.paths_dir)
        # (2) exp291 M2 — 露出ラダー
        m2_new, m2_gates = MC.add_columns(work, a.variant, a.m2_mode)
        gate_info["upf"] = upf_gates
        gate_info["m2"] = m2_gates
        meta = dict(meta)
        meta["n_added_upf"] = len(upf_new)
        meta["n_added_m2"] = len(m2_new)
        meta["exp291_variant"] = a.variant
        return work, list(dict.fromkeys(list(feats) + upf_new + m2_new)), meta

    tm.build_matrix = build_with_upf_and_m2

    argv2 = [
        "--features", "v5na",
        "--tag", tag,
        "--out-root", str(ART / "modelb"),
        "--expect-cols", str(expect),
        "--seed", str(a.seed),
        "--n-jobs", str(a.n_jobs),
        "--n-splits", "5",
        "--foldmap-geo", str(E276 / "foldmap_geo.json"),
    ] + rest

    print(f"=== exp291 variant={a.variant} tag={tag} expect_cols={expect} "
          f"seed={a.seed} m2={a.m2_mode} ===", flush=True)
    rc = tm.main(argv2)

    # ---- ゲート1: variant=none / seed42 / LOO は exp289 upf10_s42 と bit 一致するはず
    out_dir = ART / "modelb" / tag
    oof = out_dir / "oof.npy"
    if (a.variant == "none" and a.seed == 42 and a.m2_mode == "loo"
            and oof.exists() and UPF10_REF_OOF.exists() and not rest):
        import numpy as np
        d = float(np.max(np.abs(np.load(oof) - np.load(UPF10_REF_OOF))))
        gate_info["repro_max_abs_delta_vs_exp289_upf10"] = d
        print(f"[gate1] variant=none vs exp289 upf10_s42  max|Δ| = {d:.3e}", flush=True)
        if d > 0.0:
            raise SystemExit(f"再現ゲート失敗: wrapper が既存経路を変えている (max|Δ|={d:.3e})")
        print("[gate1] PASS — wrapper は exp289 の経路を汚していない", flush=True)

    if out_dir.exists():
        (out_dir / "exp291_gates.json").write_text(
            json.dumps(gate_info, ensure_ascii=False, indent=2, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
