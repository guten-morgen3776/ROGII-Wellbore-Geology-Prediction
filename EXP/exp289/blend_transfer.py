#!/usr/bin/env python3
"""exp289 P7 — 各 variant を exp287 の4アームブレンドに差し替えて転移率を測る.

[exp287/blend.py](../exp287/blend.py) の `run_blend` をそのまま import する
(重み解法・winsor・奇3次・held-fold crossfit を1行も変えない)。

  アーム = [ModelB(= 本 exp の variant), WARP, HMM, CNN-SDF(e284_argmin_sg)]
  後処理 = P3(winsor + 奇3次。exp287 の本命構成)

転移率 = ΔBlend / ΔStandalone。
[[exp285-arm-gain-transfer-decays-by-exposure-layer]] のとおり露出の階層ごとに落ちるので、
「単体で効いた」ことと「ブレンドで効く」ことは別に測る。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
MODELB = ART / "modelb"
E287 = REPO / "EXP" / "exp287"
BASE_TAG = "none_s42"
EXP287_P3_REF = 6.4932          # exp287 の e284_argmin_sg / P3(public LB 5.822)


def load_blend():
    spec = importlib.util.spec_from_file_location("exp287_blend", E287 / "blend.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp287_blend"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", default="P3", choices=["P0", "P1", "P2", "P3"])
    a = ap.parse_args(argv)

    B = load_blend()
    can = np.load(B.CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)

    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)

    winsor, cubic = {"P0": (False, False), "P1": (True, False),
                     "P2": (False, True), "P3": (True, True)}[a.post]
    rmse = lambda v: float(np.sqrt(np.mean((v - t) ** 2)))  # noqa: E731

    tags = sorted(p.name for p in MODELB.iterdir() if (p / "oof.npy").exists())
    if BASE_TAG not in tags:
        raise SystemExit(f"基準 {BASE_TAG} が無い。現在: {tags}")

    res: dict = {"post": a.post, "exp287_reference": EXP287_P3_REF, "arms": ["modelb", "warp", "hmm", "sdf"]}
    base_oof = np.load(MODELB / BASE_TAG / "oof.npy").astype(np.float64)
    base_blend, _ = B.run_blend([base_oof, warp, hmm, sdf], t, fold, winsor, cubic)
    base_solo, base_bl = rmse(base_oof), base_blend["cv"]
    print(f"[gate] 基準 {BASE_TAG}: 単体 {base_solo:.4f} / {a.post} ブレンド {base_bl:.4f}"
          f"  (exp287 参照 {EXP287_P3_REF})")

    print(f"\n{'tag':14s} {'単体':>8s} {'Δ単体':>8s} {'blend':>8s} {'Δblend':>8s} {'転移率':>7s}  重み(ModelB/W/H/SDF)")
    print("-" * 100)
    for tag in tags:
        oof = np.load(MODELB / tag / "oof.npy").astype(np.float64)
        bl, pred = B.run_blend([oof, warp, hmm, sdf], t, fold, winsor, cubic)
        d_solo = rmse(oof) - base_solo
        d_bl = bl["cv"] - base_bl
        tr = (d_bl / d_solo) if abs(d_solo) > 1e-9 else float("nan")
        w = np.mean(np.asarray(bl["held_weights"]), axis=0)
        res.setdefault("variants", {})[tag] = {
            "solo": rmse(oof), "delta_solo": d_solo,
            "blend": bl["cv"], "delta_blend": d_bl, "transfer": tr,
            "mean_held_weights": w.tolist(), "fold_rmse": bl["fold_rmse"],
            "fullfit_weights": bl["fullfit_weights"], "fullfit_cubic": bl["fullfit_cubic"],
        }
        print(f"{tag:14s} {rmse(oof):8.4f} {d_solo:+8.4f} {bl['cv']:8.4f} {d_bl:+8.4f} "
              f"{tr:7.2f}  {np.round(w, 3)}")

    (ART / "blend_transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/'blend_transfer.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
