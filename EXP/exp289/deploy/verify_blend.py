#!/usr/bin/env python3
"""exp289 deploy — NB に埋め込んだブレンド定数を OOF に当てて検算する(torch 不要).

生成した NB のエンジンから `BLEND_W` / `BLEND_CUBIC` / `BLEND_KAPPA` を **正規表現で抜き出し**、
773 OOF の4アームに適用して:
  1. full-fit 値が blend_transfer.json の記録と一致するか
  2. held-fold crossfit CV(= 公式に報告する 6.4432)を再現できるか
  3. ★基準(exp287 = ModelB 411列)より良いか
を確かめる。
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
NB = HERE / "submission_exp289_upf10_p3.ipynb"
E287 = REPO / "EXP" / "exp287"
ART = HERE.parent / "artifacts"


def engine_source() -> str:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return "".join(nb["cells"][2]["source"])


def const(src: str, name: str):
    m = re.search(rf"^{name} = (\([^)]*\))", src, re.M)
    if not m:
        raise SystemExit(f"{name} が NB から抜き出せない")
    return ast.literal_eval(m.group(1))


def load_blend():
    spec = importlib.util.spec_from_file_location("exp287_blend", E287 / "deploy" / ".." / "blend.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp287_blend"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    src = engine_source()
    W = np.asarray(const(src, "BLEND_W"), dtype=np.float64)
    C = np.asarray(const(src, "BLEND_CUBIC"), dtype=np.float64)
    K = float(re.search(r"^BLEND_KAPPA = ([\d.]+)", src, re.M).group(1))
    print(f"[nb] W={np.round(W, 6)} (sum={W.sum():.12f})")
    print(f"[nb] cubic={C}  kappa={K}")
    assert abs(W.sum() - 1.0) < 1e-9, "重みの和が 1 でない"

    B = load_blend()
    can = np.load(B.CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)

    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)
    mb = np.load(ART / "modelb" / "upf10_s42" / "oof.npy").astype(np.float64)
    base_mb = np.load(ART / "modelb" / "none_s42" / "oof.npy").astype(np.float64)

    rmse = lambda v: float(np.sqrt(np.mean((v - t) ** 2)))  # noqa: E731
    print(f"\n[arm] ModelB(upf10) {rmse(mb):.4f} / 基準(none) {rmse(base_mb):.4f} "
          f"/ WARP {rmse(warp):.4f} / HMM {rmse(hmm):.4f} / SDF {rmse(sdf):.4f}")

    # ---- NB の定数をそのまま適用(= full-fit。CV ではない)
    A = np.vstack([mb, warp, hmm, sdf])
    med, sd = np.median(A, axis=0), np.std(A, axis=0)
    Ac = np.clip(A, med - K * sd, med + K * sd)
    v = W @ Ac
    pred = C[0] * v + C[1] * v * np.abs(v) + C[2] * v ** 3
    fullfit = rmse(pred)

    # ---- held-fold crossfit(= 公式に報告する CV)
    cv, _ = B.run_blend([mb, warp, hmm, sdf], t, fold, True, True)
    base_cv, _ = B.run_blend([base_mb, warp, hmm, sdf], t, fold, True, True)

    rec = json.loads((ART / "blend_transfer.json").read_text())["variants"]
    print(f"\n[full-fit] NB 定数を OOF に適用     = {fullfit:.6f}   (提出パラメータ。CV ではない)")
    print(f"[CV]       held-fold crossfit      = {cv['cv']:.6f}   記録 {rec['upf10_s42']['blend']:.6f}")
    print(f"[CV]       基準(exp287 = 411列)    = {base_cv['cv']:.6f}   記録 {rec['none_s42']['blend']:.6f}")
    print(f"[CV]       Δ = {cv['cv'] - base_cv['cv']:+.6f}")

    checks = [
        ("full-fit ≤ held-fold CV(full-fit は楽観側)", fullfit <= cv["cv"] + 1e-9),
        ("held-fold CV が記録と一致", abs(cv["cv"] - rec["upf10_s42"]["blend"]) < 1e-9),
        ("基準が exp287 の 6.4932 と一致", abs(base_cv["cv"] - 6.493221) < 1e-5),
        ("★基準より良い", cv["cv"] < base_cv["cv"]),
        ("NB の W が記録の full-fit と一致",
         np.allclose(W, rec["upf10_s42"]["fullfit_weights"], atol=1e-9)),
        ("NB の cubic が記録と一致",
         np.allclose(C, rec["upf10_s42"]["fullfit_cubic"], atol=1e-9)),
    ]
    ok = True
    print()
    for name, cond in checks:
        print(f"[check] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)
    if not ok:
        raise SystemExit("検算に失敗した")
    print("\n★ 提出可能: ModelB 単体 6.6913 / 4アーム P3 ブレンド CV 6.4432(exp287 6.4932 から −0.050)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
