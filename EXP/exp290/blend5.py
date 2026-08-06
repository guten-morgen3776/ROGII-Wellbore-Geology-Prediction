#!/usr/bin/env python3
"""exp290 — UPF を第5アームとして線形ブレンドに置く(2x2 要因計画 x 後処理ラダー).

[exp287/blend.py](../exp287/blend.py) の `run_blend` / `solve_weights` / `grid_check` を
**そのまま import** する(重み解法・winsor・奇3次・held-fold crossfit を1行も変えない)。

セル:
  ModelB = none(411列, UPF 無し) / upf10(421列, UPF 有り)
  アーム = 4本 [ModelB, WARP, HMM, SDF] / 5本 [+ UPF]
  後処理 = P0(凸のみ) / P3(Winsor + 奇3次)
  seed   = 42 / 43 / 44
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
E287 = REPO / "EXP" / "exp287"
E289 = REPO / "EXP" / "exp289"
MODELB = E289 / "artifacts" / "modelb"

REF = {("none", 4, "P3"): 6.493221, ("upf10", 4, "P3"): 6.443168}   # ゲート1
LADDER = {"P0": (False, False), "P3": (True, True)}


def load_blend():
    spec = importlib.util.spec_from_file_location("exp287_blend", E287 / "blend.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp287_blend"] = mod
    spec.loader.exec_module(mod)
    return mod


def grid_check_n(arms, t, solve_convex, step=0.02):
    """任意アーム数の単純凸重みを グリッド全列挙 と SLSQP で突合する.

    [[simplex-grid-must-be-cross-checked-with-slsqp]] の「重み和 0.99 バグ」再発防止。
    exp287 の grid_check は 4アーム固定なので、n アームへ一般化したもの(解法は同一)。
    """
    A = np.vstack(arms).astype(np.float64)
    res = A - t[None, :]
    C = (res @ res.T) / A.shape[1]
    slsqp = np.asarray(solve_convex(C), dtype=np.float64)

    n_arm = A.shape[0]
    n = int(round(1.0 / step))
    # n を n_arm 個に分ける組成をすべて列挙(和は必ず n = 重み和 1.0)
    grid = np.array(list(_compositions(n, n_arm)), dtype=np.float64) * step
    q = np.einsum("ij,jk,ik->i", grid, C, grid)     # w C w を一括評価
    bw = grid[int(np.argmin(q))]
    return {"n_arms": n_arm, "slsqp": slsqp.tolist(), "grid": bw.tolist(), "step": step,
            "n_grid_points": int(len(grid)),
            "absdiff": float(np.max(np.abs(slsqp - bw))), "tol": step / 2 + 1e-9,
            "mse_slsqp": float(slsqp @ C @ slsqp), "mse_grid": float(q.min()),
            "flat_pct": float(abs(q.min() - slsqp @ C @ slsqp) / (slsqp @ C @ slsqp) * 100)}


def _compositions(n: int, k: int):
    """n を k 個の非負整数に分ける組成をすべて生成する."""
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args(argv)

    B = load_blend()
    can = np.load(B.CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)
    rmse = lambda v: float(np.sqrt(np.mean((np.asarray(v, np.float64) - t) ** 2)))  # noqa: E731

    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)
    upf = np.load(E289 / "artifacts" / "upf_path_honest.npy").astype(np.float64)

    # ---- ゲート4: 行順(単体 RMSE が記録と一致するか)
    gate_solo = {"warp": rmse(warp), "hmm": rmse(hmm), "sdf": rmse(sdf), "upf": rmse(upf)}
    want = {"warp": 11.0542, "hmm": 11.0444, "sdf": 7.4904, "upf": 9.0544}
    print("[gate4] アーム単体 RMSE")
    for k, v in gate_solo.items():
        ok = abs(v - want[k]) < 5e-4
        print(f"  {k:6s} {v:8.4f} (期待 {want[k]}) {'OK' if ok else '✗ NG'}")
        if not ok:
            raise SystemExit(f"行順ゲート失敗: {k}")

    res: dict = {"solo": gate_solo, "cells": {}, "gates": {}}

    for mb_tag, n_arms, post, seed in itertools.product(
            ("none", "upf10"), (4, 5), ("P0", "P3"), a.seeds):
        oof = MODELB / f"{mb_tag}_s{seed}" / "oof.npy"
        if not oof.exists():
            continue
        mb = np.load(oof).astype(np.float64)
        arms = [mb, warp, hmm, sdf] + ([upf] if n_arms == 5 else [])
        names = ["modelb", "warp", "hmm", "sdf"] + (["upf"] if n_arms == 5 else [])
        winsor, cubic = LADDER[post]
        out, _ = B.run_blend(arms, t, fold, winsor, cubic)

        w = np.asarray(out["fullfit_weights"])
        if abs(w.sum() - 1.0) > 1e-9:                                   # ゲート2
            raise SystemExit(f"重み和が 1 でない: {w.sum()!r}")
        key = f"{mb_tag}|{n_arms}arm|{post}|s{seed}"
        res["cells"][key] = {
            "modelb": mb_tag, "n_arms": n_arms, "post": post, "seed": seed,
            "modelb_solo": rmse(mb), "cv": out["cv"], "fold_rmse": out["fold_rmse"],
            "mean_held_weights": np.mean(np.asarray(out["held_weights"]), 0).tolist(),
            "fullfit_weights": out["fullfit_weights"], "fullfit_cubic": out["fullfit_cubic"],
            "arm_names": names,
        }
        # ゲート1: 既知セルの再現
        ref = REF.get((mb_tag, n_arms, post))
        if ref is not None and seed == 42:
            d = abs(out["cv"] - ref)
            res["gates"][key] = {"ref": ref, "abs_diff": d}
            print(f"[gate1] {key:26s} cv={out['cv']:.6f} 期待 {ref:.6f} Δ={d:.2e} "
                  f"{'OK' if d < 1e-6 else '✗ NG'}")
            if d >= 1e-6:
                raise SystemExit(f"再現ゲート失敗: {key}")

    # ---- ゲート3: グリッド x SLSQP 突合(5アーム P0 の代表セル)
    #   ★exp287 の grid_check は 4アーム固定(a,b,c,d の4重ループ)なので、
    #     ここに任意アーム数対応版を書く。重み解法(solve_convex)は exp287 のものを使う。
    mb42 = np.load(MODELB / "upf10_s42" / "oof.npy").astype(np.float64)
    gc = grid_check_n([mb42, warp, hmm, sdf, upf], t, B.solve_convex, step=0.01)
    res["gates"]["grid_vs_slsqp"] = gc
    print(f"[gate3] grid({gc['n_grid_points']}点, step={gc['step']}) vs SLSQP: "
          f"|Δw|={gc['absdiff']:.6f} (tol {gc['tol']:.4f})")
    print(f"        MSE slsqp={gc['mse_slsqp']:.6f} / grid={gc['mse_grid']:.6f} "
          f"→ SLSQP は全列挙より{'良い' if gc['mse_slsqp'] <= gc['mse_grid'] else '★悪い'}")
    print(f"        slsqp={np.round(gc['slsqp'], 3)}  grid={np.round(gc['grid'], 3)}")
    # ★判定は「SLSQP が全列挙より悪くないか」。重みの位置一致は 5アームだと
    #   最適点が平坦(下の flat_pct 参照)で step/2 を超えてズレうるので診断扱いにする。
    if gc["mse_slsqp"] > gc["mse_grid"] + 1e-9:
        raise SystemExit(f"SLSQP が全列挙より悪い = 重み解法のバグ: {gc}")
    if gc["absdiff"] > gc["tol"]:
        print(f"        ⚠ 重み位置は tol 超え。最適点が平坦なため"
              f"(MSE 差は {gc['flat_pct']:.4f}% のみ)。解法バグではない")

    # ---- 表
    print(f"\n{'cell':30s} {'CV':>9s} {'Δ vs 4arm':>10s}  重み(ModelB/W/H/SDF/UPF)")
    print("-" * 96)
    for post in ("P0", "P3"):
        for mb_tag in ("none", "upf10"):
            base = res["cells"].get(f"{mb_tag}|4arm|{post}|s42", {}).get("cv")
            for n_arms in (4, 5):
                k = f"{mb_tag}|{n_arms}arm|{post}|s42"
                if k not in res["cells"]:
                    continue
                c = res["cells"][k]
                d = c["cv"] - base if base else 0.0
                w = np.round(c["fullfit_weights"], 3)
                print(f"{k:30s} {c['cv']:9.4f} {d:+10.4f}  {w}")
        print()

    # ---- seed 平均と sd
    print(f"{'cell(seed平均)':30s} {'CV mean':>9s} {'sd':>8s}  n")
    for post in ("P0", "P3"):
        for mb_tag, n_arms in itertools.product(("none", "upf10"), (4, 5)):
            vals = [c["cv"] for c in res["cells"].values()
                    if c["modelb"] == mb_tag and c["n_arms"] == n_arms and c["post"] == post]
            if len(vals) < 2:
                continue
            k = f"{mb_tag}|{n_arms}arm|{post}"
            res.setdefault("seed_mean", {})[k] = {"mean": float(np.mean(vals)),
                                                  "sd": float(np.std(vals, ddof=1)), "n": len(vals)}
            print(f"{k:30s} {np.mean(vals):9.4f} {np.std(vals, ddof=1):8.4f}  {len(vals)}")

    ART.mkdir(parents=True, exist_ok=True)
    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
