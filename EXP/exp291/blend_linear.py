#!/usr/bin/env python3
"""exp291 STEP0b — ★GBDT を回す前に「M2 を線形アームで足す」を測る.

[[exp290-measure-new-material-as-linear-arm-before-gbdt-feature]] の教訓:
  **新しい材料は GBDT 特徴にする前に線形アームで測れ**(同じ終点に 5時間 → 数分で着く)。
本 exp では M2 は既に exp283 で GBDT 特徴として測ってあるが、
**土台が exp289(upf10 + UPF)に変わっている**ので線形側を測り直す。
これが GBDT ラダーが超えるべき壁であり、同時に
**「露出量あたりの CV 利得」フロンティアの参照点**になる(線形アームの露出 = 重みそのもの)。

セル: アーム構成 4本 / 5本(+UPF) / 5本(+M2) / 6本(+UPF+M2) × 後処理 P0/P3 × seed 42/43/44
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
E290 = REPO / "EXP" / "exp290"
MODELB289 = E289 / "artifacts" / "modelb"

sys.path.insert(0, str(E))
sys.path.insert(0, str(E290))
import exposure as EXPO  # noqa: E402

# ゲート1(既知値との一致)
REF = {("4", "P3"): 6.443168,          # exp289 upf10 × 4アーム × P3(public LB 5.814)
       ("5u", "P3"): 6.420100}         # exp290 5アーム(+UPF)× P3 s42
LADDER = {"P0": (False, False), "P3": (True, True)}
LB_ANCHOR = {"cv": 6.443168, "lb": 5.814}      # exp289 提出の実測(gap −0.629)


def _load(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--grid-step", type=float, default=0.02)
    a = ap.parse_args(argv)

    B = _load("exp287_blend", E287 / "blend.py")
    B5 = _load("exp290_blend5", E290 / "blend5.py")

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
    m2 = np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64)

    # ---- ゲート: 行順(単体 RMSE が記録と一致するか)
    want = {"warp": 11.0542, "hmm": 11.0444, "sdf": 7.4904, "upf": 9.0544, "m2": 9.3354}
    solo = {"warp": rmse(warp), "hmm": rmse(hmm), "sdf": rmse(sdf), "upf": rmse(upf), "m2": rmse(m2)}
    print("[gate:行順] アーム単体 RMSE")
    for k, v in solo.items():
        ok = abs(v - want[k]) < 5e-4
        print(f"  {k:5s} {v:8.4f} (期待 {want[k]}) {'OK' if ok else '✗ NG'}")
        if not ok:
            raise SystemExit(f"行順ゲート失敗: {k}")

    CFG = {"4": ([], []), "5u": (["upf"], [upf]), "5m": (["m2"], [m2]),
           "6": (["upf", "m2"], [upf, m2])}
    extra_arms = {"upf": upf, "m2": m2}

    res: dict = {"solo": solo, "lb_anchor": LB_ANCHOR, "cells": {}, "gates": {}}
    print(f"\n{'cfg':4s} {'post':4s} {'seed':>4s} {'CV':>8s} {'Δ vs 4arm':>10s} "
          f"{'w_m2':>6s} {'重み(modelb/warp/hmm/sdf/…)'}")
    print("-" * 96)
    for cfg, post, seed in itertools.product(("4", "5u", "5m", "6"), ("P0", "P3"), a.seeds):
        p = MODELB289 / f"upf10_s{seed}" / "oof.npy"
        if not p.exists():
            continue
        mb = np.load(p).astype(np.float64)
        names, ex = CFG[cfg]
        arms = [mb, warp, hmm, sdf] + ex
        armnames = ["modelb", "warp", "hmm", "sdf"] + names
        winsor, cubic = LADDER[post]
        out, pred = B.run_blend(arms, t, fold, winsor, cubic)

        w = np.asarray(out["fullfit_weights"])
        if abs(w.sum() - 1.0) > 1e-9:
            raise SystemExit(f"重み和が 1 でない: {w.sum()!r}")
        wh = np.mean(np.asarray(out["held_weights"]), axis=0)
        w_m2 = float(wh[armnames.index("m2")]) if "m2" in armnames else 0.0

        key = f"{cfg}_{post}_s{seed}"
        res["cells"][key] = {"cfg": cfg, "post": post, "seed": seed, "cv": out["cv"],
                             "arms": armnames, "held_weights_mean": wh.tolist(),
                             "fullfit_weights": out["fullfit_weights"],
                             "w_m2_held": w_m2, "fold_rmse": out["fold_rmse"]}
        res["cells"][key]["_pred_rms"] = float(np.sqrt(np.mean(pred ** 2)))
        np.save(ART / f"pred_lin_{key}.npy", pred.astype(np.float32))
        base_key = f"4_{post}_s{seed}"
        d = out["cv"] - res["cells"][base_key]["cv"] if base_key in res["cells"] else float("nan")
        print(f"{cfg:4s} {post:4s} {seed:>4d} {out['cv']:8.4f} {d:+10.4f} "
              f"{w_m2:6.3f}  {np.round(wh, 3)}")

    # ---- ゲート1: 既知値の再現
    for (cfg, post), ref in REF.items():
        k = f"{cfg}_{post}_s42"
        if k in res["cells"]:
            got = res["cells"][k]["cv"]
            res["gates"][f"repro_{k}"] = {"got": got, "ref": ref, "delta": got - ref}
            print(f"[gate1] {k}: {got:.6f} (参照 {ref}) Δ={got-ref:+.2e}")
            if abs(got - ref) > 2e-3:
                raise SystemExit(f"再現ゲート失敗: {k}")

    # ---- ゲート: グリッド×SLSQP(P0=単純凸のときのみ意味を持つ)
    mb42 = np.load(MODELB289 / "upf10_s42" / "oof.npy").astype(np.float64)
    g = B5.grid_check_n([mb42, warp, hmm, sdf, upf, m2], t, B.solve_convex, step=a.grid_step)
    res["gates"]["grid_vs_slsqp_6arm"] = g
    print(f"[gate:grid] 6アーム {g['n_grid_points']} 点全列挙 vs SLSQP: "
          f"max|Δw|={g['absdiff']:.4f} (tol {g['tol']:.4f}) / MSE 差 {g['flat_pct']:.4f}%")

    # ---- seed 平均と LB 予測
    print(f"\n{'cfg':4s} {'post':4s} {'CV(seed平均)':>12s} {'Δ vs 4arm':>10s} "
          f"{'w_m2':>6s} {'LB予測':>8s} {'ΔLB予測':>8s}")
    print("-" * 70)
    summary = {}
    for cfg, post in itertools.product(("4", "5u", "5m", "6"), ("P0", "P3")):
        ks = [k for k in res["cells"] if res["cells"][k]["cfg"] == cfg and res["cells"][k]["post"] == post]
        if not ks:
            continue
        cv = float(np.mean([res["cells"][k]["cv"] for k in ks]))
        wm = float(np.mean([res["cells"][k]["w_m2_held"] for k in ks]))
        base = float(np.mean([res["cells"][k2]["cv"] for k2 in res["cells"]
                              if res["cells"][k2]["cfg"] == "4" and res["cells"][k2]["post"] == post]))
        # LB 予測は P3(提出構成)の 4アームアンカーに対して行う
        pred = EXPO.predict_lb(cv, LB_ANCHOR["cv"], LB_ANCHOR["lb"], wm) if post == "P3" else None
        summary[f"{cfg}_{post}"] = {"cv_mean": cv, "delta_vs_4arm": cv - base,
                                    "w_m2_mean": wm, "n_seed": len(ks), "lb_pred": pred}
        s = f"{cfg:4s} {post:4s} {cv:12.4f} {cv-base:+10.4f} {wm:6.3f}"
        if pred:
            s += f" {pred['lb_pred']:8.4f} {pred['delta_lb']:+8.4f}"
        print(s)
    res["summary"] = summary

    ART.mkdir(exist_ok=True)
    (ART / "blend_linear.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/'blend_linear.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
