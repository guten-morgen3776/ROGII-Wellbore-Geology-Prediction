#!/usr/bin/env python3
"""exp291 STEP2b — 各 variant を exp289 のブレンドに差し替え、ΔCV・露出・LB 予測を出す.

[exp287/blend.py](../exp287/blend.py) の `run_blend` をそのまま import する
(重み解法・winsor・奇3次・held-fold crossfit を1行も変えない)。

  4アーム = [ModelB(variant), WARP, HMM, CNN-SDF]           ← exp289 提出構成(LB 5.814)
  5アーム = 上 + UPF                                          ← exp290
  後処理  = P3(winsor + 奇3次)

★判定は README §5 の式:  ΔLB = ΔCV_blend + 1.736 × w_eff
  → 「利得/露出 ≥ 1.736」でなければ public は悪化する。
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
E289 = REPO / "EXP" / "exp289"
E289MB = E289 / "artifacts" / "modelb"

sys.path.insert(0, str(E))
import exposure as EXPO  # noqa: E402

BASE_TAG = "none_s42"
REF_4ARM_P3 = 6.443168           # exp289 upf10 × 4アーム × P3 = 提出構成(public LB 5.814)
LB_ANCHOR = {"cv": 6.443168, "lb": 5.814}
BREAKEVEN = EXPO.GAP_M2 - (LB_ANCHOR["lb"] - LB_ANCHOR["cv"])     # 1.736


def load_blend():
    spec = importlib.util.spec_from_file_location("exp287_blend", E287 / "blend.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp287_blend"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", default="P3", choices=["P0", "P1", "P2", "P3"])
    ap.add_argument("--n-arms", type=int, nargs="+", default=[4, 5])
    a = ap.parse_args(argv)

    B = load_blend()
    can = np.load(B.CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)
    rmse = lambda v: float(np.sqrt(np.mean((v - t) ** 2)))  # noqa: E731

    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)
    upf = np.load(E289 / "artifacts" / "upf_path_honest.npy").astype(np.float64)
    m2 = np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64)

    winsor, cubic = {"P0": (False, False), "P1": (True, False),
                     "P2": (False, True), "P3": (True, True)}[a.post]

    tags = sorted(p.name for p in MODELB.iterdir() if (p / "oof.npy").exists())
    if BASE_TAG not in tags:
        raise SystemExit(f"基準 {BASE_TAG} が無い。現在: {tags}")

    # ---- 基準(seed 別)。42 は exp291 の none、43/44 は exp289 upf10 を流用
    base_oof = {42: np.load(MODELB / BASE_TAG / "oof.npy").astype(np.float64)}
    for s in (43, 44):
        p = E289MB / f"upf10_s{s}" / "oof.npy"
        if p.exists():
            base_oof[s] = np.load(p).astype(np.float64)

    res: dict = {"post": a.post, "breakeven_ratio": BREAKEVEN, "lb_anchor": LB_ANCHOR,
                 "reference_4arm_p3": REF_4ARM_P3, "cells": {}}

    noise_mb = float(np.mean([EXPO.rms(base_oof[x] - base_oof[y2])
                              for x in base_oof for y2 in base_oof if x < y2])) \
        if len(base_oof) > 1 else 0.0
    print(f"[noise] ModelB 層のゆらぎ床 = {noise_mb:.4f} ft")

    for n_arm in a.n_arms:
        extra = [upf] if n_arm == 5 else []
        armnames = ["modelb", "warp", "hmm", "sdf"] + (["upf"] if n_arm == 5 else [])

        # 基準ブレンド(seed 別)と、そのブレンド予測のノイズ床
        base_blend, base_pred = {}, {}
        for s, o in base_oof.items():
            out, pred = B.run_blend([o, warp, hmm, sdf] + extra, t, fold, winsor, cubic)
            base_blend[s], base_pred[s] = out, pred
        noise = float(np.mean([EXPO.rms(base_pred[x] - base_pred[y2])
                               for x in base_pred for y2 in base_pred if x < y2])) \
            if len(base_pred) > 1 else 0.0

        if n_arm == 4 and a.post == "P3":
            got = base_blend[42]["cv"]
            print(f"[gate7] 基準 4アーム P3 = {got:.6f} (exp289 {REF_4ARM_P3}) Δ={got-REF_4ARM_P3:+.2e}")
            if abs(got - REF_4ARM_P3) > 2e-3:
                raise SystemExit("ブレンド再現ゲート失敗")
        print(f"\n=== {n_arm}アーム × {a.post}  (ブレンド予測のノイズ床 {noise:.4f} ft) ===")
        print(f"{'tag':12s} {'単体':>8s} {'Δ単体':>8s} {'blend':>8s} {'Δblend':>8s} {'転移率':>6s} "
              f"{'w_eff帯':>16s} {'利得/露出':>9s} {'LB予測':>8s} {'ΔLB':>7s}")
        print("-" * 118)

        for tag in tags:
            seed = int(tag.rsplit("_s", 1)[1][:2])
            if seed not in base_oof:
                continue
            oof = np.load(MODELB / tag / "oof.npy").astype(np.float64)
            out, pred = B.run_blend([oof, warp, hmm, sdf] + extra, t, fold, winsor, cubic)
            d_solo = rmse(oof) - rmse(base_oof[seed])
            d_bl = out["cv"] - base_blend[seed]["cv"]
            tr = (d_bl / d_solo) if abs(d_solo) > 1e-9 else float("nan")
            # ★露出は2経路で出す(README §4-2)
            #   (a) 直接: ブレンド予測の層で測って blend 較正を当てる
            #   (b) 伝播: ModelB 層の露出 × ブレンドでの ModelB 重み
            est = EXPO.estimate_blend(base_pred[seed], pred, m2, noise)
            w_mb = float(np.mean(np.asarray(out["held_weights"]), axis=0)[0])
            est_mb = EXPO.estimate(base_oof[seed], oof, m2, noise_mb)
            est["w_propagated"] = w_mb * est_mb["w_mag_net"]
            est["w_propagated_row"] = w_mb * est_mb["w_row_calib"]
            est["modelb_layer"] = est_mb
            cand = [est["w_row_blend"], est["w_mag_blend"],
                    est["w_propagated"], est["w_propagated_row"]]
            w_lo, w_hi = float(min(cand)), float(max(cand))
            # LB 予測は保守側(露出の上限)と楽観側(下限)の両方
            lb_hi = EXPO.predict_lb(out["cv"], LB_ANCHOR["cv"], LB_ANCHOR["lb"], w_hi)
            lb_lo = EXPO.predict_lb(out["cv"], LB_ANCHOR["cv"], LB_ANCHOR["lb"], w_lo)
            ratio = abs(d_bl) / max(w_hi, 1e-9) if d_bl < 0 else 0.0
            w = np.mean(np.asarray(out["held_weights"]), axis=0)

            res["cells"][f"{tag}_n{n_arm}"] = {
                "tag": tag, "variant": tag.rsplit("_s", 1)[0], "seed": seed, "n_arms": n_arm,
                "solo": rmse(oof), "delta_solo": d_solo, "blend": out["cv"], "delta_blend": d_bl,
                "transfer": tr, "exposure": est, "gain_per_exposure": ratio,
                "lb_pred_hi_exposure": lb_hi, "lb_pred_lo_exposure": lb_lo,
                "mean_held_weights": w.tolist(), "arms": armnames,
                "fold_rmse": out["fold_rmse"], "fullfit_weights": out["fullfit_weights"],
            }
            band = f"[{w_lo:.3f},{w_hi:.3f}]"
            print(f"{tag:12s} {rmse(oof):8.4f} {d_solo:+8.4f} {out['cv']:8.4f} {d_bl:+8.4f} "
                  f"{tr:6.2f} {band:>16s} {ratio:9.2f} {lb_hi['lb_pred']:8.3f} "
                  f"{lb_hi['delta_lb']:+7.3f}")

        print(f"★判定基準: 利得/露出 ≥ {BREAKEVEN:.3f} でなければ public LB は悪化する")

    (ART / f"blend_transfer_{a.post}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/f'blend_transfer_{a.post}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
