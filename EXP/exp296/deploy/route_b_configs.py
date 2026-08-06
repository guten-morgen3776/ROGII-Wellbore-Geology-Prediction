"""ルートB 設計 — **yiyu の kernel に我々のアームを足す**構成を、統合コスト順に実測する。

背景: [README.md](README.md) のとおり C354 の推論資産は手元に無く、逆に yiyu 側には
**全資産が揃った動く kernel**(CV6.10 = 5アーム)がある。よって「彼らの kernel に我々のアームを足す」。

★重要な落とし穴: exp296/exp297 で測った 6.0731 / 5.9947 は **我々の WARP / HMM / CNN-SDF** を使った値。
   yiyu の kernel が持っているのは **彼らの WARP(strict replay, 10.8241)/ HMM / GSN(dual 復号, 7.4474)** で、
   我々の CNN-SDF(avg_argmin, 7.5081, ρ 0.994)とは**別物**。
   → そのまま「重みだけ差し替え」はできない。**どのアームを彼ら版のまま使い、どれを我々版に替えるか**で
     統合コストと CV が変わるので、それを実測して選ぶのが本スクリプト。

統合コスト(yiyu kernel への追加作業)の段階:
  L0 追加ゼロ            … 彼らの5アームのみ
  L1 TabM を足す         … 我々が `rogii-exp292-tabm`(101MB)を渡す。421特徴の生成が要る
  L2 + M2(exp233)        … 我々が `rogii-exp283-m2lib` を渡す。その場フィット(重み不要)
  L3 + CNN-SDF 復号変更  … 彼らの GSN 場から **argmin 復号**を追加(資産は彼らが既に持つ v3.1/v3.51)
  L4 + ModelB441         … 我々が `rogii-exp293-modelb-m2`(29MB)を渡す。421/441特徴の生成が要る

出力: route_b_configs.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
E292 = REPO / "EXP" / "exp292"
E293 = REPO / "EXP" / "exp293"
YIYU = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, well_bootstrap  # noqa: E402

L = lambda p: np.load(p).astype(np.float64).ravel()  # noqa: E731


def load():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    A = {
        # ---- yiyu kernel が既に持っているアーム ----
        "y_c354": L(YIYU / "d_strict_oof.npy"),
        "y_gsn": L(YIYU / "gsn_ensemble_oof.npy"),
        "y_warp": L(YIYU / "warp_final_geo5_oof.npy"),
        "y_hmm": L(YIYU / "hmm_oof.npy"),
        "y_m2n": L(YIYU / "m2_foldout_oof.npy"),
        # ---- 我々が渡すアーム ----
        "o_tabm": 0.5 * (L(E292 / "artifacts" / "oof_tabm421_s42.npy")
                         + L(E292 / "artifacts" / "oof_tabm421_s43.npy")),
        "o_m2": L(REPO / "EXP/exp283/artifacts/m2_oof.npy"),
        "o_sdf": base["sdf"].astype(np.float64),
        "o_modelb441": L(E293 / "artifacts/modelb/arm_upf_s42/oof.npy"),
        "o_warp": base["warp"].astype(np.float64),
        "o_hmm": base["hmm"].astype(np.float64),
        "o_modelb": L(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy"),
    }
    return A, t, base["folds"].astype(np.int8), base["wells"].astype(str)


Y5 = ["y_c354", "y_gsn", "y_warp", "y_hmm", "y_m2n"]
CONFIGS = [
    ("L0  彼らの5アームのみ(=CV6.10)",              Y5),
    ("L1  +TabM",                                   Y5 + ["o_tabm"]),
    ("L2  +TabM +M2(e233)",                         Y5 + ["o_tabm", "o_m2"]),
    ("L2s +TabM +M2、m2_nested を落とす",           ["y_c354", "y_gsn", "y_warp", "y_hmm", "o_tabm", "o_m2"]),
    ("L3  +TabM +M2 +我々SDF(GSN と併存)",          Y5 + ["o_tabm", "o_m2", "o_sdf"]),
    ("L3s +TabM +M2、GSN→我々SDF に差替",           ["y_c354", "o_sdf", "y_warp", "y_hmm", "y_m2n", "o_tabm", "o_m2"]),
    ("L4  L2 +ModelB441",                           Y5 + ["o_tabm", "o_m2", "o_modelb441"]),
    ("L4s L3s +ModelB441",                          ["y_c354", "o_sdf", "y_warp", "y_hmm", "y_m2n",
                                                     "o_tabm", "o_m2", "o_modelb441"]),
    ("参考 exp296 A1(我々のエンジン)",              ["o_modelb", "o_warp", "o_hmm", "o_sdf", "o_tabm", "y_c354"]),
    ("参考 exp297 B1(我々のエンジン)",              ["o_modelb441", "o_warp", "o_hmm", "o_sdf",
                                                     "o_tabm", "o_m2", "y_c354"]),
]


def main() -> int:
    A, t, fold, wells = load()
    rmse = lambda a: float(np.sqrt(np.mean((a - t) ** 2)))  # noqa: E731
    assert abs(rmse(np.zeros_like(t)) - 15.9099) < 5e-3, "flat ゲート失敗"
    out: dict = {"standalone": {k: rmse(v) for k, v in A.items()}, "configs": {}}
    print("=== standalone ===")
    for k, v in out["standalone"].items():
        print(f"  {k:14s} {v:8.4f}")

    preds = {}
    print("\n=== ルートB 構成ラダー(winsor κ=1.25 → 凸重み → 奇3次, held-fold crossfit) ===")
    print(f"{'構成':44s} {'CV':>8s} {'Δ vs L0':>9s}  重み")
    base_cv = None
    for tag, keys in CONFIGS:
        r, p = run_blend([A[k] for k in keys], t, fold, winsor=True, cubic=True)
        preds[tag] = p
        w = np.mean(np.array(r["held_weights"]), axis=0)
        base_cv = r["cv"] if base_cv is None else base_cv
        out["configs"][tag] = {
            "arms": keys, "cv": r["cv"], "delta_vs_L0": r["cv"] - base_cv,
            "held_weights_mean": {k: round(float(x), 4) for k, x in zip(keys, w)},
            "fullfit_weights": {k: round(float(x), 6) for k, x in zip(keys, r["fullfit_weights"])},
            "fullfit_cubic": r["fullfit_cubic"],
        }
        print(f"{tag:44s} {r['cv']:8.4f} {r['cv']-base_cv:+9.4f}  "
              + str({k: round(float(x), 3) for k, x in zip(keys, w)}))

    # 主要候補の有意性(vs L0)
    print("\n=== 井単位 paired bootstrap vs L0(2000回) ===")
    for tag in [c[0] for c in CONFIGS[1:8]]:
        b = well_bootstrap(preds[tag], preds[CONFIGS[0][0]], t, wells, n_boot=2000, seed=2961)
        out["configs"][tag]["bootstrap_vs_L0"] = b
        print(f"  {tag:44s} Δ={out['configs'][tag]['delta_vs_L0']:+.4f} "
              f"CI90[{b['delta_p05']:+.4f},{b['delta_p95']:+.4f}] P={b['p_improve']:.3f}")

    (HERE / "route_b_configs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
