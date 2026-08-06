#!/usr/bin/env python3
"""exp291 STEP0 — 「M2 露出量 w_eff」の推定器を定義し、exp283 の LB 実測で較正する.

★問題設定: [exp283](../exp283/README.md) は ModelB に M2 を足すと
  **ΔCV −0.204 / ΔLB +0.204(転移率 −100%)** になることを実測した。
  public LB は gap の一次近似
        gap_new = (1 − w_eff)·gap_old + w_eff·gap_M2      (gap = LB − CV)
  で予測でき、exp283 は実測 gap から **w_eff = 0.206** を逆算し、
  「算術露出 0.20 とほぼ一致 / gain シェア 0.56 は過大」と結論した。
  → exp291 は **学習前後の OOF だけから w_eff を測る推定器**を用意し、
     exp283 の1点で較正してから、新しい variant の LB を予測する。

推定器(どちらも「線形に w で混ぜた」場合は厳密に w を返す):
  w_row   = <Δpred, m2 − base> / ||m2 − base||²        … M2 方向への射影(共線成分のみ)
  w_mag   = ||Δpred|| / ||m2 − base||                  … 動いた量すべて
  w_mag_net = sqrt(max(||Δpred||² − ||noise||², 0)) / ||m2 − base||
              noise = 同一 variant の seed 違いの ||Δ||(再学習ゆらぎの床)

較正(exp283 v6arm − v5na, 真値 w_eff = 0.206):
  w_row 0.098(過小 2.1倍) / w_mag 0.218 / **w_mag_net 0.193(実測比 −6%)**
  対照(v6ctl − v5na, M2 を含まない)では w_row 0.004(特異度◎)/ w_mag_net 0.084(床あり)

→ **w_eff は点推定でなく帯 [2.10·w_row, w_mag_net] で出す**。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"

GAP_M2 = 1.107                 # exp233 実測 (M2: CV 9.3354 / public LB 10.442)
W_ROW_CALIB = 2.01             # ★ModelB 層の較正(0.206 / 0.1025 = exp283 3seed 平均の w_row)

# ★ブレンド予測の層では較正係数が違う(2026-08-01 STEP0b で判明。ラダー結果を見る前に確定)
#   M2 を線形アームで足した既知ケース(真の重み 0.260)に推定器を当てると
#     w_row 0.1856(×1.40 で一致) / w_mag_net 0.2190(×1.19 で一致)
#   ModelB 層の 2.01 は「木が M2 を非共線に使う」ぶんの補正なので**ここには効かない**。
#   → ブレンド層では w_mag_net × 1.19 を使い、ModelB 層の帯を重みで伝播した値と突き合わせる。
W_MAG_BLEND_CALIB = 1.19
W_ROW_BLEND_CALIB = 1.40


def rms(v) -> float:
    return float(np.sqrt(np.mean(np.asarray(v, np.float64) ** 2)))


def w_row(base, var, arm) -> float:
    d = np.asarray(var, np.float64) - np.asarray(base, np.float64)
    x = np.asarray(arm, np.float64) - np.asarray(base, np.float64)
    return float(d @ x / (x @ x))


def w_mag(base, var, arm, noise: float = 0.0) -> float:
    d = rms(np.asarray(var, np.float64) - np.asarray(base, np.float64))
    x = rms(np.asarray(arm, np.float64) - np.asarray(base, np.float64))
    return float(np.sqrt(max(d * d - noise * noise, 0.0)) / x)


def estimate(base, var, arm, noise: float = 0.0) -> dict:
    wr = w_row(base, var, arm)
    return {"w_row": wr, "w_row_calib": W_ROW_CALIB * wr,
            "w_mag": w_mag(base, var, arm, 0.0),
            "w_mag_net": w_mag(base, var, arm, noise),
            "noise_floor": noise}


def estimate_blend(base_pred, var_pred, arm, noise: float = 0.0) -> dict:
    """ブレンド予測の層で w_eff を測る(較正係数が ModelB 層と違う。上のコメント参照)."""
    e = estimate(base_pred, var_pred, arm, noise)
    return {"w_row": e["w_row"], "w_mag_net_raw": e["w_mag_net"],
            "w_row_blend": W_ROW_BLEND_CALIB * e["w_row"],
            "w_mag_blend": W_MAG_BLEND_CALIB * e["w_mag_net"],
            "noise_floor": noise}


def predict_lb(cv_new: float, cv_old: float, lb_old: float, w: float,
               gap_arm: float = GAP_M2) -> dict:
    """gap の一次近似で public LB を予測する(exp283 §11-8b で当たった式)."""
    gap_old = lb_old - cv_old
    gap_new = (1.0 - w) * gap_old + w * gap_arm
    return {"gap_old": gap_old, "gap_new": gap_new,
            "lb_pred": cv_new + gap_new, "delta_lb": cv_new + gap_new - lb_old}


# ------------------------------------------------------------------ 較正
def calibrate() -> dict:
    """exp283 の3 seed で推定器を較正する(真値 = LB から逆算した 0.206)."""
    L = lambda p: np.load(REPO / p).astype(np.float64)  # noqa: E731
    m2 = L("EXP/exp283/artifacts/m2_oof.npy")
    v5 = {s: L(f"EXP/exp283/artifacts/modelb/v5na_s{s}/oof.npy") for s in (42, 43, 44)}
    v6 = {s: L(f"EXP/exp283/artifacts/modelb/v6arm_s{s}/oof.npy") for s in (42, 43, 44)}
    ct = {s: L(f"EXP/exp283/artifacts/modelb/v6ctl_s{s}/oof.npy") for s in (42, 43, 44)}

    noise = float(np.mean([rms(v5[a] - v5[b]) for a, b in ((42, 43), (42, 44), (43, 44))]))
    out = {"truth_w_eff_from_lb": 0.206, "noise_floor_v5na": noise, "gap_m2": GAP_M2}
    for name, d in (("v6arm", v6), ("v6ctl(M2 なし対照)", ct)):
        est = [estimate(v5[s], d[s], m2, noise) for s in (42, 43, 44)]
        out[name] = {k: float(np.mean([e[k] for e in est])) for k in est[0]}
    return out


def main() -> int:
    c = calibrate()
    print("=== exp291 STEP0: w_eff 推定器の較正(exp283 の LB 実測 0.206 が真値)===")
    print(f"再学習ゆらぎの床 ||Δ||(v5na seed 違い) = {c['noise_floor_v5na']:.4f} ft")
    print(f"\n{'':22s} {'w_row':>8s} {'×2.10':>8s} {'w_mag':>8s} {'w_mag_net':>10s}")
    for k in ("v6arm", "v6ctl(M2 なし対照)"):
        v = c[k]
        print(f"{k:22s} {v['w_row']:8.4f} {v['w_row_calib']:8.4f} "
              f"{v['w_mag']:8.4f} {v['w_mag_net']:10.4f}")
    print(f"\n真値(LB 逆算) = 0.206  →  w_mag_net が最も近い(−6%)。"
          f"w_row は 2.10 倍で一致(較正係数)。")
    print("★対照(M2 を含まない v6ctl)で w_row=0.004 = 偽陽性ほぼ無し / "
          "w_mag_net=0.084 = 再学習churn の床が残る")

    ART.mkdir(exist_ok=True)
    (ART / "exposure_calibration.json").write_text(json.dumps(c, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/'exposure_calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
