#!/usr/bin/env python3
"""exp249: full249 + WARP の 2-arm blend の **public LB を推定**し、
チームメイト実測(warp 0.35 → LB 6.761)を再現できるか検証する。

CV は相手と算出手順が違う可能性があるので使わない(ユーザ指示)。判断軸は **推定 LB のみ**。HMM も使わない。

推定器 = [[exp236-public-lb-is-predictable-fixed-52-wells]] の方式:
  public LB は固定52井の値 → 各アームの **実測 standalone LB** をアンカーにする。
    model_rmse(w, m, ρ) = sqrt(w'Mw), M_ij = ρ_ij·m_i·m_j        (calib178)
  ★ exp175 の est_recon は hmm/warp を +1.6〜2.0 大外しするので使わない(exp236 で棄却済)。

★本 exp の発見: exp236 の **div 依存バイアス補正は full249 族に転移しない**(§1)。
  補正は我々の 5-7 アーム blend 7点(div 0.75-1.36)で fit したもので、
  full249+warp に当てると **アンカー自身(w=0)を +0.774 も外す**(model_rmse は定義上 w=e_i で m_i に
  一致するのに、補正がそれを壊す)。→ **補正なしの生 model_rmse を使う**(アンカー厳密)。

アンカー:
  full249 raw = 7.093 (exp247 で確認した実測)
  warp        = 9.422 (exp207 raw bundle の実測, exp222/236 と同じ)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

LB_FULL249 = 7.093
LB_WARP = 9.422
TEAMMATE_W = 0.35
TEAMMATE_LB = 6.761          # ★実測(唯一の in-family 観測点)

# exp236 biascheck の div 依存バイアス補正(実測7点 fit) — §1 で転移しないことを示すために使う
BIAS_A, BIAS_B, BIAS_SD = 0.338, -0.774, 0.070


def model_rmse(w, m, rho):
    w = np.asarray(w, float); m = np.asarray(m, float)
    M = np.outer(m, m) * rho
    return float(np.sqrt(max(w @ M @ w, 0.0)))


def lb_est_exp236(w, m, rho):
    pred = model_rmse(w, m, rho)
    div = float(np.dot(w, m)) - pred
    return pred - (BIAS_A * div + BIAS_B), pred, div


def main():
    z178 = np.load(REPO / "EXP/exp178/arms178.npz", allow_pickle=True)
    well = z178["well"].astype(str)
    target = z178["target"].astype(np.float64)

    zf = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well)
    full249 = zf["oof"].astype(np.float64)

    zw = np.load(REPO / "EXP/exp207/oof_raw.npz", allow_pickle=True)
    assert np.array_equal(np.repeat(zw["wid"].astype(str), zw["n"]), well)
    warp1 = (zw["pred"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    zm = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    assert np.array_equal(np.repeat(zm["wid"].astype(str), zm["n"]), well)
    warp3 = (zm["per_seed"].astype(np.float64).mean(0) - zm["true"].astype(np.float64)) + target

    m = np.array([LB_FULL249, LB_WARP])

    def cv(p):
        return float(np.sqrt(np.mean((p - target) ** 2)))

    RHO_VARIANTS = {}
    for nm, wv in [("single (exp207)", warp1), ("S=3 ens (deploy代理)", warp3)]:
        r = float(np.corrcoef(full249 - target, wv - target)[0, 1])
        RHO_VARIANTS[nm] = (np.array([[1.0, r], [r, 1.0]]), r, wv)

    print("=== アンカー ===")
    print(f"  LB_full249 = {LB_FULL249:.3f}  (honest CV {cv(full249):.3f}, LB−CV {LB_FULL249-cv(full249):+.3f})")
    print(f"  LB_warp    = {LB_WARP:.3f}  (honest CV {cv(warp1):.3f}, LB−CV {LB_WARP-cv(warp1):+.3f}"
          f"  ← ★warp は public 有利)")

    # ---- §1: exp236 の div 補正が転移するかの検定 ----
    print("\n=== §1 exp236 の div依存バイアス補正は full249 族に転移するか ===")
    rho, r_pt, _ = RHO_VARIANTS["single (exp207)"]
    e0, p0, d0 = lb_est_exp236([1.0, 0.0], m, rho)
    print(f"  [sanity] w=0(full249 単体): 補正後 {e0:.3f} vs 実測アンカー {LB_FULL249:.3f} → 誤差 {e0-LB_FULL249:+.3f}")
    e35, p35, d35 = lb_est_exp236([1 - TEAMMATE_W, TEAMMATE_W], m, rho)
    print(f"  [teammate] w=0.35: 補正後 {e35:.3f} vs 実測 {TEAMMATE_LB:.3f} → 誤差 {e35-TEAMMATE_LB:+.3f}"
          f" ({abs(e35-TEAMMATE_LB)/BIAS_SD:.1f}σ)")
    print("  🔴 アンカー自身を外す=out-of-family。→ div 補正は捨て、生 model_rmse を使う")

    # ---- §2: 生 model_rmse の検証 ----
    print("\n=== §2 生 model_rmse(アンカー厳密)で teammate 実測 6.761 を再現できるか ===")
    rows = []
    for nm, (rho, r_pt, wv) in RHO_VARIANTS.items():
        p = model_rmse([1 - TEAMMATE_W, TEAMMATE_W], m, rho)
        rows.append({"ρ の出所": nm, "ρ(per-point)": r_pt, "推定 LB @0.35": p,
                     "実測 6.761 との差": p - TEAMMATE_LB})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("  → 生 model_rmse は +0.13〜+0.27 の**やや悲観**側で当たる(div 補正の +0.56 より遥かに良い)")

    # ---- §3: 1点校正して重み掃引 ----
    print("\n=== §3 実測1点(6.761 @0.35)でオフセット校正 → 重み掃引 ===")
    ws = np.linspace(0, 1, 101)
    out = {}
    for nm, (rho, r_pt, wv) in RHO_VARIANTS.items():
        raw = np.array([model_rmse([1 - t, t], m, rho) for t in ws])
        off = raw[int(TEAMMATE_W * 100)] - TEAMMATE_LB     # 実測点に合わせるオフセット
        est = raw - off
        j = int(np.argmin(est))
        out[nm] = {"ws": ws, "raw": raw, "est": est, "offset": off,
                   "w_best": float(ws[j]), "lb_best": float(est[j]),
                   "cv": np.array([cv((1 - t) * full249 + t * wv) for t in ws])}
        print(f"\n  --- ρ = {nm} (offset {off:+.3f}) ---")
        print(f"    {'w_warp':>7s} {'推定LB':>8s} {'honest CV':>10s}")
        for t in [0.0, 0.10, 0.16, 0.20, 0.23, 0.30, 0.35, 0.45]:
            i = int(round(t * 100))
            mark = "  ← teammate 実測 6.761" if abs(t - TEAMMATE_W) < 1e-9 else ""
            print(f"    {t:7.2f} {est[i]:8.3f} {out[nm]['cv'][i]:10.3f}{mark}")
        print(f"    ★推定 LB 最小: w_warp={ws[j]:.2f} → {est[j]:.3f}"
              f"  (teammate 0.35 から {est[j]-TEAMMATE_LB:+.3f})")

    # ---- 図 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    for nm, o in out.items():
        ax.plot(o["ws"], o["est"], label=f"推定 LB (ρ={nm})")
        ax.scatter([o["w_best"]], [o["lb_best"]], marker="v", s=70, zorder=5)
    ax.scatter([TEAMMATE_W], [TEAMMATE_LB], marker="*", s=260, c="crimson", zorder=6,
               edgecolor="white", label=f"★実測 LB {TEAMMATE_LB} (warp {TEAMMATE_W})")
    ax.scatter([0], [LB_FULL249], marker="o", s=70, c="k", zorder=6,
               label=f"full249 単体 実測 {LB_FULL249}")
    ax.axhline(6.7, color="gray", ls=":", lw=1)
    ax.text(0.62, 6.705, "6.7", color="gray", fontsize=8)
    ax.set_xlabel("warp の重み"); ax.set_ylabel("public LB")
    ax.set_title("推定 public LB(アンカー方式・実測1点で校正)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_xlim(0, 0.7); ax.set_ylim(6.6, 7.4)

    ax = axes[1]
    o = out["single (exp207)"]
    ax.plot(o["ws"], o["cv"], color="tab:orange", label="honest CV (773井)")
    ax.plot(o["ws"], o["est"], color="tab:blue", label="推定 public LB (52井)")
    ax.axvline(0.16, color="tab:orange", ls="--", lw=1, label="CV 最適 0.16")
    ax.axvline(o["w_best"], color="tab:blue", ls="--", lw=1, label=f"LB 最適 {o['w_best']:.2f}")
    ax.axvline(TEAMMATE_W, color="crimson", ls=":", lw=1.2, label="teammate 0.35")
    ax.set_xlabel("warp の重み"); ax.set_ylabel("RMSE")
    ax.set_title("CV と LB で最適重みが違う(warp は public 有利 LB−CV=−1.89)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_xlim(0, 0.7)
    fig.suptitle("exp249: full249 + WARP の public LB 推定(HMM なし)")
    fig.tight_layout()
    fig.savefig(OUT / "exp249_lb_estimate.png", bbox_inches="tight")
    print(f"\nsaved {OUT/'exp249_lb_estimate.png'}")

    payload = {
        "anchors": {"full249": LB_FULL249, "warp": LB_WARP},
        "exp236_div_correction_transfers": False,
        "exp236_corrected_err_at_anchor": e0 - LB_FULL249,
        "exp236_corrected_err_at_teammate": e35 - TEAMMATE_LB,
        "variants": {nm: {"rho_perpoint": float(RHO_VARIANTS[nm][1]),
                          "raw_at_035": float(o["raw"][35]),
                          "offset_calib": float(o["offset"]),
                          "w_best": o["w_best"], "lb_est_best": o["lb_best"],
                          "gain_vs_035": float(o["lb_best"] - TEAMMATE_LB)}
                     for nm, o in out.items()},
        "note": ("生 model_rmse はアンカー厳密で teammate 実測を +0.13(single ρ)で再現。"
                 "exp236 の div 補正は full249 族に転移せず(アンカーを +0.774 外す)。"),
    }
    (OUT / "lb_estimate.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    pd.DataFrame({"w_warp": ws,
                  **{f"est_{nm}": o["est"] for nm, o in out.items()},
                  "cv_single": out["single (exp207)"]["cv"]}).to_csv(
        OUT / "lb_estimate_sweep.csv", index=False)


if __name__ == "__main__":
    main()
