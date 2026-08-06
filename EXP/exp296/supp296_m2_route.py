"""exp296 補遺 — **「C354 は M2 を特徴に含むから A1 は結局 exp293 と同系統では?」を検証する**。

> ユーザ指摘(2026-08-04):
> **「c354 は M2 を特徴量として含んでるから exp292 に追加しても結局 exp293 と同系統のスコアになるのか
> exp296 は多分 LB も exp293 と似た様な感じになるはずです」**

C354 の 354特徴のうち **20列が M2 由来**(`m2_path_d` / `blend035_full249_m2` / `m2_minus_*` / `src_stack_m2_*`、
彼らの D_CHAIN_SUMMARY で **gain share 25.05%** = 単一ブロック最大)。
一方 [exp293](../exp293/README.md) は M2 を **線形アーム(w .203) + ModelB 特徴(20/441列)** の両方で入れ、
**LB 転移率 −70.3%**(ΔCV −0.239 → ΔLB +0.168)を食らった。
→ A1(V5+C354) が「M2 を GBDT 経由で入れただけの exp293」なら LB も同じ轍を踏む。

★ 測るもの
  T1 M2 が C354 に吸収されているか  … V5+C354+M2(7arm) で M2 が重みを取るか / B1−M2 の損失
  T2 A1 と F6 は同じ予測器か        … 誤差の相関・差の RMS・井単位プロファイル
  T3 利得の難易度分布               … base 難易度五分位ごとの Δ(public は易井寄り [[exp175]])

出力: artifacts/supp296_m2_route.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
E293 = REPO / "EXP" / "exp293"
YIYU = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend  # noqa: E402


def load():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
        "c354": np.load(YIYU / "frozen_oof" / "d_strict_oof.npy").astype(np.float64).ravel(),
    }
    return A, t, base["folds"].astype(np.int8), base["wells"].astype(str)


LADDER = {
    "V5":      ["modelb", "warp", "hmm", "sdf", "tabm"],
    "M6*":     ["modelb", "warp", "hmm", "sdf", "tabm", "m2"],            # V5+M2(exp293 M6 相当)
    "A1":      ["modelb", "warp", "hmm", "sdf", "tabm", "c354"],          # exp296 主処置
    "A3":      ["modelb", "warp", "hmm", "sdf", "tabm", "c354", "m2"],    # ★T1: 両方入れる
    "F6":      ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],         # exp293
    "B1":      ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"], # exp297 主処置
    "B1-m2":   ["modelb441", "warp", "hmm", "sdf", "tabm", "c354"],       # ★T1: B1 から M2 を抜く
}


def main() -> int:
    A, t, fold, wells = load()
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    cnt = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1.0)
    out: dict = {"blend": {}, "T1": {}, "T2": {}, "T3": {}}

    P = {}
    print("=== ラダー(winsor κ=1.25 → 凸重み → 奇3次, held-fold crossfit) ===")
    for tag, keys in LADDER.items():
        r, p = run_blend([A[k] for k in keys], t, fold, winsor=True, cubic=True)
        P[tag] = p
        w = np.mean(np.array(r["held_weights"]), axis=0)
        out["blend"][tag] = {"cv": r["cv"], "w": {k: round(float(x), 4) for k, x in zip(keys, w)}}
        print(f"  {tag:7s} CV={r['cv']:8.4f}  w=" + str({k: round(float(x), 3) for k, x in zip(keys, w)}))

    # ---------------- T1: C354 は M2 を吸収しているか ----------------
    out["T1"] = {
        "A3_m2_weight": out["blend"]["A3"]["w"]["m2"],
        "A3_c354_weight": out["blend"]["A3"]["w"]["c354"],
        "A3_minus_A1": out["blend"]["A3"]["cv"] - out["blend"]["A1"]["cv"],
        "A1_minus_M6star": out["blend"]["A1"]["cv"] - out["blend"]["M6*"]["cv"],
        "B1_minus_B1nom2": out["blend"]["B1"]["cv"] - out["blend"]["B1-m2"]["cv"],
        "B1nom2_minus_F6": out["blend"]["B1-m2"]["cv"] - out["blend"]["F6"]["cv"],
    }
    print("\n=== T1: M2 は C354 に吸収されているか ===")
    print(f"  A3(V5+C354+M2) で M2 が取る重み       = {out['T1']['A3_m2_weight']:.4f}  (C354 は {out['T1']['A3_c354_weight']:.4f})")
    print(f"  A3 − A1  (C354 の上に M2 を足す利得)  = {out['T1']['A3_minus_A1']:+.4f}")
    print(f"  B1 − B1-m2 (C354 がある所で M2 を足す)= {out['T1']['B1_minus_B1nom2']:+.4f}")
    print(f"  A1 − M6*  (M2 の代わりに C354)        = {out['T1']['A1_minus_M6star']:+.4f}")

    # ---------------- T2: A1 と F6 は同じ予測器か ----------------
    def wl(p):
        return np.bincount(codes, weights=p - t, minlength=nw) / cnt

    pairs = [("A1", "F6"), ("A1", "M6*"), ("A1", "B1"), ("F6", "M6*"), ("A1", "V5"), ("F6", "B1")]
    print("\n=== T2: ブレンド予測器どうしの近さ ===")
    for a, b in pairs:
        ea, eb = P[a] - t, P[b] - t
        rec = {"rho_row": float(np.corrcoef(ea, eb)[0, 1]),
               "rho_level": float(np.corrcoef(wl(P[a]), wl(P[b]))[0, 1]),
               "rms_diff": float(np.sqrt(np.mean((P[a] - P[b]) ** 2)))}
        out["T2"][f"{a}_vs_{b}"] = rec
        print(f"  {a:4s} vs {b:4s}  ρ_row={rec['rho_row']:.4f}  ρ_level={rec['rho_level']:.4f}  "
              f"RMS(差)={rec['rms_diff']:.3f} ft")

    # ---------------- T3: 利得の難易度分布 ----------------
    # base 難易度 = V5 の井単位 RMSE の五分位(Q1 易 … Q5 難)
    def well_rmse(p):
        return np.sqrt(np.bincount(codes, weights=(p - t) ** 2, minlength=nw) / cnt)

    q = np.quantile(well_rmse(P["V5"]), [0.2, 0.4, 0.6, 0.8])
    bucket = np.digitize(well_rmse(P["V5"]), q)
    print("\n=== T3: base(V5) 難易度五分位ごとの pooled RMSE ===")
    print(f"  {'':10s}" + "".join(f"{'Q'+str(i+1):>10s}" for i in range(5)))
    for tag in ("V5", "M6*", "A1", "F6", "B1"):
        row = []
        for i in range(5):
            m = np.isin(codes, np.flatnonzero(bucket == i))
            row.append(float(np.sqrt(np.mean((P[tag][m] - t[m]) ** 2))))
        out["T3"][tag] = row
        print(f"  {tag:10s}" + "".join(f"{v:10.3f}" for v in row))
    print(f"\n  --- V5 からの Δ (負=改善) ---")
    for tag in ("M6*", "A1", "F6", "B1"):
        d = [out["T3"][tag][i] - out["T3"]["V5"][i] for i in range(5)]
        out["T3"][tag + "_delta_vs_V5"] = d
        print(f"  {tag:10s}" + "".join(f"{v:+10.3f}" for v in d))

    # ---------------- T4: 52井 draw シミュレーション ----------------
    # public は 52井の favorable(易井寄り) draw([[exp175]]/[[exp236]])。
    # 一様 draw と「易井に偏った draw」の両方で A1 / F6 / B1 の勝率を出す。
    sse = {tag: np.bincount(codes, weights=(P[tag] - t) ** 2, minlength=nw) for tag in P}
    rng = np.random.default_rng(2960)
    rank = np.argsort(np.argsort(well_rmse(P["V5"])))          # 0=易 … nw-1=難
    p_easy = (nw - rank) ** 2.0
    p_easy = p_easy / p_easy.sum()                              # 易井を強く引く分布
    out["T4"] = {}
    print("\n=== T4: 52井 draw シミュレーション(5000回) ===")
    for label, prob in (("一様", None), ("易井寄り(public 模擬)", p_easy)):
        idx = rng.choice(nw, size=(5000, 52), p=prob)
        n = cnt[idx].sum(1)
        r = {tag: np.sqrt(sse[tag][idx].sum(1) / n) for tag in ("V5", "M6*", "A1", "F6", "B1")}
        rec = {f"mean_{tag}": float(r[tag].mean()) for tag in r}
        for a, b in (("A1", "F6"), ("A1", "M6*"), ("B1", "F6"), ("A1", "V5"), ("F6", "V5"), ("B1", "V5")):
            rec[f"P({a}<{b})"] = float(np.mean(r[a] < r[b]))
            rec[f"mean_delta_{a}_{b}"] = float(np.mean(r[a] - r[b]))
        out["T4"][label] = rec
        print(f"  [{label}]")
        print("    平均RMSE  " + "  ".join(f"{tag}={r[tag].mean():.3f}" for tag in r))
        for a, b in (("A1", "F6"), ("A1", "M6*"), ("B1", "F6"), ("A1", "V5"), ("F6", "V5"), ("B1", "V5")):
            print(f"    P({a} < {b}) = {rec[f'P({a}<{b})']:.3f}   平均Δ = {rec[f'mean_delta_{a}_{b}']:+.4f}")

    (ART / "supp296_m2_route.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
