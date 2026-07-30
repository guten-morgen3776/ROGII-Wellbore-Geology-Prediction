#!/usr/bin/env python3
"""exp283 STEP3b — v6lin: 5アーム凸ブレンドを **fold-honest** に測る。

計画書 §2-3 の SLSQP(6.6505)は全773 pooled 上で重みを引いた **楽観側上限**だった。
ここでは exp276/foldmap_geo.json の geo 5-fold で
  「fold f 以外の井で重みを SLSQP → fold f に適用」
を回し、選択バイアスを除いた OOF を作る。これが GBDT ルート(v6mat 等)が超えるべき壁。

出力: artifacts/linear/blend_linear.json / *_oof.npy
使い方: python3 blend_linear.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds
from scipy.optimize import minimize

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
ART = EXP_DIR / "artifacts"
AN276 = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
FOLDMAP = REPO / "EXP" / "exp276" / "foldmap_geo.json"
XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"
OUT = ART / "linear"

# exp265 の凍結重み(deploy 実績値。exp276 と同一)
EXP265_W = {"full249": 0.40, "warp": 0.05, "hmm": 0.15, "sdf": 0.40}
BASE4 = ["full249", "warp", "hmm", "sdf"]


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.asarray(e, np.float64) ** 2)))


def levswing(well, p, y) -> tuple[float, float]:
    d = pd.DataFrame({"w": well, "p": p, "t": y})
    m = d.groupby("w", sort=False)[["p", "t"]].transform("mean")
    lp, lt = m["p"].to_numpy(), m["t"].to_numpy()
    return rmse(lp - lt), rmse((p - lp) - (y - lt))


def fit_convex(M: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    """M: (n_arms, rows). 凸制約(和1, w>=0)で pooled RMSE を最小化。"""
    f = lambda w: rmse(w @ M - y)  # noqa: E731
    best = None
    for w0 in (np.ones(n) / n, np.eye(n)[int(np.argmin([rmse(M[i] - y) for i in range(n)]))]):
        r = minimize(f, w0, method="SLSQP",
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                     bounds=[(0.0, 1.0)] * n, options={"maxiter": 800, "ftol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    w = np.clip(best.x, 0, 1)
    return w / w.sum()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tb = pds.dataset(str(XY), format="parquet").to_table(columns=["well", "target"])
    well = tb.column("well").to_numpy(zero_copy_only=False).astype(str)
    y = tb.column("target").to_numpy(zero_copy_only=False).astype(np.float64)

    arms = {k: np.load(AN276 / f"{k}_oof.npy").astype(np.float64) for k in BASE4}
    arms["M2"] = np.load(ART / "m2_oof.npy").astype(np.float64)
    arms["M2fo"] = np.load(ART / "m2_oof_foldout.npy").astype(np.float64)
    arms["M3"] = np.load(ART / "m3_oof.npy").astype(np.float64)
    for k, v in arms.items():
        assert len(v) == len(y), f"{k} rows {len(v)} != {len(y)}"

    fold_of = json.loads(FOLDMAP.read_text())["fold_of"]
    row_fold = np.fromiter((fold_of[w] for w in well), dtype=np.int64, count=len(well))
    folds = sorted(set(row_fold.tolist()))

    # 土台検算
    anchor265 = sum(w * arms[k] for k, w in EXP265_W.items())
    print("=== 土台検算 ===")
    print(f"  persistence           = {rmse(y):.4f}  (期待 15.9099)")
    print(f"  exp265 凍結重みアンカー = {rmse(anchor265 - y):.4f}  (期待 6.8087)")
    assert abs(rmse(y) - 15.9099) < 1e-3
    assert abs(rmse(anchor265 - y) - 6.8087) < 2e-3

    results = {}
    for label, names in [("base4", BASE4), ("base4+M2", BASE4 + ["M2"]),
                         ("base4+M3", BASE4 + ["M3"]), ("base4+M2+M3", BASE4 + ["M2", "M3"]),
                         ("base4+M2foldout", BASE4 + ["M2fo"])]:
        M = np.vstack([arms[k] for k in names])
        n = len(names)
        # (a) in-sample(全773で重みを引く = 楽観側上限。計画書 §2-3 の再掲)
        w_in = fit_convex(M, y, n)
        r_in = rmse(w_in @ M - y)
        # (b) fold-honest(fold f 以外で重みを引き fold f に適用)
        oof = np.empty(len(y), dtype=np.float64)
        wf = {}
        for f in folds:
            tr, va = row_fold != f, row_fold == f
            w = fit_convex(M[:, tr], y[tr], n)
            oof[va] = w @ M[:, va]
            wf[int(f)] = np.round(w, 4).tolist()
        r_h = rmse(oof - y)
        lev, sw = levswing(well, oof, y)
        np.save(OUT / f"oof_{label.replace('+', '_')}.npy", oof.astype(np.float32))
        results[label] = {
            "arms": names, "rmse_insample": r_in, "w_insample": np.round(w_in, 4).tolist(),
            "rmse_foldhonest": r_h, "level": lev, "swing": sw, "w_per_fold": wf,
            "w_mean": np.round(np.mean([wf[f] for f in folds], axis=0), 4).tolist(),
            "w_std": np.round(np.std([wf[f] for f in folds], axis=0), 4).tolist(),
        }
        print(f"\n[{label}]  in-sample={r_in:.4f}  ★fold-honest={r_h:.4f} "
              f"(level {lev:.3f} / swing {sw:.3f})")
        print(f"    w_insample = {dict(zip(names, np.round(w_in, 3)))}")
        print(f"    w_mean     = {dict(zip(names, results[label]['w_mean']))}")
        print(f"    w_std      = {dict(zip(names, results[label]['w_std']))}")

    # ---- ★凍結重み(= exp276/exp275 の線形参照と同じ作法)。丸めた deploy 候補も出す ----
    #   ⚠fold-honest(fold ごとに重み再fit)は exp277 が報告した「held-out では固定重みに 0.075 負ける」
    #     現象を踏む(本実行でも base4 は 6.8016→6.8827 = +0.081、うち fold3 が +0.25 で HMM 重みが
    #     0.062 に落ちるのが主因)。よって exp276 の線形参照(6.8073/6.8087)と並べるべきは凍結重み側。
    print("\n=== ★凍結重み(全773で最適化 → 全行に適用。exp276 線形参照と同じ作法) ===")
    frozen = {}
    for label in ("base4", "base4+M2"):
        names, w = results[label]["arms"], np.array(results[label]["w_insample"])
        M = np.vstack([arms[k] for k in names])
        frozen[label] = {"w": w.tolist(), "rmse": rmse(w @ M - y)}
        print(f"  {label:12s} w={dict(zip(names, np.round(w, 3)))} -> {frozen[label]['rmse']:.4f}")
    for rnd in ([0.25, 0.00, 0.15, 0.40, 0.20], [0.25, 0.05, 0.15, 0.40, 0.15],
                [0.30, 0.00, 0.15, 0.40, 0.15], [0.25, 0.00, 0.10, 0.45, 0.20]):
        w = np.array(rnd, dtype=np.float64)
        assert abs(w.sum() - 1.0) < 1e-12, f"重み和が1でない: {w.sum()}"
        M = np.vstack([arms[k] for k in BASE4 + ["M2"]])
        r = rmse(w @ M - y)
        frozen[f"round_{'_'.join(f'{v:.2f}' for v in rnd)}"] = {"w": rnd, "rmse": r}
        print(f"  round {rnd} -> {r:.4f}")

    d = results["base4+M2"]["rmse_foldhonest"] - results["base4"]["rmse_foldhonest"]
    print(f"\n★fold-honest の M2 効果 = {d:+.4f} ft "
          f"(in-sample {results['base4+M2']['rmse_insample'] - results['base4']['rmse_insample']:+.4f})")
    print(f"★fold-out M2 版        = {results['base4+M2foldout']['rmse_foldhonest']:.4f} "
          f"(LOO 版 {results['base4+M2']['rmse_foldhonest']:.4f} との差 "
          f"{results['base4+M2foldout']['rmse_foldhonest'] - results['base4+M2']['rmse_foldhonest']:+.4f})")

    summary = {"persistence": rmse(y), "anchor_exp265_frozen": rmse(anchor265 - y),
               "results": results, "frozen": frozen}
    (OUT / "blend_linear.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[out] {OUT/'blend_linear.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
