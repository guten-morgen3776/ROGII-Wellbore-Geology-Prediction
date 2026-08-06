#!/usr/bin/env python3
"""exp292 STEP0c — 特徴量数スイープ(§5B).

目的は **形状の把握**であって列集合の選択ではない(§5B-4)。

軸A: 入れ子(411/397/375/272, exp282 = LGBM の gain/冗長解析 由来)
軸B: ランダム部分集合(100/200/300/411 × 3 draw, モデル非依存)★本命

★終点は RMSE 単体ではなく 3つ組:
    standalone RMSE  /  ρ_level(vs 各既存アーム)  /  **5アーム blend の ΔCV**
  RMSE だけで決めると exp287 の savgol(単体は良いのにブレンドで逆転)や
  exp285 の C1(standalone 良いのに ρ 0.545 で +0.065 悪化)と同じ誤りを踏む。
  blend ΔCV は run_blend が数秒なので、代理でなく **本物の終点**を直接測る。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/sweep_ncols.py --model ridge [--only A_411,B_100_d0]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(E))
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend                      # noqa: E402
from common292 import colsets, load_data, rho_level, ridge_oof   # noqa: E402

BASE_CV = 6.4808                                  # STEP0b で再現済(§12 V0)
ARMS = ["modelb", "warp", "hmm", "sdf"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ridge", "tabm"], default="ridge")
    ap.add_argument("--only", default="", help="カンマ区切りで構成を限定(スモーク用)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4,
                    help="★スイープは形状把握の probe(§5B-3)。全構成が同一行集合を使うので "
                         "構成間の Δ は paired で精度が高い。既定 4 = 946k 行")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    X, y, well, fold, feats = load_data()
    base = np.load(ART / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    assert np.allclose(y, t, atol=1e-6), "y と canonical truth が一致しない(行順ゲート)"
    arms = {k: base[k].astype(np.float64) for k in ARMS}

    uw, well_codes = np.unique(well, return_inverse=True)
    nw = len(uw)

    # ★probe の行集合。全構成で同一なので構成間の Δ は paired = 高精度。
    n = len(y)
    uni = np.zeros(n, bool)
    uni[:: args.stride] = True
    U = np.flatnonzero(uni)
    tU, foldU = t[U], fold[U]
    armsU = {k: v[U] for k, v in arms.items()}
    codesU = well_codes[U]

    # ★base も同じ行集合で取り直す(6.4808 は全行の値なので直接引き算できない)
    rb, _ = run_blend([armsU[k] for k in ARMS], tU, foldU, winsor=True, cubic=True)
    base_cv = rb["cv"]
    print(f"[probe] stride={args.stride} rows={len(U):,}  base(4arm,P3)={base_cv:.4f} "
          f"(全行 base={BASE_CV})", flush=True)

    cs = colsets(feats)
    if args.only:
        keep = set(args.only.split(","))
        cs = {k: v for k, v in cs.items() if k in keep}

    outp = ART / f"sweep_{args.model}_s{args.stride}.json"
    res = json.loads(outp.read_text()) if outp.exists() else {}
    res["_meta"] = {"stride": args.stride, "rows": int(len(U)), "base_cv_probe": base_cv,
                    "base_cv_full": BASE_CV}

    for name, cols in cs.items():
        if name in res:
            print(f"[skip] {name}(既に結果あり)", flush=True)
            continue
        t0 = time.time()
        if args.model == "ridge":
            oof, alphas = ridge_oof(X, y, fold, cols, well_codes=well_codes,
                                    seed=args.seed, universe=uni)
            extra = {"alphas": alphas}
        else:
            raise SystemExit("tabm は tabm_probe.py 側で実行する")

        oU = oof[U]
        sa = float(np.sqrt(np.mean((oU - tU) ** 2)))
        rho = {k: rho_level(oU, v, tU, codesU, nw) for k, v in armsU.items()}
        r5, _ = run_blend([armsU[k] for k in ARMS] + [oU], tU, foldU, winsor=True, cubic=True)
        w5 = np.mean(r5["held_weights"], axis=0)

        res[name] = {"n_cols": len(cols), "standalone": sa, "rho_level": rho,
                     "blend5_cv": r5["cv"], "blend5_delta": r5["cv"] - base_cv,
                     "weight_new": float(w5[-1]),
                     "weights": dict(zip(ARMS + ["new"], np.round(w5, 4).tolist())),
                     "secs": time.time() - t0, **extra}
        np.save(ART / f"oof_{args.model}_{name}_s{args.stride}.npy", oU.astype(np.float32))
        outp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"[{name:12s}] p={len(cols):3d}  standalone={sa:7.4f}  "
              f"ρ(modelb)={rho['modelb']:+.3f}  blend5={r5['cv']:.4f} "
              f"(Δ{r5['cv']-base_cv:+.4f})  w_new={w5[-1]:.3f}  {time.time()-t0:.0f}s", flush=True)

    print(f"\n[ok] {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
