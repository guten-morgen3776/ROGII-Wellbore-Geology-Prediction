#!/usr/bin/env python3
"""旧(leaky) OOF と 新(clean) OOF で、ブレンド最適重みが実際に動くかを比べる.

採用可否の判断はここに帰着する:
  * 重みがほぼ動かない → クリーン fold の採用は**無コストで安全側**。迷わず採用してよい。
  * 重みが大きく動く   → どちらが LB を当てるかの実測(提出)が必要。

アーム(exp249 と同じ3本):
  full249 : 旧 = exp242 出荷推論 / 新 = exp266 csv arm
  WARP    : 旧 = exp207 oof_raw  / 新 = exp267 oof_raw_<tag>
  HMM     : exp223 — **学習を持たないので fold 非依存**(両方で同一)

重みは井単位 Gram に落として SLSQP(多点スタート)と全列挙 grid を突合する
([[simplex-grid-must-be-cross-checked-with-slsqp]] の教訓)。

  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp267/blend_compare.py --warp-new-tag csv100
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_all(warp_new_tag: str):
    """全アームを共通の行順(sorted well)へ揃えて返す."""
    hmm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    wid = [str(w) for w in hmm["wid"]]
    n = hmm["n"].astype(int)
    true = hmm["true"].astype(np.float64)

    w_old = np.load(REPO / "EXP/exp207/oof_raw.npz")
    assert [str(x) for x in w_old["wid"]] == wid, "exp207 の井順が違う"
    w_new = np.load(HERE / f"oof_raw_{warp_new_tag}.npz")
    assert [str(x) for x in w_new["wid"]] == wid, "exp267 の井順が違う"

    f_old = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
    f_new = np.load(REPO / "EXP/exp266/artifacts/main/oof_csv.npz", allow_pickle=True)
    fw = f_old["well"].astype(str)
    assert (fw == f_new["well"].astype(str)).all(), "full249 新旧の行順が違う"
    # full249 は drift 空間。絶対TVT に戻す: last_tvt = true - target
    last = true - f_old["target"].astype(np.float64)
    assert list(pd.unique(fw)) == wid, "full249 の井順が exp223 と違う"

    arms = {
        "old": {"full249": f_old["oof"].astype(np.float64) + last,
                "warp": w_old["pred"].astype(np.float64),
                "hmm": hmm["hmm"].astype(np.float64)},
        "new": {"full249": f_new["oof"].astype(np.float64) + last,
                "warp": w_new["pred"].astype(np.float64),
                "hmm": hmm["hmm"].astype(np.float64)},
    }
    return arms, true, np.array(wid), n


def solve(P: np.ndarray, y: np.ndarray):
    """凸結合(和1・非負)で pooled RMSE 最小の重みを SLSQP と grid の両方で求める."""
    k = P.shape[1]
    G = P.T @ P
    b = P.T @ y
    c = float(y @ y)
    N = len(y)

    # ★SSE は 1e8 オーダーで SLSQP の ftol が効かない。MSE に正規化して解く
    def mse(w):
        return float(w @ G @ w - 2 * w @ b + c) / N

    def sse(w):
        return mse(w) * N

    best = None
    for start in itertools.chain([np.full(k, 1 / k)], np.eye(k)):
        r = minimize(mse, start, method="SLSQP",
                     bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                     options={"maxiter": 1000, "ftol": 1e-14})
        # success フラグに依存しない(制約付き二次計画なので値で選ぶ)
        if best is None or r.fun < best.fun:
            best = r
    w_s = np.clip(best.x, 0, 1)
    w_s = w_s / w_s.sum()

    # 全列挙 grid(step 0.005)で突合
    step = 0.005
    m = int(round(1 / step))
    gw, gs = None, np.inf
    for i in range(m + 1):
        for j in range(m + 1 - i):
            w = np.array([i, j, m - i - j], np.float64) / m
            s = sse(w)
            if s < gs:
                gs, gw = s, w
    d = abs(np.sqrt(sse(w_s) / N) - np.sqrt(gs / N))
    assert d < 1e-3, f"SLSQP と grid が不一致 |Δ|={d:.6f}"
    return w_s, float(np.sqrt(sse(w_s) / N)), gw, float(np.sqrt(gs / N))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warp-new-tag", default="csv100")
    args = ap.parse_args()
    arms, y, wid, n = load_all(args.warp_new_tag)
    names = ["full249", "warp", "hmm"]

    print(f"点数={len(y):,} 井={len(wid)}")
    out = {}
    for reg in ("old", "new"):
        P = np.column_stack([arms[reg][k] for k in names])
        print(f"\n=== {reg} fold ===")
        for k in names:
            print(f"  {k:8s} standalone = {np.sqrt(np.mean((arms[reg][k]-y)**2)):.4f}")
        w, r, gw, gr = solve(P, y)
        fixed = np.array([0.60, 0.20, 0.20])          # exp249 の固定重み
        rf = float(np.sqrt(np.mean((P @ fixed - y) ** 2)))
        if reg == "old":
            # ★再現ゲート: 旧 fold + exp249 固定重み は既知値 7.4831 でなければならない
            assert abs(rf - 7.4831) < 5e-4, f"exp249 honest e207 の再現に失敗: {rf:.4f} != 7.4831"
            print("  🟢 再現ゲート: exp249 honest(e207) = 7.4831 と一致")
        print(f"  最適重み = {dict(zip(names, np.round(w,4)))}  → {r:.4f}")
        print(f"  grid突合 = {dict(zip(names, gw))} → {gr:.4f}  (|Δ|={abs(r-gr):.6f})")
        print(f"  exp249固定(0.60/0.20/0.20) = {rf:.4f}")
        out[reg] = {"weights": dict(zip(names, w.tolist())), "rmse": r,
                    "rmse_exp249_fixed": rf,
                    "standalone": {k: float(np.sqrt(np.mean((arms[reg][k]-y)**2))) for k in names}}

    dw = {k: out["new"]["weights"][k] - out["old"]["weights"][k] for k in names}
    print("\n=== 重みの移動 (new − old) ===")
    for k in names:
        print(f"  {k:8s} {out['old']['weights'][k]:.4f} → {out['new']['weights'][k]:.4f}  ({dw[k]:+.4f})")
    print(f"\n最大移動 = {max(abs(v) for v in dw.values()):.4f}")
    print("★ 移動が小さい(<0.05)なら、クリーン fold の採用はブレンド重みをほぼ変えない"
          "=無コストで安全側。大きいなら LB 実測が要る。")
    out["delta_weights"] = dw
    json.dump(out, open(HERE / f"blend_compare_{args.warp_new_tag}.json", "w"), indent=2)
    print(f"\nsaved blend_compare_{args.warp_new_tag}.json")


if __name__ == "__main__":
    main()
