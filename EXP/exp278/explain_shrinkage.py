#!/usr/bin/env python3
"""exp278 補遺 — 「×大域スケール c が共通成分を消す操作である」ことの導出と検算。

主張: [exp277](../exp277/README.md) A13 の `× c` は、exp278 B2 で特定した
**全アーム共通の縮み成分**をちょうど打ち消す操作である。以下を数値で確かめる。

  1. 各アームは単体ではほぼ正しく較正されている(c*_i ≈ 1)のに、blend だけ c*_b > 1 になる
  2. その理由 = 凸ブレンドは **雑音は打ち消すが縮みは平均するだけ**
  3. 理論式 c* = k_b·Var(y) / (k_b²·Var(y) + Var(u_b)) が実測 c* と一致する
  4. MSE の内訳 = c は「偏り」を半減させ「雑音」を増やす取引
  5. 最適 c は難易度層ごとに違う(Q1 0.44 / Q5 1.20)→ 大域 c が易井を痛める理由
     + 難易度を知っていた場合の天井(oracle)

記法: p_i = k_i·y + u_i (k_i = <p_i,y>/<y,y> の原点通過回帰、u_i ⊥ y)
      誤差 e_i = p_i − y = (k_i − 1)·y + u_i  … 第1項が「共通の縮み」
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
W265 = np.array([0.40, 0.15, 0.05, 0.40])
ANCH = REPO / "EXP" / "exp276" / "artifacts" / "anchors"


def main():
    tab = pd.read_csv(REPO / "EXP/exp277/artifacts/well_table.csv")
    well, y, _ = load_arms()
    N = len(y)
    P = {a: np.load(ANCH / f"{a}_oof.npy").astype(np.float64) for a in ARMS}
    cnt = tab["n_eval"].to_numpy(np.int64)
    codes = np.repeat(np.arange(len(tab)), cnt)
    b = sum(w * P[a] for w, a in zip(W265, ARMS))
    vy = float(y @ y)
    assert abs(rmse(np.zeros(N), y) - 15.9099) < 1e-3
    assert abs(rmse(b, y) - 6.8087) < 2e-3

    print("=" * 92)
    print("exp278 補遺 — 『×大域スケール c』はなぜ共通の縮みを消す操作なのか")
    print("=" * 92)

    print("\n【1】各アームは単体では正しく較正されているか (c* = <p,y>/<p,p> が 1 なら最適)")
    print(f"  {'arm':<9}{'k(縮み)':>9}{'c*':>8}{'1/k':>8}{'ρ(p,y)':>9}{'RMSE':>8}{'×c* 後':>9}")
    for a in ARMS:
        p = P[a]
        k = float(p @ y / vy); c = float(p @ y / (p @ p))
        print(f"  {LBL[a]:<9}{k:9.3f}{c:8.3f}{1/k:8.3f}{np.corrcoef(p,y)[0,1]:9.3f}"
              f"{rmse(p,y):8.3f}{rmse(c*p,y):9.3f}")
    kb = float(b @ y / vy); cb = float(b @ y / (b @ b))
    rhob = float(np.corrcoef(b, y)[0, 1])
    print(f"  {'blend':<9}{kb:9.3f}{cb:8.3f}{1/kb:8.3f}{rhob:9.3f}{rmse(b,y):8.3f}{rmse(cb*b,y):9.3f}")
    print(f"  ★単体は c*≈1(較正済)なのに blend だけ {cb:.3f} > 1 = 過小に縮んでいる")
    print(f"  恒等式 c*·k = ρ²: {cb*kb:.4f} vs ρ²={rhob**2:.4f}(原点通過なので平均項ぶん僅差)")

    print("\n【2】理由 — 凸ブレンドは『雑音は打ち消すが縮みは平均するだけ』")
    ks = np.array([float(P[a] @ y / vy) for a in ARMS])
    vu = np.array([float(((P[a] - ks[i] * y) ** 2).sum()) / N for i, a in enumerate(ARMS)])
    ub = b - kb * y
    vU = float(ub @ ub) / N
    print("  Var(u_i) = " + "  ".join(f"{LBL[a]}={v:.1f}" for a, v in zip(ARMS, vu)))
    print(f"  Σw_i·Var(u_i) = {float(W265@vu):7.1f}   ← アームが完全相関ならこの値になる")
    print(f"  実際の Var(u_b) = {vU:7.1f}   ← 脱相関で {(1-vU/float(W265@vu))*100:.0f}% 打ち消された")
    print(f"  k_b = Σw_i·k_i  = {float(W265@ks):7.4f}   = 実測 {kb:.4f}  ← 縮みは平均されるだけで減らない")
    print("  ★= blend は S/N だけ良くなり、縮みはそのまま残る → 『自分の精度の割に控えめ』な予測になる")

    print("\n【3】理論式との一致")
    vY = vy / N
    print(f"  c* = k_b·Var(y) / (k_b²·Var(y) + Var(u_b))")
    print(f"     = {kb:.4f}·{vY:.1f} / ({kb:.4f}²·{vY:.1f} + {vU:.1f}) = "
          f"{kb*vY/(kb**2*vY+vU):.4f}   (実測 {cb:.4f})")
    print(f"  ★c*={cb:.3f} < 1/k_b={1/kb:.3f} = **縮みを全部は戻さない**(戻すと雑音も増えるため)")

    print("\n【4】MSE の内訳 — 『偏りを半減させ雑音を増やす』取引")
    print(f"  MSE(c) = (c·k_b − 1)²·Var(y) + c²·Var(u_b)")
    print(f"  {'':<16}{'偏り項':>10}{'雑音項':>10}{'合計':>10}{'RMSE':>9}")
    for c, nm in [(1.0, "c=1 (exp265)"), (cb, f"c={cb:.4f}")]:
        bi = (c * kb - 1) ** 2 * vY; no = c ** 2 * vU
        print(f"  {nm:<16}{bi:10.1f}{no:10.1f}{bi+no:10.1f}{np.sqrt(bi+no):9.3f}")

    print("\n【5】最適 c は難易度層ごとに違う → 大域 c が易井を痛める理由")
    q = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()[codes]
    print(f"  {'':<6}{'k_b':>8}{'Var(y)':>10}{'Var(u_b)':>10}{'雑音/信号':>10}{'その層の最適c':>14}")
    for k5 in range(5):
        m = q == k5
        yy, bb = y[m], b[m]
        kq = float(bb @ yy / (yy @ yy))
        vYq = float(yy @ yy) / m.sum()
        uq = bb - kq * yy; vUq = float(uq @ uq) / m.sum()
        print(f"  Q{k5+1:<5}{kq:8.3f}{vYq:10.1f}{vUq:10.1f}{vUq/vYq:10.3f}"
              f"{kq*vYq/(kq**2*vYq+vUq):14.3f}")
    print("  ★易井は Var(y) が小さく雑音/信号比が大きい → 最適 c は 1 未満。")
    print("    そこへ大域 c=1.0966 を当てると過剰に伸ばす = 悪化。難井は逆(最適 1.195)。")

    ph = np.empty(N)
    for k5 in range(5):
        m = q == k5
        ph[m] = b[m] * float(b[m] @ y[m] / (b[m] @ b[m]))
    print(f"\n  難易度5分位ごとに最適 c (oracle) : {rmse(ph,y):.4f}")
    print(f"  大域 c (in-sample 上限)          : {rmse(cb*b,y):.4f}")
    print(f"  exp265 そのまま                  : {rmse(b,y):.4f}")
    print(f"  → 難易度を知っていれば さらに {rmse(cb*b,y)-rmse(ph,y):.3f}ft あるが、難易度は oracle。")
    print(f"     leak-free 代理では届かない(B7: 最良 6.7081 > 大域 6.7049)。")


if __name__ == "__main__":
    main()
