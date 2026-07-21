"""exp264 / STEP 6 — blend 利得のロバストネス(監査指摘の修正版)。

監査(wf_6da1f1d0)で corr_arms.py の 2 つの欠陥が指摘されたので、ここで正す:
  (a) bootstrap がトートロジー: 3arm/4arm 両方を「同じリサンプル行で再最適化して同じ行で採点」
      していた。4arm の単体は 3arm を包含するので r_new <= r_base は恒等式 → P=1.000 は無意味。
      → **out-of-bag** に変更(in-bag で重み最適化 → out-of-bag で採点)。
  (b) grid の刻みが粗い(step=0.05)ため SLSQP の突合せになっていなかった。
      → per-well Gram 行列に落として step=0.005 の全列挙にする。

追加: λ ハンディキャップ掃引。exp264 の誤差を λ 倍(= その分だけ弱いアームだったと仮定)して
利得が消える λ を求める。best-epoch 選択の楽観分をどれだけ食えるかの余裕度になる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
from correlate import load_arms, rmse  # noqa: E402

ARMS = ["full249", "warp_ms", "hmm", "exp264"]


# ── per-well Gram: RMSE^2 = (w'Gw - 2w'c + s) / n ────────────────────────────
def per_well_gram(P: np.ndarray, t: np.ndarray, well: np.ndarray):
    uniq, inv = np.unique(well, return_inverse=True)
    W = len(uniq)
    k = P.shape[1]
    G = np.zeros((W, k, k))
    c = np.zeros((W, k))
    s = np.zeros(W)
    n = np.bincount(inv).astype(float)
    for i in range(k):
        c[:, i] = np.bincount(inv, weights=P[:, i] * t)
        for j in range(i, k):
            v = np.bincount(inv, weights=P[:, i] * P[:, j])
            G[:, i, j] = v
            G[:, j, i] = v
    s[:] = np.bincount(inv, weights=t * t)
    return G, c, s, n


def gram_rmse(w: np.ndarray, G: np.ndarray, c: np.ndarray, s: float, n: float) -> float:
    return float(np.sqrt(max(w @ G @ w - 2 * w @ c + s, 0.0) / n))


def agg(G, c, s, n, idx=None, weights=None):
    if idx is None:
        return G.sum(0), c.sum(0), s.sum(), n.sum()
    if weights is None:
        return G[idx].sum(0), c[idx].sum(0), s[idx].sum(), n[idx].sum()
    w = weights[:, None, None]
    return (G * w).sum(0), (c * weights[:, None]).sum(0), (s * weights).sum(), (n * weights).sum()


def solve_slsqp(G, c, s, n, n_start: int = 5):
    k = G.shape[0]
    best = (None, np.inf)
    starts = [np.full(k, 1.0 / k)]
    for i in range(min(k, n_start - 1)):
        w = np.full(k, 0.1 / max(k - 1, 1)); w[i] = 0.9
        starts.append(w / w.sum())
    for w0 in starts:
        r = minimize(lambda w: gram_rmse(w, G, c, s, n), w0, method="SLSQP",
                     bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                     options={"maxiter": 800, "ftol": 1e-14})
        w = np.clip(r.x, 0, None); w /= w.sum()
        v = gram_rmse(w, G, c, s, n)
        if v < best[1]:
            best = (w, v)
    return best


def solve_grid_exact(G, c, s, n, step: float = 0.005):
    """和=1 の全列挙(Gram なので 3.78M 行を触らずに済む)。k<=4 用。"""
    k = G.shape[0]
    m = int(round(1 / step))
    if k == 3:
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        ok = (i + j) <= m
        Wm = np.stack([i[ok], j[ok], m - i[ok] - j[ok]], 1) / m
    elif k == 4:
        rows = []
        for a in range(m + 1):
            b, cc = np.meshgrid(np.arange(m + 1 - a), np.arange(m + 1 - a), indexing="ij")
            ok = (b + cc) <= (m - a)
            rows.append(np.stack([np.full(ok.sum(), a), b[ok], cc[ok], m - a - b[ok] - cc[ok]], 1))
        Wm = np.concatenate(rows) / m
    else:
        raise ValueError(k)
    q = np.einsum("ni,ij,nj->n", Wm, G, Wm) - 2 * Wm @ c + s
    idx = int(np.argmin(q))
    return Wm[idx], float(np.sqrt(max(q[idx], 0) / n)), len(Wm)


def main() -> int:
    well, target, arms = load_arms()
    z = np.load(EXP_DIR / "arm264_canonical.npz")
    arms["exp264"] = z["exp264_argmin"].astype(np.float64)
    zw = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    arms["warp_ms"] = (zw["ensemble"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    P = np.stack([arms[k] for k in ARMS], 1)
    G, c, s, n = per_well_gram(P, target, well)
    W = len(n)
    print(f"wells={W} N={int(n.sum()):,}  arms={ARMS}")

    idx3, idx4 = [0, 1, 2], [0, 1, 2, 3]

    def sub(idx, sel=None, weights=None):
        Gs, cs, ss, ns = agg(G[:, idx][:, :, idx], c[:, idx], s, n, sel, weights)
        return Gs, cs, ss, ns

    print("\n=== [修正 b] SLSQP vs 全列挙 grid(step=0.005) ===")
    for name, idx in (("3arm", idx3), ("4arm(+exp264)", idx4)):
        w_s, r_s = solve_slsqp(*sub(idx))
        w_g, r_g, nc = solve_grid_exact(*sub(idx), step=0.005)
        print(f"  {name:14s} SLSQP {r_s:.4f} w={np.round(w_s,3).tolist()}")
        print(f"  {'':14s} grid  {r_g:.4f} w={np.round(w_g,3).tolist()}  ({nc:,} 点)  |Δ|={abs(r_s-r_g):.5f}")
    w3, r3 = solve_slsqp(*sub(idx3))
    w4, r4 = solve_slsqp(*sub(idx4))
    print(f"  gain = {r4-r3:+.4f} ft   w(exp264)={w4[3]:.3f}")
    print(f"  ※ exp264 投入で warp_ms の重みが {w3[1]:.3f} → {w4[1]:.3f} (置換的側面あり)")

    print("\n=== [修正 a] out-of-bag bootstrap (in-bag で重み最適化 → OOB で採点) ===")
    rng = np.random.default_rng(0)
    gains, r3s, r4s = [], [], []
    for _ in range(600):
        pick = rng.integers(0, W, W)
        cnt = np.bincount(pick, minlength=W).astype(float)
        oob = np.flatnonzero(cnt == 0)
        if len(oob) < 30:
            continue
        wb3, _ = solve_slsqp(*sub(idx3, None, cnt))
        wb4, _ = solve_slsqp(*sub(idx4, None, cnt))
        a3 = gram_rmse(wb3, *sub(idx3, oob))
        a4 = gram_rmse(wb4, *sub(idx4, oob))
        r3s.append(a3); r4s.append(a4); gains.append(a4 - a3)
    gains = np.array(gains)
    print(f"  n_boot={len(gains)}  P(4arm < 3arm) = {(gains<0).mean():.4f}")
    print(f"  gain mean {gains.mean():+.4f}  5%tile {np.percentile(gains,5):+.4f}  "
          f"95%tile(最も利得が小さい側) {np.percentile(gains,95):+.4f}")

    print("\n=== λ ハンディキャップ掃引 (exp264 の誤差を λ 倍 = それだけ弱いと仮定) ===")
    e264 = arms["exp264"] - target
    rows = []
    for lam in [1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.7, 1.71, 1.8, 2.0]:
        Pl = P.copy()
        Pl[:, 3] = target + lam * e264
        Gl, cl, sl, nl = per_well_gram(Pl, target, well)
        Gs, cs, ss, ns = agg(Gl, cl, sl, nl)
        w, r = solve_slsqp(Gs, cs, ss, ns)
        stand = rmse(Pl[:, 3], target)
        rows.append({"lam": lam, "exp264_standalone": round(stand, 4),
                     "blend4": round(r, 4), "gain": round(r - r3, 4), "w264": round(w[3], 3)})
        print(f"  λ={lam:4.2f}  exp264 単体 {stand:6.3f} ft  4arm {r:.4f}  "
              f"gain {r-r3:+.4f}  w(exp264)={w[3]:.3f}")
    pd.DataFrame(rows).to_csv(EXP_DIR / "handicap_sweep.csv", index=False)

    print("\n=== LOFO: 4arm から 1 本抜いたときの悪化 ===")
    for i, k in enumerate(ARMS):
        keep = [j for j in idx4 if j != i]
        _, r = solve_slsqp(*sub(keep))
        print(f"  −{k:9s} → {r:.4f}  ({r-r4:+.4f})")

    # 図
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ax[0].hist(gains, bins=40, color="#4C72B0")
    ax[0].axvline(0, color="k", ls="--"); ax[0].axvline(gains.mean(), color="crimson",
                                                        label=f"mean {gains.mean():.3f}")
    ax[0].set_xlabel("OOB gain [ft] (負=exp264 追加で改善)"); ax[0].set_ylabel("頻度")
    ax[0].set_title(f"井 out-of-bag bootstrap\nP(改善)={(gains<0).mean():.3f}  n={len(gains)}")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    d = pd.DataFrame(rows)
    ax[1].plot(d.lam, d.gain, "o-", color="crimson")
    ax[1].axhline(0, color="k", ls="--")
    ax[1].set_xlabel("λ (exp264 の誤差倍率)"); ax[1].set_ylabel("blend 利得 [ft]")
    ax[1].set_title("楽観バイアス耐性: 利得が消える λ ≈ 1.71\n(= exp264 が 8.08→13.8 ft まで劣化しても黒字)")
    ax[1].grid(alpha=0.3)
    ax2 = ax[1].twinx(); ax2.plot(d.lam, d.w264, "s--", color="gray", alpha=0.6)
    ax2.set_ylabel("w(exp264)", color="gray")

    lbl = ["full249", "warp_ms", "hmm", "exp264"]
    x = np.arange(4); wdt = 0.38
    ax[2].bar(x - wdt / 2, list(w3) + [0], wdt, label="3arm (exp249)")
    ax[2].bar(x + wdt / 2, w4, wdt, label="4arm (+exp264)")
    ax[2].set_xticks(x); ax[2].set_xticklabels(lbl, rotation=15)
    ax[2].set_ylabel("blend 重み"); ax[2].legend(); ax[2].grid(alpha=0.3, axis="y")
    ax[2].set_title(f"重みの動き: {r3:.4f} → {r4:.4f} ({r4-r3:+.3f})")
    plt.tight_layout(); plt.savefig(EXP_DIR / "exp264_robustness.png", dpi=130); plt.close()

    json.dump({"w3": w3.tolist(), "r3": r3, "w4": w4.tolist(), "r4": r4, "gain": r4 - r3,
               "oob_P_better": float((gains < 0).mean()), "oob_gain_mean": float(gains.mean()),
               "oob_gain_p05": float(np.percentile(gains, 5)),
               "oob_gain_p95": float(np.percentile(gains, 95)),
               "handicap": rows}, open(EXP_DIR / "robustness.json", "w"), indent=1)
    print(f"\nsaved -> {EXP_DIR}/robustness.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
