"""exp264 / STEP 7 — 監査クロスチェックの指摘2件を定量する。

指摘A: **利得がテールに集中している可能性**。CV −0.706 が少数井由来なら public LB(固定52井,
        [[exp236]])には乗らない。exp124(CV8.06→LB8.831)の thin-tail 前科と同じ形かどうか。
指摘B: **λ 掃引は楽観モデルとして不十分**。誤差ベクトルの向きを固定するので、
        「best-epoch 選択が idiosyncratic 成分だけを削った」ケースを表現できない。
        → mode B: exp264 に独立な井別 level ノイズを足す(=選択で消えていた分を戻す)版も測る。

追加: public LB 模擬。全773井で決めた重みを固定し、52 井を無作為抽出したときの利得分布。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
sys.path.insert(0, str(EXP_DIR))
for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
from correlate import load_arms  # noqa: E402
from robustness import per_well_gram, agg, solve_slsqp, gram_rmse  # noqa: E402

ARMS = ["full249", "warp_ms", "hmm", "exp264"]


def main() -> int:
    well, target, arms = load_arms()
    z = np.load(EXP_DIR / "arm264_canonical.npz")
    arms["exp264"] = z["exp264_argmin"].astype(np.float64)
    zw = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    arms["warp_ms"] = (zw["ensemble"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    P = np.stack([arms[k] for k in ARMS], 1)
    G, c, s, n = per_well_gram(P, target, well)
    uniq = np.unique(well)
    W = len(uniq)
    i3, i4 = [0, 1, 2], [0, 1, 2, 3]

    def sub(idx, sel=None, w=None):
        return agg(G[:, idx][:, :, idx], c[:, idx], s, n, sel, w)

    w3, r3 = solve_slsqp(*sub(i3))
    w4, r4 = solve_slsqp(*sub(i4))
    print(f"3arm {r3:.4f}  4arm {r4:.4f}  gain {r4-r3:+.4f}")

    # ── 指摘A: 井別 SSE 削減の集中度 ─────────────────────────────────────────
    def per_well_sse(idx, w):
        Gi = G[:, idx][:, :, idx]
        ci = c[:, idx]
        return np.einsum("i,wij,j->w", w, Gi, w) - 2 * (ci @ w) + s

    sse3 = per_well_sse(i3, w3)
    sse4 = per_well_sse(i4, w4)
    d = sse3 - sse4                      # >0 = exp264 追加で改善
    order = np.argsort(d)[::-1]
    tot = d.sum()
    print("\n=== [指摘A] 利得の井集中度 ===")
    for k in (10, 25, 50, 100):
        print(f"  最も助かった {k:3d} 井({k/W*100:4.1f}%) が SSE 削減の {d[order[:k]].sum()/tot*100:5.1f}%")
    worse = int((d < 0).sum())
    print(f"  exp264 追加で **悪化** する井: {worse} 井 ({worse/W*100:.1f}%)")
    for k in (10, 25, 50):
        keep = np.setdiff1d(np.arange(W), order[:k])
        g3 = gram_rmse(w3, *sub(i3, keep))
        g4 = gram_rmse(w4, *sub(i4, keep))
        print(f"  最も助かった {k:3d} 井を除くと 利得 {g4-g3:+.4f} ft (3arm {g3:.4f} → 4arm {g4:.4f})")

    # ── public LB 模擬: 重み固定で 52 井を無作為抽出 ─────────────────────────
    print("\n=== public LB 模擬 (重みは773井で固定、52井を無作為抽出、5000回) ===")
    rng = np.random.default_rng(0)
    gains52 = []
    for _ in range(5000):
        sel = rng.choice(W, 52, replace=False)
        gains52.append(gram_rmse(w4, *sub(i4, sel)) - gram_rmse(w3, *sub(i3, sel)))
    gains52 = np.array(gains52)
    print(f"  P(52井で改善) = {(gains52<0).mean():.4f}   平均 {gains52.mean():+.4f} ft")
    print(f"  分位: 5% {np.percentile(gains52,5):+.3f} / 50% {np.percentile(gains52,50):+.3f} "
          f"/ 95% {np.percentile(gains52,95):+.3f}")

    # ── 指摘B: mode B ハンディキャップ(独立な井別 level ノイズを追加) ────────
    print("\n=== [指摘B] mode B: exp264 に独立な井別 level ノイズ σ を足す ===")
    _, inv = np.unique(well, return_inverse=True)
    rowsB = []
    for sig in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        gs = []
        for rep in range(5):
            rr = np.random.default_rng(100 + rep)
            off = rr.normal(0, sig, W)[inv]
            Pl = P.copy(); Pl[:, 3] = P[:, 3] + off
            Gl, cl, sl, nl = per_well_gram(Pl, target, well)
            wl, rl = solve_slsqp(*agg(Gl, cl, sl, nl))
            gs.append((rl - r3, rl, wl[3], float(np.sqrt(np.mean((Pl[:, 3] - target) ** 2)))))
        g = np.mean([x[0] for x in gs]); rl = np.mean([x[1] for x in gs])
        wl = np.mean([x[2] for x in gs]); st = np.mean([x[3] for x in gs])
        rowsB.append({"sigma": sig, "exp264_standalone": round(st, 4), "blend4": round(rl, 4),
                      "gain": round(g, 4), "w264": round(wl, 3)})
        print(f"  σ={sig:4.1f} ft  exp264 単体 {st:6.3f}  4arm {rl:.4f}  gain {g:+.4f}  w={wl:.3f}")
    pd.DataFrame(rowsB).to_csv(EXP_DIR / "handicap_modeB.csv", index=False)

    # ── 図 ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    cum = np.cumsum(d[order]) / tot * 100
    ax[0].plot(np.arange(1, W + 1) / W * 100, cum, color="crimson")
    ax[0].axhline(100, color="k", ls=":"); ax[0].axvline(6.5, color="gray", ls="--", label="上位6.5%(50井)")
    ax[0].set_xlim(0, 30); ax[0].set_xlabel("助かった順の井 [%]"); ax[0].set_ylabel("SSE 削減の累積寄与 [%]")
    ax[0].set_title(f"★利得はテール集中\n上位50井(6.5%)で削減の{d[order[:50]].sum()/tot*100:.0f}% / "
                    f"{worse}井({worse/W*100:.0f}%)は悪化")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].hist(gains52, bins=60, color="#4C72B0")
    ax[1].axvline(0, color="k", ls="--"); ax[1].axvline(gains52.mean(), color="crimson",
                                                       label=f"mean {gains52.mean():.3f}")
    ax[1].set_xlabel("52井での利得 [ft]"); ax[1].set_ylabel("頻度")
    ax[1].set_title(f"public LB 模擬(52井, 重み固定)\nP(改善)={(gains52<0).mean():.3f}")
    ax[1].legend(); ax[1].grid(alpha=0.3)

    dh = pd.read_csv(EXP_DIR / "handicap_sweep.csv")
    dB = pd.DataFrame(rowsB)
    ax[2].plot(dh.exp264_standalone, dh.gain, "o-", label="mode A: 誤差 λ 倍")
    ax[2].plot(dB.exp264_standalone, dB.gain, "s-", label="mode B: 井別 level ノイズ追加")
    ax[2].axhline(0, color="k", ls="--")
    ax[2].set_xlabel("ハンディ後の exp264 単体 CV [ft]"); ax[2].set_ylabel("blend 利得 [ft]")
    ax[2].set_title("楽観バイアス耐性の 2 モデル\n(mode B の方が保守的)")
    ax[2].legend(); ax[2].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(EXP_DIR / "exp264_tail.png", dpi=130); plt.close()

    json.dump({"gain": r4 - r3, "n_worse_wells": worse,
               "share_top10": float(d[order[:10]].sum() / tot),
               "share_top25": float(d[order[:25]].sum() / tot),
               "share_top50": float(d[order[:50]].sum() / tot),
               "gain_drop_top50": float(gram_rmse(w4, *sub(i4, np.setdiff1d(np.arange(W), order[:50])))
                                        - gram_rmse(w3, *sub(i3, np.setdiff1d(np.arange(W), order[:50])))),
               "lb52_P_better": float((gains52 < 0).mean()), "lb52_mean": float(gains52.mean()),
               "lb52_p95": float(np.percentile(gains52, 95)),
               "modeB": rowsB}, open(EXP_DIR / "tail_results.json", "w"), indent=1)
    print(f"\nsaved -> {EXP_DIR}/tail_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
