"""exp197 坑道別精度分布: exp195(kNN+κ195) と exp197b(UK+κ195) の per-well 予測精度分布を出し、
public のずれ(train~9.7 → public 10.8-11.1)が何で、private でどうなりそうかを分析。

前提: 両者 κ 完全同一(=[0.812..0.109])。per-well 誤差は drift_vs_shrink_perwell.csv(honest LOO)。
  test: 200坑井, public≈52(26%), private≈148(74%)。persistence は train15.91≒public15.88(gap-0.03)。

分析:
 (1) per-well RMSE 分布(中央/平均/裾)+ 裾集中度(pooled は少数の破滅井に律速→ドローに敏感)。
 (2) 52井(public相当) bootstrap: public LB が train の坑井間ばらつき帯に入るか(=ドロー) or 外れるか(=系統shift)。
 (3) 相補部分集合: public と private は 200test の相補。public が高ドローなら private は低い。
     シナリオA(test~train, drift shift無): full200=train pooled → private = 相補で復元。
     シナリオB(系統shift): full200=public → private≈public。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "drift_vs_shrink_perwell.csv")
LB = {"exp195(kNN)": 10.793, "exp197b(UK)": 11.094}
TRAINP = {}   # train pooled
COLS = {"exp195(kNN)": "sse_kn", "exp197b(UK)": "sse_uk"}
N_PUB, N_PRV, N_TEST = 52, 148, 200
rng = np.random.RandomState(0)
n = D.n.to_numpy()


def pooled(sse, mask_or_idx):
    return float(np.sqrt(sse[mask_or_idx].sum() / n[mask_or_idx].sum()))


def main():
    print("=" * 74)
    print("坑道別 RMSE 分布(train honest LOO, 両者 κ195 同一)")
    print("=" * 74)
    perwell = {}
    for name, col in COLS.items():
        sse = D[col].to_numpy()
        rw = np.sqrt(sse / n)                      # per-well RMSE
        perwell[name] = (sse, rw)
        TRAINP[name] = pooled(sse, np.arange(len(D)))
        q = np.percentile(rw, [50, 75, 90, 95, 99])
        # 裾集中: worst k% の坑井が pooled SSE の何%か
        order = np.argsort(sse)[::-1]
        share5 = sse[order[:int(0.05 * len(D))]].sum() / sse.sum()
        share10 = sse[order[:int(0.10 * len(D))]].sum() / sse.sum()
        print(f"\n{name}: pooled(train)={TRAINP[name]:.3f}  LB(public)={LB[name]:.3f}  gap=+{LB[name]-TRAINP[name]:.3f}")
        print(f"  per-well RMSE  median={q[0]:.2f} p75={q[1]:.2f} p90={q[2]:.2f} p95={q[3]:.2f} p99={q[4]:.2f} "
              f"max={rw.max():.1f}")
        print(f"  裾集中: worst5%坑井={share5*100:.0f}% / worst10%坑井={share10*100:.0f}% の pooled SSE を占有")

    # (2) 52井 bootstrap: public LB は train のばらつき帯に入るか
    print("\n" + "=" * 74)
    print("public相当(52井) bootstrap pooled RMSE 分布  … public LB がこの帯に入れば『ドロー』")
    print("=" * 74)
    boot = {}
    for name, col in COLS.items():
        sse = D[col].to_numpy()
        vals = np.array([pooled(sse, rng.choice(len(D), N_PUB, replace=True)) for _ in range(8000)])
        boot[name] = vals
        pct = np.percentile(vals, [2.5, 50, 97.5])
        pge = np.mean(vals >= LB[name])
        print(f"  {name}: 52井 pooled [2.5%,50%,97.5%]=[{pct[0]:.2f},{pct[1]:.2f},{pct[2]:.2f}]  "
              f"P(≥public LB {LB[name]})={pge:.3f}")
        print(f"     → public {LB[name]:.2f} は train52井帯[{pct[0]:.1f},{pct[2]:.1f}]の "
              f"{'内=ドローで説明可' if pct[0] <= LB[name] <= pct[2] else '外=系統shift'}")

    # (3) 相補部分集合で private を推定
    print("\n" + "=" * 74)
    print("private(148井) 見込み  … public と private は 200test の相補集合")
    print("=" * 74)
    print(f"  {'method':14s} {'A:test~train':>16s} {'B:系統shift':>14s}   実務レンジ")
    for name in COLS:
        pub = LB[name]
        # シナリオA: full200 = train pooled → private = 相補で復元
        full_sse_A = N_TEST * TRAINP[name] ** 2
        priv_sse_A = full_sse_A - N_PUB * pub ** 2
        privA = float(np.sqrt(priv_sse_A / N_PRV)) if priv_sse_A > 0 else float("nan")
        privB = pub                     # シナリオB: 系統shift → private≈public
        lo, hi = sorted([privA, privB])
        print(f"  {name:14s} {privA:>16.2f} {privB:>14.2f}   ~{lo:.1f}–{hi:.1f}")
    print("\n  ※A=public高ドローは private低で相殺(test~train前提)。B=test全体が系統的に難(shift)。")
    print("  ※persistence は public15.88≒train15.91(gap-0.03)=level/offsetに系統shift無→A寄り")
    _plot(perwell, boot)
    print("\n[done]")


def _plot(perwell, boot):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    cols = {"exp195(kNN)": "#4c78a8", "exp197b(UK)": "#e45756"}
    for name, (sse, rw) in perwell.items():
        ax[0].hist(np.clip(rw, 0, 40), bins=60, alpha=0.55, color=cols[name],
                   label=f"{name} (median {np.median(rw):.1f})")
    ax[0].set_title("坑道別 RMSE 分布(train honest LOO)\n重い裾=pooled はドローに敏感")
    ax[0].set_xlabel("per-well RMSE (ft)"); ax[0].set_ylabel("坑井数"); ax[0].legend()
    for name, vals in boot.items():
        ax[1].hist(vals, bins=60, alpha=0.55, color=cols[name], label=f"{name} 52井 bootstrap")
        ax[1].axvline(LB[name], color=cols[name], lw=2, ls="--", label=f"{name} public LB {LB[name]}")
    ax[1].axvline(TRAINP["exp195(kNN)"], color="k", lw=1, alpha=0.6, label="train pooled ~9.7")
    ax[1].set_title("52井(public相当) bootstrap pooled RMSE\npublic LB が帯内なら『ドロー』")
    ax[1].set_xlabel("52井 pooled RMSE (ft)"); ax[1].set_ylabel("頻度"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(HERE / "fig_perwell_dist.png", dpi=120)
    print(f"[plot] {HERE / 'fig_perwell_dist.png'}")


if __name__ == "__main__":
    main()
