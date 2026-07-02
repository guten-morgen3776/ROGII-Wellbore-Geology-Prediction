"""exp173 Plan A 解析: 一律事前 & seed_disagree ゲート事前を 773 honest で評価。
   帯別dSSE / 易井no-harm / ゲートτスイープ / 52井bootstrap / 図。
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    from matplotlib import rcParams
    rcParams["font.family"] = "Hiragino Sans"; rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = [("A", 0, 2), ("B", 2, 4), ("C", 4, 7), ("D", 7, 12), ("E", 12, 25), ("F", 25, 1e9)]


def band_of(r):
    for nm, lo, hi in BANDS:
        if lo <= r < hi:
            return nm
    return "F"


def pooled(sse, n):
    return float(np.sqrt(np.asarray(sse).sum() / np.asarray(n).sum()))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "773"
    df = pd.read_csv(os.path.join(HERE, f"prior{tag}.csv"))
    n = df["n"].values.astype(float)
    df["base_rmse"] = np.sqrt(df["base_sse"] / n)
    df["band"] = df["base_rmse"].map(band_of)
    settings = [c[:-4] for c in df.columns if c.endswith("_sse") and c != "base_sse"]

    print(f"wells={len(df)}  persistence={pooled(df.per_sse,n):.4f}  base={pooled(df.base_sse,n):.4f}")
    easy = df["base_rmse"] < 4.0   # A+B = 易井(no-harm 対象)
    tot = df["base_sse"].sum()

    # ---- 一律事前 ----
    print("\n=== 一律事前(uniform) ===")
    uni = {}
    for s in settings:
        v = df[s + "_sse"].values
        d_easy = float(v[easy].sum() - df.base_sse[easy].sum())
        uni[s] = pooled(v, n)
        print(f"{s:>9}: pooled {pooled(v,n):.4f} (Δ{pooled(v,n)-pooled(df.base_sse,n):+.4f}) "
              f"easy_dSSE {d_easy:+.0f} #worse {int((v>df.base_sse+1e-6).sum())}")

    # ---- ゲート仮説の実証(監査CONCERN#2): 一律事前で救済される井は高seed_disagreeか? ----
    print("\n=== ゲート仮説の実証(監査#2: rescue井は高disagreeか, exp171=確信drift懸念) ===")
    sd = df["seed_disagree"].values
    base_pool = pooled(df.base_sse, n)
    ub = settings[0]  # 最攻め設定で benefit を測る
    benefit = df.base_sse.values - df[ub + "_sse"].values   # +=事前が改善
    w_ben = np.clip(benefit, 0, None)
    GATES = {"seed_disagree": df["seed_disagree"].values}
    if "base_exc" in df.columns:
        GATES["base_exc"] = df["base_exc"].values
    for gname, gsig in GATES.items():
        gp = pd.Series(gsig).rank(pct=True).values
        wm = float((gp * w_ben).sum() / w_ben.sum()) if w_ben.sum() > 0 else float("nan")
        print(f"  救済SSE量で重み付けした {gname} 分位平均 = {wm:.2f}  "
              f"(>0.5=ゲート有効 / <0.5=確信drift尾を取り逃す)")

    # ---- ゲート事前: 2信号(seed_disagree, base_exc)を評価。運用点3種 ----
    print("\n=== ゲート事前(signal>=τ で prior, 未満は base) ===")
    best = None
    gate_curves = {}
    for gname, gsig in GATES.items():
        for s in settings:
            v = df[s + "_sse"].values
            curve = []
            for q in np.linspace(0.30, 0.995, 50):
                tau = np.quantile(gsig, q)
                use = gsig >= tau
                g = np.where(use, v, df.base_sse.values)
                d_easy = float(g[easy].sum() - df.base_sse[easy].sum())
                curve.append((q, tau, pooled(g, n), d_easy, int(use.sum())))
            gate_curves[(gname, s)] = curve
            feas = [x for x in curve if x[3] <= 1.0]            # (1) no-harm境界
            nh = min(feas, key=lambda x: x[2]) if feas else min(curve, key=lambda x: x[2])
            fq = min(curve, key=lambda x: abs(x[0] - 0.85))    # (2) 固定q0.85
            mp = min(curve, key=lambda x: x[2])                # (3) min-pooled=上限
            print(f"[{gname}|{s}] base {base_pool:.4f}")
            print(f"    (1)no-harm境界 q={nh[0]:.3f}: {nh[2]:.4f} Δ{nh[2]-base_pool:+.4f} easy{nh[3]:+.0f} gated{nh[4]}")
            print(f"    (2)固定q0.85   : {fq[2]:.4f} Δ{fq[2]-base_pool:+.4f} easy{fq[3]:+.0f} gated{fq[4]}")
            print(f"    (3)min-pooled上限: {mp[2]:.4f} Δ{mp[2]-base_pool:+.4f} easy{mp[3]:+.0f} gated{mp[4]}")
            g = np.where(gsig >= nh[1], v, df.base_sse.values)  # headline=no-harm境界
            if best is None or nh[2] < best[1]:
                best = (f"{gname}|{s}", nh[2], nh[1], g, gname, s)

    bs, bpool, btau, bg = best[0], best[1], best[2], best[3]
    print(f"\n★headline gated(no-harm境界) = {bs} @ τ={btau:.3f} : pooled {bpool:.4f} "
          f"(base {base_pool:.4f}, Δ{bpool-base_pool:+.4f})  ※min-pooledは上限、LBが裁定")

    # ---- 帯別dSSE(best gated) ----
    print("\n=== 帯別 dSSE (best gated vs base) ===")
    df["gated_sse"] = bg
    for nm, lo, hi in BANDS:
        b = df[df.band == nm]
        if len(b) == 0:
            continue
        dsse = b["gated_sse"].sum() - b["base_sse"].sum()
        print(f"  {nm}: wells {len(b):>3} baseSSE% {b.base_sse.sum()/tot*100:4.1f} "
              f"dSSE {dsse:+.0f} (base pooled {pooled(b.base_sse,b.n):5.2f} → {pooled(b.gated_sse,b.n):5.2f})")

    # ---- 実救済 vs 天井(監査NOTE: 40.5%は必要条件の天井) ----
    ub = settings[0]
    ceil = float(np.clip(df.base_sse.values - df[ub + "_sse"].values, 0, None).sum())  # 一律で改善した総量
    realized = float(np.clip(df.base_sse.values - bg, 0, None).sum())
    print(f"\n実救済(headline gated が改善した総SSE)={realized:.0f} / 一律{ub}が改善する総SSE={ceil:.0f} "
          f"({realized/ceil*100 if ceil>0 else 0:.0f}%) / base総SSE={df.base_sse.sum():.0f}")

    # ---- 52井 bootstrap P(改善) [固定τ=headline: 分散はやや過小(監査#3)] ----
    rng = np.random.default_rng(0)
    dwell = (df["gated_sse"].values - df["base_sse"].values)
    B = 20000
    idx = rng.integers(0, len(df), (B, 52))
    d_pool = (dwell[idx].sum(1))  # pooled SSE 差の符号 = 改善判定(sqrt単調)
    p_impr = float((d_pool < 0).mean())
    print(f"52井bootstrap(固定τ): P(gated improves pooled SSE)={p_impr:.3f} "
          f"(監査#3: τ選択込みでないので分散は過小評価)")

    # ---- 図 ----
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    # (1) 帯別 dSSE
    bands = [nm for nm, _, _ in BANDS]
    dss = [df[df.band == nm]["gated_sse"].sum() - df[df.band == nm]["base_sse"].sum() for nm in bands]
    cols = ["#6aa84f" if d < 0 else "#cc4125" for d in dss]
    ax[0, 0].bar(bands, dss, color=cols)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[0, 0].set_title(f"帯別 dSSE (best gated {bs}, 負=改善)")
    ax[0, 0].set_ylabel("Σ(gated_sse − base_sse)")
    # (2) 勝者ゲート信号 vs base_rmse, colored by prior効果(最攻め設定)
    gname_win, set_win = best[4], best[5]
    gsig_win = GATES[gname_win]
    v = df[ub + "_sse"].values
    eff = np.sign(v - df.base_sse.values) * np.log1p(np.abs(v - df.base_sse.values))
    sc = ax[0, 1].scatter(gsig_win, df["base_rmse"], c=eff, cmap="RdBu_r",
                          s=14, vmin=-np.abs(eff).max(), vmax=np.abs(eff).max())
    ax[0, 1].axvline(btau, color="k", ls="--", lw=1, label=f"gate τ={btau:.2f}")
    ax[0, 1].set_xlabel(f"{gname_win} (legal ゲート信号)"); ax[0, 1].set_ylabel("base PF rmse")
    ax[0, 1].set_title(f"ゲート信号 × 難易度(色=一律{ub}効果 青改善/赤悪化)"); ax[0, 1].legend()
    plt.colorbar(sc, ax=ax[0, 1], label="signed log|dSSE|")
    # (3) gate τ スイープ(両信号 × 設定)
    for (gn, s), curve in gate_curves.items():
        c = np.array([(x[0], x[2]) for x in curve])
        ax[1, 0].plot(c[:, 0], c[:, 1], marker="o", ms=2, lw=1, label=f"{gn}|{s}")
    ax[1, 0].axhline(pooled(df.base_sse, n), color="k", ls=":", label="base")
    ax[1, 0].set_xlabel("gate 分位 q"); ax[1, 0].set_ylabel("gated pooled RMSE")
    ax[1, 0].set_title("ゲートτスイープ(2信号×3設定)"); ax[1, 0].legend(fontsize=6)
    # (4) per-well dSSE waterfall (一律 ub: 救済/害の二極を可視化)
    du = np.sort(df[ub + "_sse"].values - df.base_sse.values)
    ax[1, 1].bar(range(len(du)), du, color=["#6aa84f" if x < 0 else "#cc4125" for x in du])
    ax[1, 1].set_title(f"per-well dSSE 分布 (一律 {ub}): 救済(緑)と害(赤)が拮抗→net悪化")
    ax[1, 1].set_xlabel("well(dSSE昇順)"); ax[1, 1].set_ylabel(f"{ub}_sse − base_sse")
    ax[1, 1].set_yscale("symlog")
    nimp = int((du < 0).sum()); nharm = int((du > 0).sum())
    ax[1, 1].text(0.05, 0.95, f"改善 {nimp}井 / 悪化 {nharm}井\nnet {du.sum():+.0f} SSE",
                  transform=ax[1, 1].transAxes, va="top", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "fig_exp173_planA.png"), dpi=120, bbox_inches="tight")
    print("\nwrote fig_exp173_planA.png")


if __name__ == "__main__":
    main()
