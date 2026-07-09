"""
exp201 解析: blend_cache.npz を読み、process-noise stiff PF との凸ブレンドを評価する。
(PF 再計算は不要 = キャッシュから重み掃引・相関・bootstrap・作図)

  ../exp008/.venv/bin/python analyze_blend.py

出力:
  - 標準出力: アンカー検算 / stiff-alone / 相関 / 重み掃引(0.65 中心) / bootstrap 有意性
  - blend_weight_sweep.png, decorrelation.png, per_well_delta.png
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_ANCHOR = 10.7248
PERSIST_ANCHOR = 15.9099
BLEND_W = 0.65  # writeup: 0.65 base / 0.35 stiff


def pooled(true, pred):
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def pooled_from_sse(sse, n):
    return float(np.sqrt(sse.sum() / n.sum()))


def per_well_sse(true, pred, bounds):
    return np.array([np.sum((true[bounds[k]:bounds[k+1]] - pred[bounds[k]:bounds[k+1]]) ** 2)
                     for k in range(len(bounds) - 1)])


def main():
    d = np.load(os.path.join(HERE, "blend_cache.npz"), allow_pickle=True)
    true = d["true"]; base = d["base"]; n = d["n"]; bounds = d["bounds"]
    stiff_keys = sorted([float(k.split("_")[1]) for k in d.files if k.startswith("stiff_")])
    nwell = len(n)

    base_pooled = pooled(true, base)
    persist_pooled = pooled_from_sse(d["persist_sse"], n)
    print(f"=== exp201 blend analysis | wells={nwell} pts={len(true)} ===")
    print(f"persist pooled : {persist_pooled:.4f}  (anchor 15.9099, "
          f"Δ={persist_pooled-PERSIST_ANCHOR:+.4f})")
    print(f"base   pooled  : {base_pooled:.4f}  (anchor 10.7248, "
          f"Δ={base_pooled-BASE_ANCHOR:+.4f})")

    err_base = base - true
    base_sse = per_well_sse(true, base, bounds)

    # 重み掃引グリッド
    ws = np.round(np.arange(0.40, 1.001, 0.05), 2)
    results = {}
    print("\npn   stiff-alone   corr   best_w  best_pooled   w=0.65")
    for m in stiff_keys:
        stiff = d[f"stiff_{m}"]
        stiff_alone = pooled(true, stiff)
        err_stiff = stiff - true
        corr = float(np.corrcoef(err_base, err_stiff)[0, 1])
        sweep = np.array([pooled(true, wb * base + (1 - wb) * stiff) for wb in ws])
        bi = int(np.argmin(sweep))
        at65 = pooled(true, BLEND_W * base + (1 - BLEND_W) * stiff)
        results[m] = dict(stiff_alone=stiff_alone, corr=corr, best_w=float(ws[bi]),
                          best_pooled=float(sweep[bi]), at65=at65, sweep=sweep)
        print(f"{m:<4} {stiff_alone:>10.4f} {corr:>7.4f} {ws[bi]:>7.2f} "
              f"{sweep[bi]:>11.4f} {at65:>9.4f}  (Δbase {sweep[bi]-base_pooled:+.4f})")

    # 最良構成を選ぶ (best_pooled 最小)
    best_m = min(results, key=lambda k: results[k]["best_pooled"])
    r = results[best_m]
    print(f"\n>>> 最良 stiff = pn_mult {best_m}: blend w_base={r['best_w']} "
          f"pooled {r['best_pooled']:.4f} vs base {base_pooled:.4f} "
          f"(Δ={r['best_pooled']-base_pooled:+.4f})")

    # bootstrap: base vs best-blend の pooled 差の分布 (well 単位リサンプル)
    stiff_best = d[f"stiff_{best_m}"]
    blend_best = r["best_w"] * base + (1 - r["best_w"]) * stiff_best
    blend_sse = per_well_sse(true, blend_best, bounds)
    rng = np.random.default_rng(0)
    B = 2000
    deltas = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, nwell, nwell)
        nn = n[idx].sum()
        rb = np.sqrt(base_sse[idx].sum() / nn)
        rl = np.sqrt(blend_sse[idx].sum() / nn)
        deltas[b] = rl - rb   # 負 = blend が改善
    p_improve = float(np.mean(deltas < 0))
    print(f"\nbootstrap (B={B}, well 単位): blend−base pooled Δ "
          f"mean={deltas.mean():+.4f} ft, 95%CI=[{np.percentile(deltas,2.5):+.4f}, "
          f"{np.percentile(deltas,97.5):+.4f}], P(改善)={p_improve:.3f}")

    with open(os.path.join(HERE, "analyze_blend.json"), "w") as f:
        json.dump(dict(base_pooled=base_pooled, persist_pooled=persist_pooled,
                       best_m=best_m, best=r | {"sweep": r["sweep"].tolist()},
                       results={str(k): {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                         for kk, vv in v.items()} for k, v in results.items()},
                       boot_mean=float(deltas.mean()), boot_p_improve=p_improve),
                  f, indent=2)

    # === 図1: 重み掃引 ===
    plt.figure(figsize=(8, 5))
    for m in stiff_keys:
        plt.plot(ws, results[m]["sweep"], marker="o", ms=3, label=f"pn_mult={m}")
    plt.axhline(base_pooled, color="k", ls="--", lw=1, label=f"base={base_pooled:.3f}")
    plt.axvline(BLEND_W, color="gray", ls=":", lw=1, label="w=0.65 (writeup)")
    plt.xlabel("ブレンド重み w_base  (1-w_base が stiff PF)")
    plt.ylabel("pooled RMSE (ft, 773井)")
    plt.title("exp201: base×stiff PF 凸ブレンド重み掃引")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "blend_weight_sweep.png"), dpi=120)
    plt.close()

    # === 図2: 相関 vs pn_mult ===
    plt.figure(figsize=(7, 4.5))
    ms = stiff_keys
    corrs = [results[m]["corr"] for m in ms]
    gains = [results[m]["best_pooled"] - base_pooled for m in ms]
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(ms, corrs, "o-", color="tab:blue", label="誤差相関 corr(base,stiff)")
    ax1.set_xlabel("pn_mult (process noise スケール; <1=stiff)")
    ax1.set_ylabel("誤差相関", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ms, gains, "s--", color="tab:red", label="best-blend Δpooled (負=改善)")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_ylabel("Δ pooled RMSE (ft)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_title("exp201: stiff の decorrelation とブレンド利得")
    ax1.grid(alpha=0.3); fig.tight_layout()
    plt.savefig(os.path.join(HERE, "decorrelation.png"), dpi=120)
    plt.close()

    # === 図3: per-well SSE 改善分布 (最良ブレンド) ===
    per_n = n
    d_rmse_well_base = np.sqrt(base_sse / per_n)
    d_rmse_well_blend = np.sqrt(blend_sse / per_n)
    diff = d_rmse_well_blend - d_rmse_well_base
    plt.figure(figsize=(7, 4.5))
    order = np.argsort(base_sse)[::-1]
    plt.scatter(d_rmse_well_base, diff, s=8, alpha=0.5)
    plt.axhline(0, color="k", lw=0.8)
    plt.xlabel("base の per-well RMSE (ft)")
    plt.ylabel("blend − base per-well RMSE (ft, 負=改善)")
    plt.title(f"exp201: 最良ブレンド(pn={best_m}, w={r['best_w']}) の井別効果")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "per_well_delta.png"), dpi=120)
    plt.close()
    print("\n図: blend_weight_sweep.png / decorrelation.png / per_well_delta.png")


if __name__ == "__main__":
    main()
