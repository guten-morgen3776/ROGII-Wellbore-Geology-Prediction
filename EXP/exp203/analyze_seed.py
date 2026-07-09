"""
exp203 解析: exp201(同seed stiff) と exp203(別seed stiff / 純seed対照) を突き合わせ、
「seed decorrelation を追加すると corr が下がり blend 利得が伸びるか」を判定する。

  ../exp008/.venv/bin/python analyze_seed.py

比較する 2-way ブレンド(全て base=exp201 の pn1.0/seed12345 と混ぜる):
  A. stiff_sameseed  : pn0.7 seed12345   (exp201, process-noise decorr のみ)     [基準]
  B. stiff_s777      : pn0.7 seed777      (process-noise + seed decorr)  ★本命
  C. stiff_s2024     : pn0.7 seed2024     (同上, 別seed 安定性)
  D. base_s777       : pn1.0 seed777      (対照: 純 seed decorr のみ, dynamics 不変)
さらに E. 3-way: base + 0.5*(stiff_sameseed+stiff_s777) 平均を stiff として(seed 平均で
stiff の MC 分散も削減)利得が伸びるかも見る。
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
EXP201 = os.path.join(HERE, "..", "exp201", "blend_cache.npz")
BASE_ANCHOR = 10.7248
PERSIST_ANCHOR = 15.9099


def pooled(true, pred):
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def per_well_sse(true, pred, bounds):
    return np.array([np.sum((true[bounds[k]:bounds[k+1]] - pred[bounds[k]:bounds[k+1]]) ** 2)
                     for k in range(len(bounds) - 1)])


def best_blend(true, base, partner, ws):
    sweep = np.array([pooled(true, wb * base + (1 - wb) * partner) for wb in ws])
    bi = int(np.argmin(sweep))
    at65 = pooled(true, 0.65 * base + 0.35 * partner)
    return float(ws[bi]), float(sweep[bi]), at65, sweep


def main():
    d1 = np.load(EXP201, allow_pickle=True)
    d3 = np.load(os.path.join(HERE, "seed_cache.npz"), allow_pickle=True)
    # well 整列の検証
    assert np.array_equal(d1["wid"], d3["wid"]), "well 順が exp201 と不一致!"
    true = d1["true"]; base = d1["base"]; n = d1["n"]; bounds = d1["bounds"]
    stiff_same = d1["stiff_0.7"]           # pn0.7 seed12345
    stiff_777 = d3["stiff07_s777"]         # pn0.7 seed777
    stiff_2024 = d3["stiff07_s2024"]       # pn0.7 seed2024
    base_777 = d3["base_s777"]             # pn1.0 seed777

    base_pooled = pooled(true, base)
    persist_pooled = float(np.sqrt(d1["persist_sse"].sum() / n.sum()))
    err_base = base - true
    print(f"=== exp203 seed-decorrelation analysis | wells={len(n)} ===")
    print(f"persist pooled : {persist_pooled:.4f} (anchor 15.9099)")
    print(f"base   pooled  : {base_pooled:.4f} (anchor 10.7248)")
    print(f"base@777 pooled: {pooled(true, base_777):.4f} (純seed対照の相手単体)")
    print(f"stiff pn0.7 単体: same={pooled(true, stiff_same):.4f} "
          f"s777={pooled(true, stiff_777):.4f} s2024={pooled(true, stiff_2024):.4f}")

    ws = np.round(np.arange(0.40, 1.001, 0.05), 2)
    partners = {
        "A. stiff_same (exp201, PN decorr)":  stiff_same,
        "B. stiff_s777 (PN+seed decorr)":      stiff_777,
        "C. stiff_s2024 (PN+seed, 別seed)":    stiff_2024,
        "D. base_s777 (純seed decorr 対照)":   base_777,
        "E. stiff seed平均(same+s777)/2":      0.5 * (stiff_same + stiff_777),
    }
    print(f"\n{'構成':<34} {'corr':>7} {'best_w':>7} {'best_pooled':>12} {'Δbase':>8} {'w=0.65':>8}")
    res = {}
    for name, partner in partners.items():
        corr = float(np.corrcoef(err_base, partner - true)[0, 1])
        bw, bp, at65, sweep = best_blend(true, base, partner, ws)
        res[name] = dict(corr=corr, best_w=bw, best_pooled=bp, at65=at65,
                         dbase=bp - base_pooled, sweep=sweep, partner=partner)
        print(f"{name:<34} {corr:>7.4f} {bw:>7.2f} {bp:>12.4f} {bp-base_pooled:>+8.4f} {at65:>8.4f}")

    # bootstrap: A(exp201 同seed) vs B(別seed) の利得差が有意か
    A = res["A. stiff_same (exp201, PN decorr)"]
    B = res["B. stiff_s777 (PN+seed decorr)"]
    blendA = A["best_w"] * base + (1 - A["best_w"]) * A["partner"]
    blendB = B["best_w"] * base + (1 - B["best_w"]) * B["partner"]
    sseA = per_well_sse(true, blendA, bounds)
    sseB = per_well_sse(true, blendB, bounds)
    rng = np.random.default_rng(0)
    Bn = 2000
    dAB = np.empty(Bn)   # B_pooled - A_pooled (負 = 別seed が同seed より良い)
    for b in range(Bn):
        idx = rng.integers(0, len(n), len(n)); nn = n[idx].sum()
        dAB[b] = np.sqrt(sseB[idx].sum() / nn) - np.sqrt(sseA[idx].sum() / nn)
    print(f"\nbootstrap A(同seed) vs B(別seed): B−A pooled Δ mean={dAB.mean():+.4f} "
          f"95%CI=[{np.percentile(dAB,2.5):+.4f},{np.percentile(dAB,97.5):+.4f}] "
          f"P(別seedが良)={np.mean(dAB<0):.3f}")

    with open(os.path.join(HERE, "analyze_seed.json"), "w") as f:
        json.dump({k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                       for kk, vv in v.items() if kk not in ("sweep", "partner")}
                   for k, v in res.items()} | {"base_pooled": base_pooled,
                   "boot_BmA_mean": float(dAB.mean()), "boot_p_B_better": float(np.mean(dAB < 0))},
                  f, indent=2)

    # === 図1: 重み掃引比較 ===
    plt.figure(figsize=(8.5, 5.2))
    for name, r in res.items():
        plt.plot(ws, r["sweep"], marker="o", ms=3, label=name)
    plt.axhline(base_pooled, color="k", ls="--", lw=1, label=f"base={base_pooled:.3f}")
    plt.axvline(0.65, color="gray", ls=":", lw=1)
    plt.xlabel("ブレンド重み w_base"); plt.ylabel("pooled RMSE (ft, 773井)")
    plt.title("exp203: seed decorrelation 追加で blend 利得は伸びるか")
    plt.legend(fontsize=7.5); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "seed_blend_sweep.png"), dpi=120); plt.close()

    # === 図2: corr vs 利得 の散布(各構成) ===
    plt.figure(figsize=(7, 4.8))
    for name, r in res.items():
        plt.scatter(r["corr"], r["dbase"], s=60)
        plt.annotate(name.split(".")[0], (r["corr"], r["dbase"]), fontsize=8,
                     xytext=(4, 4), textcoords="offset points")
    plt.axhline(0, color="gray", lw=0.8)
    plt.xlabel("誤差相関 corr(base, 相手)"); plt.ylabel("best-blend Δpooled (ft, 負=改善)")
    plt.title("exp203: decorrelation(corr↓) と blend 利得の関係")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "corr_vs_gain.png"), dpi=120); plt.close()
    print("\n図: seed_blend_sweep.png / corr_vs_gain.png")


if __name__ == "__main__":
    main()
