"""
exp163 解析: 粒子数曲線 / seed 収束曲線 + 誤差棒 + 重テール(worst-5%)の挙動。
部分結果でも動く(存在する npz だけ読む)。

  python analyze.py
出力: fig_particles.png, fig_seeds.png, analyze_summary.json (+ 標準出力に表)
"""
import os, sys, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENT = 12345


def load(np_, S):
    fn = os.path.join(HERE, f"eval_npN{np_}_S{S}_e{ENT}.npz")
    if not os.path.exists(fn):
        return None
    return np.load(fn, allow_pickle=True)


def pooled(sse_col, n):
    return float(np.sqrt(sse_col.sum() / n.sum()))


def per_well_rmse(sse_col, n):
    return np.sqrt(sse_col / n)


def tail_frac(sse_col, q=0.95):
    """上位(1-q)=worst-5% の well が全 SSE に占める割合。"""
    s = np.sort(sse_col)[::-1]
    k = max(1, int(round(len(s) * (1 - q))))
    return float(s[:k].sum() / s.sum())


def prefix_col(d, k):
    cfg_k, cfg_t = d["cfg_k"], d["cfg_t"]
    w = np.where((cfg_k == k) & (cfg_t == 0))[0]
    return int(w[0]) if len(w) else None


def boot_cols(d, k):
    cfg_k, cfg_t = d["cfg_k"], d["cfg_t"]
    return np.where((cfg_k == k) & (cfg_t == 1))[0]


def main():
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = {"particle_curve": [], "seed_curve": [], "sanity": []}

    # ---------- 粒子曲線 (S=128 prefix, paired entropy) ----------
    Ns = [125, 250, 500, 1000, 2000]
    pc = []
    for npart in Ns:
        d = load(npart, 128)
        if d is None:
            continue
        n = d["n"]; sse = d["sse"]
        col = prefix_col(d, 128)
        if col is None:
            continue
        p = pooled(sse[:, col], n)
        pw = per_well_rmse(sse[:, col], n)
        tf = tail_frac(sse[:, col])
        per = pooled(d["per_sse"], n)
        pc.append((npart, p, float(np.median(pw)), tf, per))
        out["particle_curve"].append(dict(N=npart, pooled=p, median_well=float(np.median(pw)),
                                           worst5pct_frac=tf, persist=per, wells=int(len(n))))
        out["sanity"].append(dict(run=f"N{npart}_S128", persist=per))

    # ---------- seed 収束曲線 (N=500, S=512) ----------
    ds = load(500, 512)
    sc = []
    if ds is not None:
        n = ds["n"]
        for k in [16, 32, 64, 128, 256, 512]:
            pcol = prefix_col(ds, k)
            if pcol is None:
                continue
            p_pref = pooled(ds["sse"][:, pcol], n)
            bcols = boot_cols(ds, k)
            if len(bcols):
                bp = np.array([pooled(ds["sse"][:, c], n) for c in bcols])
                bmean, bstd = float(bp.mean()), float(bp.std())
            else:
                bmean, bstd = p_pref, 0.0
            tf = tail_frac(ds["sse"][:, pcol])
            sc.append((k, p_pref, bmean, bstd, tf))
            out["seed_curve"].append(dict(k=k, prefix_pooled=p_pref, boot_mean=bmean,
                                          boot_std=bstd, worst5pct_frac=tf))
        out["sanity"].append(dict(run="N500_S512", persist=pooled(ds["per_sse"], n)))

    # ---------- print 表 ----------
    print("== 粒子数曲線 (S=128, paired e=12345) ==")
    print(f"{'N':>6} {'pooled':>8} {'median_well':>12} {'worst5%frac':>12} {'persist':>8}")
    for npart, p, med, tf, per in pc:
        print(f"{npart:6d} {p:8.4f} {med:12.4f} {tf:12.3f} {per:8.4f}")
    if len(pc) >= 2:
        base = [x for x in pc if x[0] == 500]
        if base:
            b = base[0][1]
            print("  Δ vs N=500:", {x[0]: round(x[1] - b, 4) for x in pc})

    print("\n== seed 収束曲線 (N=500, S=512) ==")
    print(f"{'k':>6} {'pref_pool':>10} {'boot_mean':>10} {'boot_std':>9} {'worst5%frac':>12}")
    for k, pp, bm, bs, tf in sc:
        print(f"{k:6d} {pp:10.4f} {bm:10.4f} {bs:9.4f} {tf:12.3f}")

    print("\n== 集計健全性 (persist, =15.9099 なら公式773CV と同一) ==")
    for s in out["sanity"]:
        print(f"  {s['run']:>12}: {s['persist']:.4f}")

    # ---------- plots ----------
    if pc:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        xs = [x[0] for x in pc]; ys = [x[1] for x in pc]
        ax[0].plot(xs, ys, "o-", color="C0")
        ax[0].set_xscale("log", base=2); ax[0].set_xlabel("粒子数 N (log2)")
        ax[0].set_ylabel("pooled RMSE (773, honest)")
        ax[0].set_title("粒子数 vs スコア (S=128, paired)")
        ax[0].grid(alpha=.3)
        for x, y in zip(xs, ys):
            ax[0].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), fontsize=8, ha="center")
        ax[1].plot(xs, [x[2] for x in pc], "s-", color="C1", label="井別 median RMSE")
        ax[1].set_xscale("log", base=2); ax[1].set_xlabel("粒子数 N (log2)")
        ax[1].set_ylabel("井別 median RMSE", color="C1")
        ax2 = ax[1].twinx()
        ax2.plot(xs, [x[3] for x in pc], "^--", color="C3", label="worst-5% SSE割合")
        ax2.set_ylabel("worst-5% が占める SSE割合", color="C3")
        ax[1].set_title("粒子数 vs 井別median / 重テール")
        ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_particles.png"), dpi=120)
        print("\nsaved fig_particles.png")

    if sc:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ks = [x[0] for x in sc]
        ax[0].errorbar(ks, [x[2] for x in sc], yerr=[x[3] for x in sc], fmt="o-",
                       capsize=4, color="C0", label="bootstrap mean±std")
        ax[0].plot(ks, [x[1] for x in sc], "x--", color="C2", label="prefix (先頭k)")
        ax[0].set_xscale("log", base=2); ax[0].set_xlabel("seed 数 k (log2)")
        ax[0].set_ylabel("pooled RMSE (773, honest)")
        ax[0].set_title("seed 数 vs スコア (N=500)")
        ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(ks, [x[3] for x in sc], "s-", color="C3")
        ax[1].set_xscale("log", base=2); ax[1].set_xlabel("seed 数 k (log2)")
        ax[1].set_ylabel("seed-draw 分散 (pooled std)")
        ax[1].set_title("seed 数 vs アンサンブル分散(=安定性)")
        ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_seeds.png"), dpi=120)
        print("saved fig_seeds.png")

    with open(os.path.join(HERE, "analyze_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved analyze_summary.json")


if __name__ == "__main__":
    main()
