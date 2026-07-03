"""exp176 refined31 A/B 分析: control(旧likpf) vs treatment(exp160-likpf), 31ch/5段。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
P = {"treatment (exp160-likpf)": HERE/"retrain"/"r31_pf160"/"oof.csv",
     "control (旧likpf)": HERE/"retrain"/"r31_ctrl"/"oof.csv"}
EXP137_R31 = 9.3045


def load(p):
    d = pd.read_csv(p); d["err"] = d["pred_tvt"]-d["true_tvt"]; return d
def pooled(d): return float(np.sqrt(np.mean(d["err"].values**2)))
def pw_rmse(d): return d.groupby("wid")["err"].apply(lambda s: np.sqrt(np.mean(s.values**2)))
def pw_sse_n(d):
    g = d.groupby("wid")["err"]; return g.apply(lambda s: float(np.sum(s.values**2))), g.size()


def main():
    dfs = {k: load(p) for k, p in P.items() if p.exists()}
    res = {k: pooled(v) for k, v in dfs.items()}
    for k, v in res.items(): print(f"  {k:26s} CV={v:.4f}")
    kt, kc = "treatment (exp160-likpf)", "control (旧likpf)"
    a = dfs[kt].sort_values(["wid","idx"]).reset_index(drop=True)
    b = dfs[kc].sort_values(["wid","idx"]).reset_index(drop=True)
    d_pooled = res[kt]-res[kc]
    print(f"\nΔCV(pooled) = {d_pooled:+.4f} ft")
    rt, rc = pw_rmse(a), pw_rmse(b); common = rt.index.intersection(rc.index)
    dwell = (rt[common]-rc[common]).values; nb = int((dwell<0).sum()); nt = len(dwell)
    from scipy import stats
    print(f"per-well: {nb}/{nt}井 exp160良化 ({100*nb/nt:.1f}%) sign-p={stats.binomtest(nb,nt,0.5).pvalue:.3f} medianΔ={np.median(dwell):+.4f}")
    st, nn2 = pw_sse_n(a); sc, _ = pw_sse_n(b)
    wids = np.array(common); s_t = st[common].values; s_c = sc[common].values; nn = nn2[common].values
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        ix = rng.integers(0, len(wids), len(wids))
        boot.append(np.sqrt(s_t[ix].sum()/nn[ix].sum())-np.sqrt(s_c[ix].sum()/nn[ix].sum()))
    boot = np.array(boot); lo, hi = np.percentile(boot, [2.5, 97.5]); pbet = float((boot<0).mean())
    print(f"well-bootstrap ΔCV 95%CI=[{lo:+.4f},{hi:+.4f}] P(exp160<旧)={pbet:.3f}")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt, japanize_matplotlib  # noqa
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
        ax = axs[0]; cvs = [res[kc], res[kt]]
        ax.bar([0,1], cvs, color=["#c7c7c7","#2c7fb8"])
        for i,v in enumerate(cvs): ax.text(i, v+0.003, f"{v:.4f}", ha="center")
        ax.axhline(EXP137_R31, color="gray", ls=":"); ax.text(0.5, EXP137_R31+0.006, f"exp137 refined31 6段={EXP137_R31}", ha="center", fontsize=8, color="gray")
        ax.set_xticks([0,1]); ax.set_xticklabels(["control\n(旧likpf)","treatment\n(exp160-likpf)"])
        ax.set_ylim(min(cvs)-0.06, EXP137_R31+0.08); ax.set_ylabel("honest CV (ft)"); ax.set_title("refined31(31ch) likpf-swap A/B")
        ax = axs[1]; mx = float(np.percentile(np.r_[rc[common].values, rt[common].values], 99))
        ax.scatter(rc[common].values, rt[common].values, s=6, alpha=0.35, color="#2c7fb8"); ax.plot([0,mx],[0,mx],"k--",lw=1)
        ax.set_xlim(0,mx); ax.set_ylim(0,mx); ax.set_xlabel("control(旧likpf) RMSE"); ax.set_ylabel("treatment(exp160) RMSE")
        ax.set_title(f"per-well  {nb}/{nt}井良化 medianΔ={np.median(dwell):+.3f}")
        ax = axs[2]; ax.hist(boot, bins=50, color="#7fcdbb", edgecolor="none"); ax.axvline(0, color="k")
        ax.axvline(d_pooled, color="#d95f02", lw=2, label=f"実測ΔCV={d_pooled:+.4f}"); ax.axvline(lo, color="gray", ls="--"); ax.axvline(hi, color="gray", ls="--")
        ax.set_xlabel("bootstrap ΔCV (exp160−旧)"); ax.set_title(f"95%CI[{lo:+.3f},{hi:+.3f}] P(良化)={pbet:.2f}"); ax.legend(fontsize=9)
        plt.tight_layout(); fig.savefig(HERE/"fig_exp176_r31.png", dpi=130); print(f"[fig] saved fig_exp176_r31.png")
    except Exception as e:
        print("[fig] skip:", e)
    json.dump({**res, "delta": d_pooled, "ci": [float(lo), float(hi)], "p_better": pbet}, open(HERE/"analyze_r31_summary.json","w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
