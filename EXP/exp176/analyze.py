"""
exp176 分析(修正版): 61ch(exp137 base56 + PF診断5本, UK系除去) の
control(旧PF) vs treatment(exp160正準PF) クリーンPF-swap A/B。
- pooled honest CV, between/within
- 同一分割 paired per-well delta, sign test, well-bootstrap 95%CI, thin-tail(worst5%除外)
- 図 fig_exp176.png
Run: EXP/exp008/.venv/bin/python EXP/exp176/analyze.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PATHS = {
    "treatment (exp160-PF)": HERE / "retrain" / "pf160_61" / "oof.csv",
    "control (旧PF)":        HERE / "retrain" / "ctrl_61" / "oof.csv",
}
EXP137_FULL56 = 9.4695  # 参照: 6段/56ch/旧PF/UK無


def load(p):
    df = pd.read_csv(p); df["err"] = df["pred_tvt"] - df["true_tvt"]; return df


def pooled(df): return float(np.sqrt(np.mean(df["err"].values ** 2)))


def decomp(df):
    e = df["err"].values; g = df["wid"].values
    o = np.argsort(g, kind="stable"); e = e[o]; g = g[o]
    _, idx, cnt = np.unique(g, return_index=True, return_counts=True)
    N = len(e); mw = np.zeros(N); bmean = []
    for i0, c in zip(idx, cnt):
        m = e[i0:i0 + c].mean(); mw[i0:i0 + c] = m; bmean.append((m, c))
    between = np.sqrt(sum(m * m * c for m, c in bmean) / N)
    within = np.sqrt(np.mean((e - mw) ** 2))
    return between, within


def pw_rmse(df): return df.groupby("wid")["err"].apply(lambda s: np.sqrt(np.mean(s.values ** 2)))
def pw_sse_n(df):
    g = df.groupby("wid")["err"]; return g.apply(lambda s: float(np.sum(s.values ** 2))), g.size()


def main():
    dfs = {k: load(p) for k, p in PATHS.items() if p.exists()}
    if len(dfs) < 2:
        print("両 oof が揃っていない:", list(dfs.keys())); return

    print("== pooled honest CV & between/within (61ch) ==")
    res = {}
    for k, df in dfs.items():
        cv = pooled(df); b, w = decomp(df); res[k] = dict(cv=cv, between=b, within=w)
        print(f"  {k:22s} CV={cv:.4f}  between={b:.4f}  within={w:.4f}", flush=True)
    print(f"  参考 exp137 full56(6段/UK無/旧PF) = {EXP137_FULL56:.4f}", flush=True)

    kt, kc = "treatment (exp160-PF)", "control (旧PF)"
    a = dfs[kt].sort_values(["wid", "idx"]).reset_index(drop=True)
    b = dfs[kc].sort_values(["wid", "idx"]).reset_index(drop=True)
    assert np.array_equal(a["wid"].values, b["wid"].values)
    d_pooled = res[kt]["cv"] - res[kc]["cv"]
    print(f"\n== PF-swap A/B (treatment − control, 同一分割) ==")
    print(f"  ΔCV(pooled) = {d_pooled:+.4f} ft  ({'exp160-PF良化' if d_pooled<0 else 'exp160-PF悪化'})", flush=True)

    rt = pw_rmse(a); rc = pw_rmse(b); common = rt.index.intersection(rc.index)
    dwell = (rt[common] - rc[common]).values
    nb = int((dwell < 0).sum()); nt = len(dwell)
    from scipy import stats
    sp = stats.binomtest(nb, nt, 0.5).pvalue
    print(f"  per-well RMSE: {nb}/{nt} 井 exp160-PF良化 ({100*nb/nt:.1f}%) sign-p={sp:.3f} medianΔ={np.median(dwell):+.4f}", flush=True)

    st, nt2 = pw_sse_n(a); sc, _ = pw_sse_n(b)
    wids = np.array(common); s_t = st[common].values; s_c = sc[common].values; nn = nt2[common].values
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        ix = rng.integers(0, len(wids), len(wids))
        boot.append(np.sqrt(s_t[ix].sum()/nn[ix].sum()) - np.sqrt(s_c[ix].sum()/nn[ix].sum()))
    boot = np.array(boot); lo, hi = np.percentile(boot, [2.5, 97.5]); pbet = float((boot < 0).mean())
    print(f"  well-bootstrap ΔCV 95%CI=[{lo:+.4f},{hi:+.4f}] P(exp160<旧)={pbet:.3f}", flush=True)

    order = np.argsort(-s_c); k5 = max(1, int(0.05*len(wids))); keep = np.ones(len(wids), bool); keep[order[:k5]] = False
    cvt = np.sqrt(s_t[keep].sum()/nn[keep].sum()); cvc = np.sqrt(s_c[keep].sum()/nn[keep].sum())
    print(f"  worst5%({k5}井)除外 bulk: treatment={cvt:.4f} control={cvc:.4f} Δ={cvt-cvc:+.4f} "
          f"→ {'diffuse(bulkでも残る)' if (cvt-cvc)<0 else 'thin-tail/tail駆動'}", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import japanize_matplotlib  # noqa
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
        ax = axs[0]
        labels = [kc, kt]; cvs = [res[kc]["cv"], res[kt]["cv"]]
        ax.bar([0, 1], cvs, color=["#c7c7c7", "#2c7fb8"])
        for i, v in enumerate(cvs): ax.text(i, v+0.004, f"{v:.4f}", ha="center")
        ax.axhline(EXP137_FULL56, color="gray", ls=":", lw=1)
        ax.text(0.5, EXP137_FULL56+0.01, f"exp137 full56 6段={EXP137_FULL56}", ha="center", fontsize=8, color="gray")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["control\n(旧PF)", "treatment\n(exp160-PF)"])
        ax.set_ylabel("honest CV (pooled RMSE, ft)"); ax.set_ylim(min(cvs)-0.08, EXP137_FULL56+0.1); ax.set_title("61ch (UK系除去) PF-swap A/B")
        ax = axs[1]
        mx = float(np.percentile(np.r_[rc[common].values, rt[common].values], 99))
        ax.scatter(rc[common].values, rt[common].values, s=6, alpha=0.35, color="#2c7fb8")
        ax.plot([0, mx], [0, mx], "k--", lw=1); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
        ax.set_xlabel("control(旧PF) per-well RMSE"); ax.set_ylabel("treatment(exp160-PF) per-well RMSE")
        ax.set_title(f"per-well RMSE  {nb}/{nt}井良化 medianΔ={np.median(dwell):+.3f}")
        ax = axs[2]
        ax.hist(boot, bins=50, color="#7fcdbb", edgecolor="none"); ax.axvline(0, color="k", lw=1)
        ax.axvline(d_pooled, color="#d95f02", lw=2, label=f"実測ΔCV={d_pooled:+.4f}")
        ax.axvline(lo, color="gray", ls="--", lw=1); ax.axvline(hi, color="gray", ls="--", lw=1)
        ax.set_xlabel("bootstrap ΔCV (exp160 − 旧)"); ax.set_ylabel("count")
        ax.set_title(f"well-bootstrap 95%CI[{lo:+.3f},{hi:+.3f}] P(良化)={pbet:.2f}"); ax.legend(fontsize=9)
        plt.tight_layout(); fig.savefig(HERE / "fig_exp176.png", dpi=130)
        print(f"[fig] saved {HERE/'fig_exp176.png'}", flush=True)
    except Exception as e:
        print(f"[fig] skipped: {e}", flush=True)

    json.dump({**res, "delta_pf_swap": d_pooled, "boot_ci": [float(lo), float(hi)],
               "p_better": pbet, "exp137_full56_6stage": EXP137_FULL56},
              open(HERE / "analyze_summary.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
