"""
exp144 — analyze retrained variants: honest CV, between/within decomp, diffuse-vs-thin-tail.

Compares full64 / strong58 / ... against the SAME-SPLIT baselines:
  exp137 retrain/full56  (9.4695)  and  retrain/keep_pos (refined31, 9.3045).

Key diagnostics (the project's LB-transfer screen, [[exp143]]/[[exp137]]):
  - between/within(DC level vs in-well) decomposition of the residual,
  - diffuse vs thin-tail: does the gain over full56 survive removing the few most-improved wells?
    (thin-tail gains do NOT transfer to LB: exp124/132/133; diffuse gains do: exp137 +0.23 blend.)

Run: EXP/exp008/.venv/bin/python EXP/exp144/analyze.py
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_oof(path):
    df = pd.read_csv(path)
    df = df.sort_values(["wid", "idx"]).reset_index(drop=True)
    return df


def decomp(residual, well):
    df = pd.DataFrame({"w": well, "r": residual})
    mu = df.groupby("w")["r"].transform("mean").values
    within = residual - mu
    bms, wms = np.mean(mu ** 2), np.mean(within ** 2)
    return np.sqrt(bms), np.sqrt(wms), np.sqrt(bms + wms)


def per_well_sse(df):
    e = (df["pred_tvt"] - df["true_tvt"]).values
    g = pd.DataFrame({"wid": df["wid"], "se": e * e})
    s = g.groupby("wid")["se"].agg(["sum", "count"])
    return s


def main():
    variants = {}
    for tag in ["full64", "strong58", "uk57", "nopf59"]:
        p = HERE / "retrain" / tag / "oof.csv"
        if p.exists():
            variants[tag] = load_oof(p)
    base56 = load_oof(ROOT / "EXP" / "exp137" / "retrain" / "full56" / "oof.csv")
    ref31 = load_oof(ROOT / "EXP" / "exp137" / "retrain" / "keep_pos" / "oof.csv")
    variants_all = {"full56(base)": base56, "refined31": ref31, **variants}

    # sanity: same eval rows as base56
    print("=== honest CV (pooled TVT RMSE) + between/within ===")
    print(f"{'variant':16s} {'pooled':>8s} {'between':>9s} {'within':>9s}")
    rows = {}
    for name, df in variants_all.items():
        assert len(df) == len(base56), f"{name} row count {len(df)} != {len(base56)}"
        res = (df["pred_tvt"] - df["true_tvt"]).values
        pooled = float(np.sqrt(np.mean(res ** 2)))
        b, w, t = decomp(res, df["wid"].values)
        rows[name] = dict(pooled=pooled, between=b, within=w)
        print(f"{name:16s} {pooled:8.4f} {b:9.4f} {w:9.4f}")

    # ---- diffuse vs thin-tail for each new variant vs full56 ----
    s56 = per_well_sse(base56)
    rmse56_pw = np.sqrt(s56["sum"] / s56["count"])
    print("\n=== diffuse vs thin-tail (gain over full56) ===")
    print(f"  full56 median per-well RMSE = {rmse56_pw.median():.4f}")
    tail_report = {}
    for tag, df in variants.items():
        s = per_well_sse(df)
        j = s.join(s56, lsuffix="_v", rsuffix="_b")
        rmse_v = np.sqrt(j["sum_v"] / j["count_v"])
        rmse_b = np.sqrt(j["sum_b"] / j["count_b"])
        d_sse = (j["sum_b"] - j["sum_v"])            # positive = variant better
        d_rmse_pw = (rmse_b - rmse_v)                # per-well RMSE improvement
        n_tot = int(j["count_v"].sum())
        full_gain = np.sqrt(j["sum_b"].sum() / n_tot) - np.sqrt(j["sum_v"].sum() / n_tot)
        # (a) median per-well RMSE improvement (diffuse if median moves)
        med_improve = float(d_rmse_pw.median())
        # (b) exclude the K wells where the variant rescues SSE the most (strict)
        order = d_sse.sort_values(ascending=False).index
        line = []
        for K in [5, 20, 50]:
            m = ~j.index.isin(set(order[:K]))
            g = np.sqrt(j["sum_b"][m].sum() / j["count_b"][m].sum()) - \
                np.sqrt(j["sum_v"][m].sum() / j["count_v"][m].sum())
            line.append((K, g))
        # (c) exp137-style: exclude the K worst wells by full56 RMSE (catastrophic), gain survive?
        worst = rmse_b.sort_values(ascending=False).index
        line_w = []
        for K in [5, 20, 50]:
            m = ~j.index.isin(set(worst[:K]))
            g = np.sqrt(j["sum_b"][m].sum() / j["count_b"][m].sum()) - \
                np.sqrt(j["sum_v"][m].sum() / j["count_v"][m].sum())
            line_w.append((K, g))
        n_better = int((d_sse > 0).sum()); n_worse = int((d_sse < 0).sum())
        tail_report[tag] = dict(full_gain=float(full_gain), med_improve=med_improve,
                                drop_rescued=line, drop_worst=line_w,
                                n_better=n_better, n_worse=n_worse)
        print(f"\n  {tag}: full gain over full56 = {full_gain:+.4f}ft  "
              f"({n_better} better / {n_worse} worse wells)  median per-well RMSE Δ = {med_improve:+.4f}ft "
              f"({'broad/diffuse' if med_improve > 0.05 else 'tail-driven'})")
        print(f"      [strict] excl top-K most-RESCUED wells: " +
              "  ".join(f"K{K}:{g:+.3f}" for K, g in line))
        print(f"      [exp137] excl K WORST-by-RMSE wells:     " +
              "  ".join(f"K{K}:{g:+.3f}" for K, g in line_w))

    # ================= FIGURE =================
    names = list(variants_all.keys())
    pooled = [rows[n]["pooled"] for n in names]
    bet = [rows[n]["between"] for n in names]
    wit = [rows[n]["within"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    x = np.arange(len(names))
    ax.bar(x - 0.22, bet, 0.4, label="between (DCレベルoffset)", color="#d1495b")
    ax.bar(x + 0.22, wit, 0.4, label="within (井内変動)", color="#30638e")
    for i, n in enumerate(names):
        ax.text(i, max(bet[i], wit[i]) + 0.15, f"{pooled[i]:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("RMSE 成分 (ft)")
    ax.set_title("exp144 honest CV: between/within 分解\n(pooled は棒の上)")
    ax.legend(fontsize=9)

    ax = axes[1]
    if variants:
        tag0 = list(variants.keys())[0]
        df = variants[tag0]
        s = per_well_sse(df).join(s56, lsuffix="_v", rsuffix="_b")
        rmse_v = np.sqrt(s["sum_v"] / s["count_v"]).values
        rmse_b = np.sqrt(s["sum_b"] / s["count_b"]).values
        ax.scatter(rmse_b, rmse_v, s=8, alpha=0.4, color="#444")
        lim = max(rmse_b.max(), rmse_v.max())
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set_xlabel("full56 per-well RMSE (ft)")
        ax.set_ylabel(f"{tag0} per-well RMSE (ft)")
        ax.set_title(f"per-well: {tag0} vs full56\n(対角線下=改善, 拡散的か少数井集中か)")
        ax.set_xlim(0, min(lim, 40)); ax.set_ylim(0, min(lim, 40))
    fig.tight_layout()
    fig.savefig(HERE / "exp144_analyze.png", dpi=130)
    print(f"\nsaved exp144_analyze.png")

    json.dump({"cv": rows, "tail": tail_report}, open(HERE / "analyze_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
