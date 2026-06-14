"""
exp060 Stage-1 verification — wander × PF-instability quadrant analysis (COST_VOLUME_PROPOSAL.md §6).
=====================================================================================================
Consumes the OOF dump from a Stage-1 Kaggle run (oof_per_well_rmse.csv) and the per-well hardness
features from exp031 (well_hardness.csv: wander × instability 2x2 + persistence/PF per-well RMSE),
and reports WHERE the cost volume helped/hurt.

The proposal's prediction (§4.3 / §6): the dead-reckoning prior helps SELECTIVELY in wanderHI wells
(those that genuinely dip), because that is exactly where Viterbi's flat bias hurts and PF's dip
continuation wins. This script tests that directly: per-quadrant pooled RMSE of {persistence, PF,
CNN-Stage1, optional baseline-CNN}, plus win-rates.

Usage
-----
    # after a Stage-1 Kaggle run, download oof_per_well_rmse.csv into EXP/exp060/
    ../exp042/.venv/bin/python quadrant_analysis.py \
        --stage1   oof_per_well_rmse.csv \
        [--baseline baseline_per_well_rmse.csv] \
        [--hardness ../exp031/well_hardness.csv]

`--baseline` (optional) = the per-well RMSE from a CV_ENABLE=False (or STAGE=0) run, to isolate the
lever effect (Stage1 vs plain CNN) rather than only Stage1-vs-persistence/PF.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401  (no-mojibake per repo rule)
    except Exception:
        plt.rcParams["font.family"] = "sans-serif"
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

QUADS = ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]


def pooled_rmse(df, col_rmse, col_n="n_eval"):
    """SSE-weighted pooled RMSE (= the competition metric over the well subset)."""
    if len(df) == 0:
        return float("nan")
    sse = np.sum(df[col_rmse].values ** 2 * df[col_n].values)
    n = np.sum(df[col_n].values)
    return float(np.sqrt(sse / n)) if n > 0 else float("nan")


def collapse_folds(df):
    """One row per well (OOF: each well appears in exactly one val fold, but be safe)."""
    if "fold" in df.columns and df["well"].duplicated().any():
        # SSE-combine if a well somehow spans folds
        g = df.groupby("well")
        out = g.apply(lambda d: pd.Series({
            "rmse": float(np.sqrt(np.sum(d["rmse"] ** 2 * d["n_eval"]) / np.sum(d["n_eval"]))),
            "n_eval": int(d["n_eval"].sum())})).reset_index()
        return out
    return df[["well", "rmse", "n_eval"]].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True, help="Stage-1 oof_per_well_rmse.csv (well,fold,rmse,n_eval)")
    ap.add_argument("--baseline", default=None, help="optional baseline per-well rmse csv (same schema)")
    ap.add_argument("--hardness", default=str(Path(__file__).parent.parent / "exp031" / "well_hardness.csv"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "quadrant_analysis.png"))
    args = ap.parse_args()

    hard = pd.read_csv(args.hardness).rename(columns={"wid": "well"})
    s1 = collapse_folds(pd.read_csv(args.stage1)).rename(columns={"rmse": "cnn_s1"})
    df = s1.merge(hard[["well", "rmse_pers", "rmse_pf", "seed_std_mean", "quad", "n"]], on="well", how="left")
    df = df.rename(columns={"n": "n_hard"})
    miss = df["quad"].isna().sum()
    if miss:
        print(f"[warn] {miss}/{len(df)} wells not found in hardness table (dropped from quadrant rollup)")
    df_q = df.dropna(subset=["quad"]).copy()

    base = None
    if args.baseline:
        base = collapse_folds(pd.read_csv(args.baseline)).rename(columns={"rmse": "cnn_base"})
        # bring ONLY well+cnn_base (n_eval already present from the Stage-1 side -> avoid a collision)
        df = df.merge(base[["well", "cnn_base"]], on="well", how="left")
        df_q = df_q.merge(base[["well", "cnn_base"]], on="well", how="left")

    # ---------- overall pooled ----------
    print("=" * 72)
    print("OVERALL pooled per-1ft RMSE (SSE-weighted over wells with hardness labels)")
    print(f"  persistence : {pooled_rmse(df_q, 'rmse_pers', 'n_eval'):6.3f}")
    print(f"  PF          : {pooled_rmse(df_q, 'rmse_pf',   'n_eval'):6.3f}")
    print(f"  CNN Stage1  : {pooled_rmse(df_q, 'cnn_s1',    'n_eval'):6.3f}")
    if base is not None:
        print(f"  CNN baseline: {pooled_rmse(df_q.dropna(subset=['cnn_base']), 'cnn_base', 'n_eval'):6.3f}")
    print(f"  (wells: {len(df_q)},  eval points: {int(df_q['n_eval'].sum())})")

    # ---------- per-quadrant table ----------
    print("\n" + "=" * 72)
    hdr = f"{'quadrant':<20} {'n':>4} {'pers':>7} {'PF':>7} {'CNN_s1':>7}"
    if base is not None:
        hdr += f" {'CNN_base':>8} {'Δs1-base':>9}"
    hdr += f" {'win%pers':>9} {'win%PF':>8}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for q in QUADS:
        d = df_q[df_q["quad"] == q]
        if len(d) == 0:
            continue
        r = {
            "quad": q, "n": len(d),
            "pers": pooled_rmse(d, "rmse_pers", "n_eval"),
            "pf": pooled_rmse(d, "rmse_pf", "n_eval"),
            "s1": pooled_rmse(d, "cnn_s1", "n_eval"),
            "win_pers": 100.0 * np.mean(d["cnn_s1"].values < d["rmse_pers"].values),
            "win_pf": 100.0 * np.mean(d["cnn_s1"].values < d["rmse_pf"].values),
        }
        line = f"{q:<20} {r['n']:>4} {r['pers']:>7.2f} {r['pf']:>7.2f} {r['s1']:>7.2f}"
        if base is not None:
            db = d.dropna(subset=["cnn_base"])
            r["base"] = pooled_rmse(db, "cnn_base", "n_eval")
            r["d_s1_base"] = r["s1"] - r["base"]
            line += f" {r['base']:>8.2f} {r['d_s1_base']:>+9.2f}"
        line += f" {r['win_pers']:>8.1f}% {r['win_pf']:>7.1f}%"
        print(line)
        rows.append(r)
    tab = pd.DataFrame(rows)

    # ---------- the proposal's prediction, stated explicitly ----------
    print("\n" + "=" * 72)
    print("PREDICTION CHECK (§4.3): the dead-reckoning prior should help SELECTIVELY in wanderHI wells.")
    if base is not None and {"wanderHI_stable", "wanderHI_unstable"}.issubset(set(tab["quad"])):
        hi = tab[tab["quad"].str.startswith("wanderHI")]["d_s1_base"]
        lo = tab[tab["quad"].str.startswith("wanderLO")]["d_s1_base"]
        print(f"  mean Δ(Stage1 - baseline) in wanderHI = {hi.mean():+.3f} ft   (negative = Stage1 better)")
        print(f"  mean Δ(Stage1 - baseline) in wanderLO = {lo.mean():+.3f} ft")
        print("  -> prediction supported if wanderHL Δ is more negative than wanderLO Δ.")
    else:
        print("  (provide --baseline to evaluate the lever effect per quadrant)")

    # ---------- figure ----------
    if HAVE_MPL and len(tab):
        cols = ["pers", "pf", "s1"] + (["base"] if base is not None else [])
        labels = ["persistence", "PF", "CNN Stage1"] + (["CNN baseline"] if base is not None else [])
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(tab)); wbar = 0.8 / len(cols)
        for k, (c, lab) in enumerate(zip(cols, labels)):
            axes[0].bar(x + k * wbar, tab[c].values, wbar, label=lab)
        axes[0].set_xticks(x + wbar * (len(cols) - 1) / 2)
        axes[0].set_xticklabels(tab["quad"].values, rotation=20, ha="right", fontsize=8)
        axes[0].set_ylabel("pooled per-1ft RMSE (ft)")
        axes[0].set_title("象限別 pooled RMSE（wander × PF不安定）")
        axes[0].legend(fontsize=8)
        axes[1].scatter(df_q["seed_std_mean"], df_q["cnn_s1"] - df_q["rmse_pers"],
                        c=(df_q["rmse_pers"].values > df_q["rmse_pers"].median()),
                        cmap="coolwarm", s=12, alpha=0.6)
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_xlabel("seed_std_mean (PF不安定 = エイリアス)")
        axes[1].set_ylabel("CNN_Stage1 − persistence (ft)  負=CNN良")
        axes[1].set_title("不安定度 vs CNNの対persistence gain")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(args.out, dpi=120)
        print(f"\nsaved figure -> {args.out}")

    out_csv = str(Path(args.out).with_suffix(".csv"))
    tab.to_csv(out_csv, index=False)
    print(f"saved table  -> {out_csv}")


if __name__ == "__main__":
    main()
