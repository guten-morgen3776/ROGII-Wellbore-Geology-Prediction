"""
exp063 results-14 — is RMSE~15 "persistence everywhere" or "some wells win / some catastrophic"?
================================================================================================
Uses the OOF dump (oof_predictions.parquet + oof_per_well_rmse.csv) from the run. For each well:
  - CNN per-well RMSE (the model)
  - persistence per-well RMSE on the SAME eval points (PS-TVT horizontal, from input/train)
  - "flatness": how far the CNN prediction deviates from the PS TVT vs how far the TRUTH does
Then classify wells (improved / matches-persistence / catastrophic) and see where the pooled SSE lives.

    cd EXP/exp063
    ../exp042/.venv/bin/python analyze_results14.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    plt.rcParams["font.family"] = "sans-serif"

HERE = Path(__file__).resolve().parent
RES = HERE / "results-14"
TRAIN = HERE.parent.parent / "input" / "train"
OUT = HERE / "out_results14"; OUT.mkdir(exist_ok=True)
PERS = 15.9099  # official flat-persistence 773 CV

p = pd.read_parquet(RES / "oof_predictions.parquet")        # id, well, fold, tvt_pred, tvt_true
print(f"loaded {len(p):,} OOF points, {p['well'].nunique()} wells")

# ---- PS-TVT (last known TVT_input) per well -> persistence prediction ----
ps_tvt = {}
for f in TRAIN.glob("*__horizontal_well.csv"):
    w = f.name.split("__")[0]
    ti = pd.read_csv(f, usecols=["TVT_input"])["TVT_input"].values
    known = ti[~np.isnan(ti)]
    if len(known):
        ps_tvt[w] = float(known[-1])
p["ps"] = p["well"].map(ps_tvt)

# ---- per-well aggregation ----
def agg(g):
    pred, true, ps = g["tvt_pred"].values, g["tvt_true"].values, g["ps"].values
    n = len(g)
    return pd.Series({
        "n": n,
        "cnn_sse": float(np.sum((pred - true) ** 2)),
        "pers_sse": float(np.sum((ps - true) ** 2)),
        "cnn_rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "pers_rmse": float(np.sqrt(np.mean((ps - true) ** 2))),
        "pred_dev": float(np.mean(np.abs(pred - ps))),     # how far the MODEL moves off persistence
        "true_dev": float(np.mean(np.abs(true - ps))),     # how far the TRUTH moves off persistence
        "pred_std": float(np.std(pred - ps)),
    })

w = p.groupby("well").apply(agg).reset_index()
w["gain"] = w["pers_rmse"] - w["cnn_rmse"]                  # >0 = CNN beats persistence

def pooled(sse_col, n_col="n"):
    return float(np.sqrt(w[sse_col].sum() / w[n_col].sum()))

print("\n" + "=" * 74)
print("POOLED (SSE-weighted, the competition metric)")
print(f"  CNN         : {pooled('cnn_sse'):.3f} ft")
print(f"  persistence : {pooled('pers_sse'):.3f} ft   (official flat 773 CV = {PERS})")
print(f"  PER-WELL CNN RMSE: median {w['cnn_rmse'].median():.2f}  mean {w['cnn_rmse'].mean():.2f}  "
      f"p10 {w['cnn_rmse'].quantile(.1):.2f}  p90 {w['cnn_rmse'].quantile(.9):.2f}  max {w['cnn_rmse'].max():.2f}")
print(f"  PER-WELL persistence RMSE: median {w['pers_rmse'].median():.2f}  mean {w['pers_rmse'].mean():.2f}")

# ---- classification vs persistence ----
M = 1.0  # ft margin
w["cls"] = np.where(w["cnn_rmse"] < w["pers_rmse"] - M, "improved",
            np.where(w["cnn_rmse"] > w["pers_rmse"] + M, "catastrophic", "matches_pers"))
print("\n" + "=" * 74)
print(f"CLASSIFICATION vs persistence (margin ±{M} ft):")
for c in ["improved", "matches_pers", "catastrophic"]:
    d = w[w["cls"] == c]
    sse_share = 100 * d["cnn_sse"].sum() / w["cnn_sse"].sum()
    print(f"  {c:14s}: {len(d):3d} wells ({100*len(d)/len(w):4.1f}%)  | CNN-SSE share {sse_share:4.1f}%  "
          f"| med CNN {d['cnn_rmse'].median():5.2f} vs pers {d['pers_rmse'].median():5.2f}  "
          f"| med gain {d['gain'].median():+5.2f}")

frac_beat = 100 * (w["cnn_rmse"] < w["pers_rmse"]).mean()
print(f"\n  wells where CNN beats persistence (any margin): {frac_beat:.1f}%")

# ---- SSE Pareto: is the pooled dragged by a tail? ----
ws = w.sort_values("cnn_sse", ascending=False)
cum = np.cumsum(ws["cnn_sse"].values) / w["cnn_sse"].sum()
for k in [10, 25, 50, 100]:
    print(f"  top {k:3d} worst wells hold {100*cum[k-1]:4.1f}% of total CNN-SSE")

# ---- flatness: is the model outputting ~persistence (flat) or moving? ----
print("\n" + "=" * 74)
print("FLATNESS — does the model move off the PS-TVT line, or stay flat (=persistence)?")
print(f"  pred deviation from PS  |pred-PS| : median {w['pred_dev'].median():.2f} ft  (≈0 => model is flat=persistence)")
print(f"  true deviation from PS  |true-PS| : median {w['true_dev'].median():.2f} ft")
flat = w[w["pred_dev"] < 2.0]
print(f"  wells where model is ~FLAT (|pred-PS|<2ft): {len(flat)} ({100*len(flat)/len(w):.0f}%)  "
      f"their pooled CNN RMSE {float(np.sqrt(flat['cnn_sse'].sum()/flat['n'].sum())):.2f}")
movy = w[w["pred_dev"] >= 2.0]
print(f"  wells where model MOVES   (|pred-PS|>=2ft): {len(movy)} ({100*len(movy)/len(w):.0f}%)  "
      f"their pooled CNN RMSE {float(np.sqrt(movy['cnn_sse'].sum()/movy['n'].sum())):.2f}")

# ---- join exp031 hardness (wander x instability quadrant + PF) ----
hard_path = HERE.parent / "exp031" / "well_hardness.csv"
if hard_path.exists():
    h = pd.read_csv(hard_path).rename(columns={"wid": "well"})
    w = w.merge(h[["well", "rmse_pf", "quad", "seed_std_mean"]], on="well", how="left")
    print("\n" + "=" * 74)
    print("BY exp031 QUADRANT (wander × PF-instability): pooled CNN vs persistence vs PF")
    print(f"  {'quadrant':<20}{'n':>4}{'CNN':>7}{'pers':>7}{'PF':>7}{'%catastrophic':>15}")
    for q in ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]:
        d = w[w["quad"] == q]
        if not len(d):
            continue
        cnn = np.sqrt(d["cnn_sse"].sum() / d["n"].sum())
        pers = np.sqrt(d["pers_sse"].sum() / d["n"].sum())
        pf = float(np.sqrt(np.sum(d["rmse_pf"] ** 2 * d["n"]) / d["n"].sum()))
        catp = 100 * (d["cls"] == "catastrophic").mean()
        print(f"  {q:<20}{len(d):>4}{cnn:>7.2f}{pers:>7.2f}{pf:>7.2f}{catp:>14.0f}%")

w.to_csv(OUT / "per_well_analysis.csv", index=False)

# ============================ figures ============================
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# (a) per-well RMSE distribution
ax[0, 0].hist(np.clip(w["cnn_rmse"], 0, 60), bins=50, alpha=0.7, label="CNN per-well RMSE")
ax[0, 0].hist(np.clip(w["pers_rmse"], 0, 60), bins=50, alpha=0.5, label="persistence per-well")
ax[0, 0].axvline(pooled("cnn_sse"), color="r", ls="--", label=f"CNN pooled {pooled('cnn_sse'):.1f}")
ax[0, 0].axvline(w["cnn_rmse"].median(), color="g", ls=":", label=f"CNN median {w['cnn_rmse'].median():.1f}")
ax[0, 0].set_xlabel("per-well RMSE (ft)"); ax[0, 0].set_ylabel("井数")
ax[0, 0].set_title("井ごと RMSE 分布（pooled≫median = 重テール）"); ax[0, 0].legend(fontsize=8)

# (b) CNN vs persistence scatter
ax[0, 1].scatter(w["pers_rmse"], w["cnn_rmse"], s=8, alpha=0.4)
lim = [0, max(w["cnn_rmse"].max(), w["pers_rmse"].max()) + 2]
ax[0, 1].plot(lim, lim, "k-", lw=1, label="y=x (=persistence)")
ax[0, 1].fill_between(lim, lim, [lim[1]] * 2, color="red", alpha=0.06, label="壊滅(persより悪)")
ax[0, 1].fill_between(lim, [0, 0], lim, color="green", alpha=0.06, label="改善(persより良)")
ax[0, 1].set_xlabel("persistence per-well RMSE (ft)"); ax[0, 1].set_ylabel("CNN per-well RMSE (ft)")
ax[0, 1].set_xlim(lim); ax[0, 1].set_ylim(lim)
ax[0, 1].set_title("CNN vs persistence（井ごと）"); ax[0, 1].legend(fontsize=8)

# (c) flatness: pred deviation vs true deviation
ax[1, 0].scatter(w["true_dev"], w["pred_dev"], s=8, alpha=0.4, c=(w["cls"] == "catastrophic"), cmap="coolwarm")
m = max(w["true_dev"].max(), w["pred_dev"].max())
ax[1, 0].plot([0, m], [0, m], "k-", lw=1, label="y=x (完全追従)")
ax[1, 0].axhline(2, color="gray", ls=":", label="flat閾値 2ft")
ax[1, 0].set_xlabel("真の移動量 |true−PS| (ft)"); ax[1, 0].set_ylabel("モデルの移動量 |pred−PS| (ft)")
ax[1, 0].set_title("モデルは動いているか（flat=persistence か）赤=壊滅"); ax[1, 0].legend(fontsize=8)

# (d) SSE Pareto
ax[1, 1].plot(np.arange(1, len(cum) + 1), 100 * cum)
ax[1, 1].axhline(50, color="gray", ls=":")
for k in [25, 50, 100]:
    ax[1, 1].axvline(k, color="r", ls=":", alpha=0.5)
    ax[1, 1].annotate(f"top{k}: {100*cum[k-1]:.0f}%", (k, 100 * cum[k - 1]), fontsize=8)
ax[1, 1].set_xlabel("井（CNN-SSE 降順）"); ax[1, 1].set_ylabel("累積 CNN-SSE 比 (%)")
ax[1, 1].set_title("誤差質量のパレート（少数井が pooled を支配）"); ax[1, 1].set_xlim(0, len(cum))

fig.tight_layout(); fig.savefig(OUT / "results14_analysis.png", dpi=120)
print(f"\nsaved figure -> {OUT/'results14_analysis.png'}  + per_well_analysis.csv")
