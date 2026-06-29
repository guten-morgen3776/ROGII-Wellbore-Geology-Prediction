"""
exp147 — significance of the 5-stage vs 6-stage honest-CV delta (paired, well-level bootstrap).
The pooled delta is tiny (-0.098 ft); is it a real improvement or run noise? Same wells/split.
Out: sig.json   Run: EXP/exp008/.venv/bin/python EXP/exp147/sig_test.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
a = pd.read_csv(ROOT / "EXP/exp144/retrain/full64/oof.csv")        # 6-stage
b = pd.read_csv(HERE / "retrain/pool5_full64/oof.csv")             # 5-stage


def per_well(df):
    g = df.assign(se=(df.true_tvt - df.pred_tvt) ** 2).groupby("wid")
    return g.se.mean().pow(0.5), g.se.agg(["sum", "count"])


r6, s6 = per_well(a); r5, s5 = per_well(b)
w = r6.index.intersection(r5.index)
r6, r5, s6, s5 = r6[w], r5[w], s6.loc[w], s5.loc[w]
d = (r5 - r6)  # neg = 5-stage better

rng = np.random.default_rng(0)
boot = []
for _ in range(5000):
    idx = rng.integers(0, len(w), len(w))
    p6 = np.sqrt(s6["sum"].values[idx].sum() / s6["count"].values[idx].sum())
    p5 = np.sqrt(s5["sum"].values[idx].sum() / s5["count"].values[idx].sum())
    boot.append(p5 - p6)
boot = np.array(boot)

k = max(1, int(0.05 * len(w))); worst6 = r6.nlargest(k).index
out = {
    "pooled_cv_6stage": float(np.sqrt((a.true_tvt - a.pred_tvt).pow(2).mean())),
    "pooled_cv_5stage": float(np.sqrt((b.true_tvt - b.pred_tvt).pow(2).mean())),
    "per_well_median_delta_5_minus_6": float(d.median()),
    "per_well_mean_delta_5_minus_6": float(d.mean()),
    "frac_wells_5stage_better": float((d < 0).mean()),
    "bootstrap_pooled_delta_mean": float(boot.mean()),
    "bootstrap_95ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "P_5stage_better": float((boot < 0).mean()),
    "excl_worst5pct_cv_6stage": float(r6.drop(worst6).pow(2).mean() ** 0.5),
    "excl_worst5pct_cv_5stage": float(r5.drop(worst6).pow(2).mean() ** 0.5),
    "run_noise_band_exp140_ft": 0.5,
    "verdict": "CV delta NOT significant (95% CI straddles 0; ~50% of wells each way; tiny pooled edge "
               "is tail-driven, bulk slightly worse). Defensible claim = '-17% params did NOT cost CV', "
               "NOT 'improved CV'.",
}
json.dump(out, open(HERE / "sig.json", "w"), indent=2)
print(json.dumps(out, indent=2))
