"""exp126 — inj_part_*.jsonl を集計して救済可能性の headline 数値を出す(再現用)。"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp126")


def main():
    rows = []
    for f in sorted(glob.glob(str(OUT / "inj_part_*.jsonl"))):
        for ln in open(f):
            ln = ln.strip()
            if ln:
                d = json.loads(ln)
                if "error" not in d:
                    rows.append(d)
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "offs"} for r in rows])
    R = R.drop_duplicates("wid").reset_index(drop=True)
    N = len(R)
    print(f"N wells = {N}")
    print(f"baseline RMSE: median {R.baseline_rmse.median():.1f}  range {R.baseline_rmse.min():.1f}-{R.baseline_rmse.max():.1f}")
    rec_onset = (R.rec_at_onset >= 0.5).mean()
    resc_pre = R.rescuable_at_or_before_onset.mean()
    resc_ponr = R.rescuable_before_ponr.mean()
    print(f"\nrec_at_onset>=0.5         = {rec_onset*100:.0f}%  ({(R.rec_at_onset>=0.5).sum()}/{N})")
    print(f"rescuable at/before onset = {resc_pre*100:.0f}%  ({R.rescuable_at_or_before_onset.sum()}/{N})")
    print(f"rescuable before PONR     = {resc_ponr*100:.0f}%  ({R.rescuable_before_ponr.sum()}/{N})")
    print(f"NEVER rescuable           = {(1-resc_ponr)*100:.0f}%  ({(~R.rescuable_before_ponr).sum()}/{N})")
    # realistic beam: rescued (at/before onset) with truth already in cloud (mindist<=3)
    resc = R[R.rescuable_at_or_before_onset]
    real = (resc.mindist_at_earliest <= 3).mean() if len(resc) else np.nan
    print(f"\n[realistic-beam] rescued(at/before onset)で mindist@earliest<=3ft = {real*100:.0f}%  "
          f"(中央 {resc.mindist_at_earliest.median():.2f}ft, リードMD中央 {resc.earliest_recover_lead_md.median():.0f}ft)")
    print(f"onset時 truth in cloud (mindist_onset<=3) = {(R.mindist_onset<=3).mean()*100:.0f}%")
    print("\n=== RMSE bin 別 救済可能性 ===")
    R["bin"] = pd.cut(R.baseline_rmse, [0, 20, 30, 40, 100], labels=["0-20", "20-30", "30-40", "40+"])
    g = R.groupby("bin", observed=True).agg(
        n=("wid", "size"),
        rec_onset=("rec_at_onset", lambda x: (x >= 0.5).mean()),
        resc_ponr=("rescuable_before_ponr", "mean")).round(3)
    print(g.to_string())


if __name__ == "__main__":
    main()
