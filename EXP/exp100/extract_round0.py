"""
exp100 — Round0: GR-PF軌道(Δdip=0)に沿って各stepの live特徴 と target_dip を記録。
→ round0_feats.parquet (well, step, LIVE_NAMES..., target_dip, true_tvt, last_tvt, pred_grpf)

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp100/extract_round0.py [n_wells]
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp100"))
import pf_lib as L  # noqa


def worker(wid):
    S = L.load_setup(wid)
    if S is None:
        return None
    r = L.run_filter(S, corrector=None, gr_on=True)
    n = S["n"]
    df = pd.DataFrame(r["feats"], columns=L.LIVE_NAMES)
    df.insert(0, "well", wid)
    df.insert(1, "step", np.arange(n))
    df["target_dip"] = r["tgt"]
    df["true_tvt"] = S["tvt_true"]
    df["last_tvt"] = S["last_tvt"]
    df["pred_grpf"] = r["pred"]
    return df


def main():
    wids = L.pf.list_train_wells()
    if len(sys.argv) > 1:
        wids = wids[: int(sys.argv[1])]
    print(f"Round0 extraction (GR-PF軌道): {len(wids)} wells, 8seed x 150part, 8 procs ...")
    with Pool(8) as p:
        parts = [r for r in p.map(worker, wids) if r is not None]
    df = pd.concat(parts, ignore_index=True)
    out = ROOT / "EXP/exp100/round0_feats.parquet"
    df.to_parquet(out, index=False)
    ok = df["true_tvt"].notna()
    flat = float(np.sqrt(np.mean((df.loc[ok, "last_tvt"] - df.loc[ok, "true_tvt"]).values ** 2)))
    grpf = float(np.sqrt(np.mean((df.loc[ok, "pred_grpf"] - df.loc[ok, "true_tvt"]).values ** 2)))
    print(f"wells={df['well'].nunique()} rows={len(df)}")
    print(f"[SANITY] flat={flat:.4f}(=15.9099?)  GR-PF(8seed)={grpf:.4f}(~11.3?)")
    print(f"  target_dip: mean={df['target_dip'].mean():.5f} std={df['target_dip'].std():.5f} "
          f"(|>0.05|割合={np.mean(np.abs(df['target_dip'])>0.05):.3f})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
