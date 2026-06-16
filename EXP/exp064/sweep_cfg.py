"""
exp064 — 柔軟な beam 構成ランナー（拡張 sweep の並列スライス用）

usage: python sweep_cfg.py configs.json out.csv
  configs.json = [{"tag":"...", "MOM":0.9, "KAPPA":0.02, "agg":"wmean", ...}, ...]
  各 dict は DEFAULT を上書きする beam パラメータ + 'tag'。COST_CAP は "inf" 文字列可。
出力 CSV: 1 行/config（params... , pooled, dVit, pers_win, median, sec）
"""
import sys
import json
import time

import numpy as np  # noqa: F401
import pandas as pd

from decode import load_all, score_preloaded
from beam import beam_decode_future

VIT = 14.8691
PERS = 15.9099
DEFAULT = dict(K=32, K_seed=8, rate_spread=3.0, MOM=0.96, KAPPA=0.05,
               ALPHA=1.0, win=16, COST_CAP=1.0, temp=0.5, div_bucket=2.0, agg="wmean")


def main():
    cfg_path, out_path = sys.argv[1], sys.argv[2]
    with open(cfg_path) as f:
        configs = json.load(f)
    data = load_all()
    print(f"[sweep_cfg] {len(data)} wells, {len(configs)} configs", flush=True)
    rows = []
    for c in configs:
        tag = c.get("tag", "cfg")
        params = {k: v for k, v in c.items() if k != "tag"}
        p = {**DEFAULT, **params}
        if p.get("COST_CAP") in ("inf", "Infinity", None):
            p["COST_CAP"] = float("inf")
        t0 = time.time()
        df, pooled, pp = score_preloaded(beam_decode_future, data, **p)
        win = float((df["rmse"] < df["rmse_pers"]).mean())
        dt = time.time() - t0
        rows.append({**params, "tag": tag, "pooled": pooled, "dVit": pooled - VIT,
                     "pers_win": win, "median": float(df["rmse"].median()), "sec": dt})
        print(f"[{tag}] pooled={pooled:.4f}  dVit={pooled-VIT:+.4f}  win%={win*100:.1f}  {params}  [{dt:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[sweep_cfg] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
