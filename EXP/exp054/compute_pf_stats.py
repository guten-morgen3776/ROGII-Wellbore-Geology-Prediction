"""
exp054 — soft blend 評価用の per-well 十分統計を全 773 井で算出。

per-well で w·PF + (1-w)·pers の SSE は
    SSE_i(w) = w²·A_i + 2w·B_i + C_i,  A=Σ(pf-pers)², B=Σ(pf-pers)(pers-true), C=Σ(pers-true)²
最適 w*_i = clip(-B/A, 0, 1), SSE_i(w*) = C - B²/A (A>0)。
これを使えば per-point を持たずに任意の per-well 重み政策の pooled RMSE を厳密評価できる。

使い方: EXP/exp008/.venv/bin/python EXP/exp054/compute_pf_stats.py [nproc]
出力: pf_blend_stats.csv (wid, A, B, C=sse_pers, sse_pf, n)
"""
import os
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp053"))
from analyze_lowwander import pf_seeds  # noqa: E402
import glob

TRAIN = os.path.join(ROOT, "input", "train")


def one(wid):
    try:
        t = pf_seeds(wid, n_seeds=64)
        pf = t["mean"]; pers = t["pers"]; true = t["true"]
        diff = pf - pers; e_pers = pers - true
        A = float(np.dot(diff, diff)); B = float(np.dot(diff, e_pers))
        C = float(np.dot(e_pers, e_pers)); sse_pf = float(np.dot(pf - true, pf - true))
        return dict(wid=wid, A=A, B=B, C=C, sse_pf=sse_pf, n=len(pf))
    except Exception as e:
        return dict(wid=wid, error=str(e))


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    wids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    rows = []
    import time
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=nproc) as ex:
        for i, r in enumerate(ex.map(one, wids), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(wids)} ({(time.time()-t0)/60:.1f}m)", flush=True)
    df = pd.DataFrame([r for r in rows if "error" not in r])
    df.to_csv(os.path.join(HERE, "pf_blend_stats.csv"), index=False)
    print(f"saved pf_blend_stats.csv ({len(df)} wells, {(time.time()-t0)/60:.1f}m)")


if __name__ == "__main__":
    main()
