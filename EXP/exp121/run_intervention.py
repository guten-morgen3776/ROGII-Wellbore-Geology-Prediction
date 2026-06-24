"""
exp121 Driver 2 — 「二峰なら平均」介入の 773井 honest CV(factorial control 付き)。

variants(全て同一 motion・同一 seed・同一ハイパラ, 測定更新だけ違う):
  baseline : 生の多峰GR尤度で粒子重み付け(= pf_core 本番PF)
  maponly  : 局所posteriorの最大質量モードに soft 単峰寄せ(平滑化のみ; 平均しない control)
  modeavg  : 二峰なら質量加重モード平均, 単峰ならMAP(ユーザ案)
  postmean : 局所posterior重心(連続版モード平均, 検出不要)

baseline→maponly = 平滑化(捕捉回避)の寄与 / maponly→modeavg|postmean = 平均の寄与。
sanity: baseline pooled ≈ 11.x(= exp096 の 11.169 と整合), persistence 15.9099。

出力: intervention_well.csv, intervention_pooled.json
実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp121/run_intervention.py
"""
from __future__ import annotations
import sys, glob, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp121"))
import pf_modes as pm  # noqa

N_SEEDS = 16
N_PART = 300
W = 18.0
SIGMA_BAND = 8.0
STRATS = ["maponly", "postmean"]   # 高速 factorial(commit vs hedge=平均)。modeavg は別途subsetで


def process(wid):
    try:
        S = pm.load_setup(wid, "train")
    except Exception:
        return None
    if S is None or not np.isfinite(S["tvt_true"]).any():
        return None
    true = S["tvt_true"]; ok = np.isfinite(true)
    if ok.sum() < 3:
        return None
    n = S["n"]
    persist = np.full(n, S["last_tvt"])
    # baseline(生多峰尤度PF)
    rb = pm.run_ensemble_traced(S, n_particles=N_PART, n_seeds=N_SEEDS,
                                W=W, sigma_band=SIGMA_BAND, record_modes=False)
    row = dict(wid=wid, n=int(ok.sum()))
    out = {"baseline": rb["pred"], "persist": persist}
    for st in STRATS:
        r = pm.run_soft_filter(S, strategy=st, n_particles=N_PART, n_seeds=N_SEEDS,
                               W=W, sigma_band=SIGMA_BAND)
        out[st] = r["pred"]
    for k, p in out.items():
        e = (p - true)[ok]
        row[f"rmse_{k}"] = float(np.sqrt(np.mean(e ** 2)))
        row[f"_sse_{k}"] = float(np.sum(e ** 2))
    row["_n"] = int(ok.sum())
    return row


def main():
    files = sorted(glob.glob(str(ROOT / "input/train/*__horizontal_well.csv")))
    wids = [Path(f).name.split("__")[0] for f in files]
    print(f"intervention CV: {len(wids)} wells, {N_SEEDS}seed, strategies={['baseline']+STRATS} ...")
    t0 = time.time()
    with Pool(8) as pool:
        rows = pool.map(process, wids)
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)
    print(f"done {len(df)} wells in {(time.time()-t0)/60:.1f} min")

    pooled = {}
    for k in ["persist", "baseline"] + STRATS:
        pooled[k] = float(np.sqrt(df[f"_sse_{k}"].sum() / df["_n"].sum()))
    print("\n=== POOLED honest CV (773) ===")
    print(f"  {'persist':10s} {pooled['persist']:.4f}   (sanity 15.9099)")
    print(f"  {'baseline':10s} {pooled['baseline']:.4f}   (sanity ~11.17)")
    for st in STRATS:
        print(f"  {st:10s} {pooled[st]:.4f}   (Δ vs baseline {pooled[st]-pooled['baseline']:+.4f})")
    print(f"\n  factorial: baseline->maponly  = {pooled['maponly']-pooled['baseline']:+.4f} (平滑化/捕捉回避)")
    print(f"             maponly->postmean  = {pooled['postmean']-pooled['maponly']:+.4f} (平均=hedge)")

    df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(
        ROOT / "EXP/exp121/intervention_well.csv", index=False)
    json.dump(pooled, open(ROOT / "EXP/exp121/intervention_pooled.json", "w"), indent=2)
    print("\nsaved intervention_well.csv, intervention_pooled.json")


if __name__ == "__main__":
    main()
