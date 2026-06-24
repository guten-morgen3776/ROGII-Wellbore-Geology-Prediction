"""
exp121 Driver 1 — PFの逐次予測を「二峰性」の視点で 773井フル honest 分解。

各 eval step で:
  - PF中心(直前推定をmotion伝播)の近傍窓でGR尤度モードを検出 → n_modes, mode_avg, MAP, near(oracle)
  - oracle窓(center=真値)で「真位置より良く合う近傍競合(=罠)」を測る → likratio, alt_dist

集計(全部 pooled, train 773):
  - sanity: pooled persistence == 15.9099, pooled PF ~ 11.x
  - 二峰の出現率、二峰/単峰での pred 誤差(PF vs モード平均)
  - 罠(likratio>=1 が近傍に在る)の出現率と、それが誤差/発散にどれだけ効くか
  - 乖離 onset 前後の罠・二峰構造

出力: well_stepmodes.csv(井別要約), stepmodes_subsample.parquet(図用), pooled.json
実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp121/run_stepmodes.py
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
SUB_PER_WELL = 40       # 図用サブサンプル/井
ONSET_THR = 6.0         # 乖離 onset の閾値(ft, 平滑後)


def rollmean(x, k=15):
    if len(x) < k:
        return x.copy()
    ker = np.ones(k) / k
    return np.convolve(x, ker, mode="same")


def process(wid):
    try:
        S = pm.load_setup(wid, "train")
    except Exception:
        return None
    if S is None or not np.isfinite(S["tvt_true"]).any():
        return None
    r = pm.run_ensemble_traced(S, n_particles=N_PART, n_seeds=N_SEEDS,
                               W=W, sigma_band=SIGMA_BAND, oracle_scan=True)
    true = r["true"]; pred = r["pred"]; n = r["n"]
    ok = np.isfinite(true)
    if ok.sum() < 3:
        return None
    persist = np.full(n, r["last_tvt"])
    nm = r["n_modes"]; mavg = r["mode_avg"]; mapm = r["map_mode"]; near = r["near_mode"]
    bimodal = (nm >= 2) & (r["second_mass"] >= 0.30)   # 「比較可能な」二峰
    e_pf = pred - true; e_pers = persist - true; e_mavg = mavg - true; e_map = mapm - true; e_near = near - true

    def sse(e, mask):
        m = mask & ok & np.isfinite(e)
        return float(np.sum(e[m] ** 2)), int(m.sum())

    sse_pf, n_pf = sse(e_pf, np.ones(n, bool))
    sse_pers, _ = sse(e_pers, np.ones(n, bool))
    sse_mavg, _ = sse(e_mavg, np.ones(n, bool))
    sse_map, _ = sse(e_map, np.ones(n, bool))
    sse_near, _ = sse(e_near, np.ones(n, bool))
    sse_pf_bi, n_bi = sse(e_pf, bimodal)
    sse_mavg_bi, _ = sse(e_mavg, bimodal)
    sse_pf_uni, n_uni = sse(e_pf, ~bimodal)
    sse_mavg_uni, _ = sse(e_mavg, ~bimodal)

    rmse_pf = float(np.sqrt(np.mean(e_pf[ok] ** 2)))
    rmse_pers = float(np.sqrt(np.mean(e_pers[ok] ** 2)))

    # ---- oracle 罠
    lr = r["or_likratio"]; ad = r["or_altdist"]
    okl = ok & np.isfinite(lr)
    trap = okl & (lr >= 1.0)                 # 真より良く合う競合が近傍に
    frac_trap = float(trap.sum() / max(okl.sum(), 1))
    med_likratio = float(np.nanmedian(lr[okl])) if okl.sum() else np.nan
    med_truthlik = float(np.nanmedian(r["or_truthlik"][okl])) if okl.sum() else np.nan
    med_altdist = float(np.nanmedian(np.abs(ad[trap]))) if trap.sum() else np.nan

    # ---- onset(最初に持続的に乖離する step)
    err = np.abs(e_pf); err[~ok] = np.nan
    sm = rollmean(np.nan_to_num(err, nan=0.0))
    onset = -1
    cross = np.where(sm > ONSET_THR)[0]
    if len(cross) and rmse_pf > max(ONSET_THR, 1.2 * rmse_pers):
        for c in cross:
            if c < n - 5 and np.nanmedian(sm[c:]) > ONSET_THR:
                onset = int(c); break
    # onset 直前窓(40step)での罠・二峰
    pre_trap = pre_bimodal = np.nan
    if onset > 20:
        wlo = max(0, onset - 40)
        seg = slice(wlo, onset)
        lseg = lr[seg]; lseg = lseg[np.isfinite(lseg)]
        pre_trap = float(np.mean(lseg >= 1.0)) if len(lseg) else np.nan
        pre_bimodal = float(np.mean(bimodal[seg]))

    # ---- subsample(図用)
    idx = np.where(ok)[0]
    if len(idx) > SUB_PER_WELL:
        sel = idx[np.linspace(0, len(idx) - 1, SUB_PER_WELL).astype(int)]
    else:
        sel = idx
    sub = pd.DataFrame(dict(
        wid=wid, step=sel, md=r["md"][sel], true=true[sel], pred=pred[sel],
        persist=persist[sel], n_modes=nm[sel], mode_avg=mavg[sel], map_mode=mapm[sel],
        near_mode=near[sel], second_mass=r["second_mass"][sel], mode_sep=r["mode_sep"][sel],
        or_likratio=lr[sel], or_altdist=ad[sel], or_truthlik=r["or_truthlik"][sel],
        err_pf=np.abs(e_pf[sel]), bimodal=bimodal[sel].astype(int)))

    summ = dict(
        wid=wid, n=int(ok.sum()), rmse_pf=rmse_pf, rmse_pers=rmse_pers,
        pf_minus_pers=rmse_pf - rmse_pers,
        bimodal_frac=float(np.mean(bimodal[ok])),
        mean_nmodes=float(np.mean(nm[ok])),
        frac_trap=frac_trap, med_likratio=med_likratio, med_truthlik=med_truthlik,
        med_altdist=med_altdist, onset=onset, pre_trap=pre_trap, pre_bimodal=pre_bimodal,
        diverged=int(rmse_pf > 30.0),
        _sse_pf=sse_pf, _sse_pers=sse_pers, _sse_mavg=sse_mavg, _sse_map=sse_map,
        _sse_near=sse_near, _n=n_pf,
        _sse_pf_bi=sse_pf_bi, _sse_mavg_bi=sse_mavg_bi, _n_bi=n_bi,
        _sse_pf_uni=sse_pf_uni, _sse_mavg_uni=sse_mavg_uni, _n_uni=n_uni,
    )
    return summ, sub


def main():
    files = sorted(glob.glob(str(ROOT / "input/train/*__horizontal_well.csv")))
    wids = [Path(f).name.split("__")[0] for f in files]
    print(f"processing {len(wids)} wells, {N_SEEDS}seed x {N_PART}part, W={W} sigma={SIGMA_BAND} ...")
    t0 = time.time()
    with Pool(8) as pool:
        res = pool.map(process, wids)
    res = [x for x in res if x is not None]
    summ = pd.DataFrame([s for s, _ in res])
    sub = pd.concat([d for _, d in res], ignore_index=True)
    print(f"done {len(summ)} wells in {(time.time()-t0)/60:.1f} min")

    def pooled(col, ncol="_n"):
        return float(np.sqrt(summ[col].sum() / summ[ncol].sum()))
    out = dict(
        n_wells=len(summ),
        pooled_persist=pooled("_sse_pers"),
        pooled_pf=pooled("_sse_pf"),
        pooled_modeavg_readout=pooled("_sse_mavg"),
        pooled_map_readout=pooled("_sse_map"),
        pooled_nearmode_oracle=pooled("_sse_near"),
        bimodal_frac_overall=float(summ["_n_bi"].sum() / summ["_n"].sum()),
        # 二峰 step だけでの pred 誤差(pooled): PF vs モード平均
        rmse_pf_bimodal=float(np.sqrt(summ["_sse_pf_bi"].sum() / max(summ["_n_bi"].sum(), 1))),
        rmse_modeavg_bimodal=float(np.sqrt(summ["_sse_mavg_bi"].sum() / max(summ["_n_bi"].sum(), 1))),
        rmse_pf_unimodal=float(np.sqrt(summ["_sse_pf_uni"].sum() / max(summ["_n_uni"].sum(), 1))),
        rmse_modeavg_unimodal=float(np.sqrt(summ["_sse_mavg_uni"].sum() / max(summ["_n_uni"].sum(), 1))),
        frac_trap_mean=float(summ["frac_trap"].mean()),
        n_diverged=int(summ["diverged"].sum()),
    )
    print("\n=== POOLED (sanity: persist==15.9099, pf~11.x) ===")
    for k, v in out.items():
        print(f"  {k:30s} {v}")

    summ_save = summ.drop(columns=[c for c in summ.columns if c.startswith("_")])
    summ_save.to_csv(ROOT / "EXP/exp121/well_stepmodes.csv", index=False)
    sub.to_parquet(ROOT / "EXP/exp121/stepmodes_subsample.parquet", index=False)
    json.dump(out, open(ROOT / "EXP/exp121/pooled.json", "w"), indent=2)
    print("\nsaved well_stepmodes.csv, stepmodes_subsample.parquet, pooled.json")


if __name__ == "__main__":
    main()
