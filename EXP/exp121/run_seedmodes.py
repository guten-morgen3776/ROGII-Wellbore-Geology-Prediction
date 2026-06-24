"""
exp121 Driver 3 — 多峰性が *本当に現れる場所* = seed 発散、で「平均を取る」を検証。

exp096: PF誤差の主因は seed アンサンブルが別々のTVTモードに収束する発散。
各 step、32 seed の予測 {p_s(i)} は「どこにいると思うか」の経験分布。これが二峰(別モード)に
割れている step で、ユーザ案「平均を取る」を読み出し器として実装・比較する:

  lw        : 尤度加重(= 本番アンサンブル, commit 寄り) … baseline
  mean      : seed 等加重平均(全モードを平均=hedge)
  median    : seed 中央値(ロバスト)
  trim20    : 上下20%除外の刈込平均
  modeaware : その step の seed 予測が二峰なら mean、単峰なら lw(=必要な時だけ平均)

二峰判定: ソートした seed 予測の最大ギャップ > GAP_FT かつ 両クラスタ >= MIN_FRAC。
集計: pooled(773) と 発散井(rmse_lw>30)/それ以外 の条件付き。
出力: seedmodes_well.csv, seedmodes_pooled.json
実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp121/run_seedmodes.py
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

N_SEEDS = 32
N_PART = 300
GAP_FT = 6.0       # seed 予測の二峰判定: 最大ギャップ
MIN_FRAC = 0.20    # 少数側クラスタの最小割合
SPREAD_THR = 5.0   # seed 予測 std がこれ超なら「答えが割れている」= hedge
READOUTS = ["lw", "mean", "median", "trim20", "modeaware", "spreadgate"]


def seed_bimodal(col, gap_ft=GAP_FT, min_frac=MIN_FRAC):
    """col: (n_seeds,) その step の seed 予測。二峰なら True と分割位置の平均(2クラスタ中心の平均)。"""
    s = np.sort(col)
    g = np.diff(s)
    j = int(np.argmax(g))
    if g[j] < gap_ft:
        return False
    nlo = j + 1
    if nlo < min_frac * len(s) or (len(s) - nlo) < min_frac * len(s):
        return False
    return True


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
    r = pm.run_ensemble_traced(S, n_particles=N_PART, n_seeds=N_SEEDS, record_modes=False)
    preds = r["preds"]            # (n_seeds, n)
    wsd = r["weights"]            # (n_seeds,)
    persist = np.full(n, S["last_tvt"])

    lw = (wsd[:, None] * preds).sum(0)
    mean = preds.mean(0)
    median = np.median(preds, 0)
    k = max(1, int(0.2 * N_SEEDS))
    sp = np.sort(preds, 0)
    trim20 = sp[k:N_SEEDS - k].mean(0)
    # per-step seed 二峰判定 / seed 分散
    bim = np.array([seed_bimodal(preds[:, i]) for i in range(n)])
    modeaware = np.where(bim, mean, lw)
    seed_std = preds.std(0)                       # (n,) honest = seed 不一致
    spreadgate = np.where(seed_std > SPREAD_THR, median, lw)   # 割れている step だけ hedge(honest)

    out = dict(lw=lw, mean=mean, median=median, trim20=trim20,
               modeaware=modeaware, spreadgate=spreadgate)
    row = dict(wid=wid, n=int(ok.sum()), seed_bimodal_frac=float(np.mean(bim[ok])),
               mean_seed_std=float(np.mean(seed_std[ok])),
               frac_highspread=float(np.mean(seed_std[ok] > SPREAD_THR)))
    e_lw = (lw - true)[ok]
    rmse_lw = float(np.sqrt(np.mean(e_lw ** 2)))
    diverged = rmse_lw > 30.0
    row["rmse_lw"] = rmse_lw
    row["diverged"] = int(diverged)
    for kk, p in out.items():
        e = (p - true)[ok]
        row[f"rmse_{kk}"] = float(np.sqrt(np.mean(e ** 2)))
        row[f"_sse_{kk}"] = float(np.sum(e ** 2))
    # 条件付き SSE: 発散井 / 非発散井
    for kk, p in out.items():
        e2 = np.sum(((p - true)[ok]) ** 2)
        row[f"_sse_{kk}_div"] = e2 if diverged else 0.0
        row[f"_sse_{kk}_ndiv"] = 0.0 if diverged else e2
    row["_sse_persist"] = float(np.sum(((persist - true)[ok]) ** 2))
    row["_n"] = int(ok.sum())
    row["_n_div"] = int(ok.sum()) if diverged else 0
    row["_n_ndiv"] = 0 if diverged else int(ok.sum())
    return row


def main():
    files = sorted(glob.glob(str(ROOT / "input/train/*__horizontal_well.csv")))
    wids = [Path(f).name.split("__")[0] for f in files]
    print(f"seed-mode readouts: {len(wids)} wells, {N_SEEDS}seed, gap={GAP_FT} ...")
    t0 = time.time()
    with Pool(8) as pool:
        rows = pool.map(process, wids)
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)
    print(f"done {len(df)} wells in {(time.time()-t0)/60:.1f} min")

    def pooled(col, ncol="_n"):
        d = df[ncol].sum()
        return float(np.sqrt(df[col].sum() / d)) if d > 0 else np.nan
    out = {"n_wells": len(df), "n_diverged": int(df["diverged"].sum()),
           "pooled_persist": pooled("_sse_persist"),
           "seed_bimodal_frac_mean": float(df["seed_bimodal_frac"].mean())}
    print("\n=== POOLED honest CV (773), sanity persist=15.9099, lw~11.17 ===")
    out["pooled_persist"] = pooled("_sse_persist")
    print(f"  persist  {out['pooled_persist']:.4f}")
    for kk in READOUTS:
        allp = pooled(f"_sse_{kk}")
        dvp = pooled(f"_sse_{kk}_div", "_n_div")
        ndp = pooled(f"_sse_{kk}_ndiv", "_n_ndiv")
        out[f"pooled_{kk}"] = allp
        out[f"pooled_{kk}_div"] = dvp
        out[f"pooled_{kk}_ndiv"] = ndp
        print(f"  {kk:10s} all={allp:.4f}   diverged(n={out['n_diverged']})={dvp:.3f}   nondiverged={ndp:.4f}")
    out["seed_bimodal_frac_mean"] = float(df["seed_bimodal_frac"].mean())
    print(f"\n  seed_bimodal_frac(mean over wells) = {out['seed_bimodal_frac_mean']:.4f}")

    df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(
        ROOT / "EXP/exp121/seedmodes_well.csv", index=False)
    json.dump(out, open(ROOT / "EXP/exp121/seedmodes_pooled.json", "w"), indent=2)
    print("saved seedmodes_well.csv, seedmodes_pooled.json")


if __name__ == "__main__":
    main()
