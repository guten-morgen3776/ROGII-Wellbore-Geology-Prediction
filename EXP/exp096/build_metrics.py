"""
exp096 — PFが大きく狂う原因の検証: per-well 失敗指標テーブルを作る(773井フル honest)。

ユーザ仮説: PFが大きく狂うのは
  (機序1) 「水平GRとtypewell GRを合わせればTVTも揃う」前提が崩れる場合
  (機序2) posの線形フィットが悪く初期アンカーがずれ、多峰性を軽減できない場合(=事前が悪い)

各 train 井で以下を算出して well_metrics.csv に保存:

[結果(outcome)]
  pf_rmse        : フルPF(32seed尤度加重アンサンブル=本番法)の評価ゾーンRMSE
  persist_rmse   : flat persistence RMSE
  pf_minus_pers  : pf_rmse - persist_rmse (PFがpersistenceを改善した分; 負=改善)
  pf_seed_rmse_med/max, frac_seed_div : 単一seed RMSEの中央/最大/発散割合(>30ft)=第3の失敗モード診断

[機序1: GR前提の質]
  gr_match_oracle: std(観測GR_eval − g(真TVT_eval))  ← 真TVTでもGRが合わないなら前提崩壊(大=悪)
  gs             : PFが使うGR残差スケール(既知ゾーン較正, clip[10,60])
  gr_nan_frac_ev : 評価ゾーンGR欠損率

[機序2: 事前(pos/アンカー)の質]
  pos_lin_resid  : pos~MD 直線(評価ゾーンin-sample, oracle)の残差RMSE = posの非線形性(大=悪)
  pos_lin_r2     : 同 R²
  dip_known      : 既知末尾30点のdip率 ir(pf_core同一)
  dip_eval_true  : 評価ゾーンの真のdip率(pos~MD lstsq傾き)
  dip_mismatch   : |dip_known − dip_eval_true| = アンカー傾きの誤り(大=悪)
  pos_extrap_rmse: ir外挿(last_pos+ir·ΔMD)−真pos のRMSE = 事前が漂流する大きさ(機序2の総合, 大=悪)
  pos_range_eval : 評価ゾーンpos変動幅

[制御変数]
  n_eval, eval_md_len

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp096/build_metrics.py
"""
from __future__ import annotations

import sys
import glob
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402

N_SEEDS = 32
N_PART = 300
DIV_THRESH = 30.0  # 単一seed RMSE がこれ超で「発散」とみなす


def lstsq_slope(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def process(wid):
    try:
        hw, tw = pf.load_well(wid, "train")
    except Exception:
        return None
    if "TVT" not in hw.columns:
        return None
    md = hw["MD"].values.astype(float)
    z = hw["Z"].values.astype(float)
    tvt = hw["TVT"].values.astype(float)
    tin = hw["TVT_input"].values.astype(float)
    ev = np.isnan(tin)
    kn = ~ev & ~np.isnan(tvt)
    evv = ev & ~np.isnan(tvt)
    if evv.sum() < 3 or kn.sum() < 5:
        return None

    # 型井 GR-TVT 曲線
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)

    last_tvt = float(tin[kn][-1])
    last_z = float(z[np.where(kn)[0][-1]])
    last_pos = last_tvt + last_z
    md_ps = float(md[np.where(kn)[0][-1]])

    md_e = md[evv]
    z_e = z[evv]
    tvt_e = tvt[evv]
    pos_e = tvt_e + z_e

    # ---- 結果: PF(本番=尤度加重アンサンブル)
    r = pf.pf_ensemble_run(hw, tw, n_particles=N_PART, n_seeds=N_SEEDS)
    if r.get("empty"):
        return None
    # r は ev.index 順。evv(=ev かつ true有り)と整合させる: r は ev 全行, true は hw["TVT"][ev]
    ens = r["ensemble"]
    true_ev_full = r["tvt_true"]
    okm = ~np.isnan(true_ev_full)
    ens_err = ens[okm] - true_ev_full[okm]
    pf_rmse = float(np.sqrt(np.mean(ens_err ** 2)))
    preds = r["preds"][:, okm]
    seed_rmses = np.sqrt(np.mean((preds - true_ev_full[okm]) ** 2, axis=1))
    pf_seed_med = float(np.median(seed_rmses))
    pf_seed_max = float(np.max(seed_rmses))
    frac_div = float(np.mean(seed_rmses > DIV_THRESH))

    persist_err = last_tvt - true_ev_full[okm]
    persist_rmse = float(np.sqrt(np.mean(persist_err ** 2)))

    # ---- 機序1: GR前提の質(評価ゾーン, PFと同じ補間GRを使う)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)
    gr_ev = gr_interp[evv]
    g_at_true = np.interp(tvt_e, tw_tvt, tw_gr)
    gr_match_oracle = float(np.std(gr_ev - g_at_true))
    tw_at_k = np.interp(tin[kn], tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(np.nan_to_num(hw["GR"].values[kn]) - tw_at_k), 10.0, 60.0))
    gr_nan_frac_ev = float(np.isnan(hw["GR"].values[ev]).mean())

    # ---- 機序2: 事前(pos/アンカー)の質
    a, b = lstsq_slope(md_e, pos_e)               # 評価ゾーン真pos の直線
    fit = a * md_e + b
    res = pos_e - fit
    pos_lin_resid = float(np.sqrt(np.mean(res ** 2)))
    ss_tot = float(np.sum((pos_e - pos_e.mean()) ** 2))
    pos_lin_r2 = float(1.0 - np.sum(res ** 2) / ss_tot) if ss_tot > 1e-9 else np.nan
    dip_eval_true = a

    # 既知末尾30点 ir (pf_core同一)
    ki = np.where(kn)[0]
    tail = ki[-30:]
    dpos = np.diff((tin[tail] + z[tail]))
    dm = np.diff(md[tail])
    m = dm > 0
    dip_known = float(np.median(dpos[m] / dm[m])) if m.sum() >= 3 else 0.0
    dip_mismatch = abs(dip_known - dip_eval_true)

    pos_extrap = last_pos + dip_known * (md_e - md_ps)
    pos_extrap_rmse = float(np.sqrt(np.mean((pos_extrap - pos_e) ** 2)))
    pos_range_eval = float(pos_e.max() - pos_e.min())

    return dict(
        wid=wid, n_eval=int(evv.sum()), eval_md_len=float(md_e.max() - md_ps),
        pf_rmse=pf_rmse, persist_rmse=persist_rmse, pf_minus_pers=pf_rmse - persist_rmse,
        pf_seed_med=pf_seed_med, pf_seed_max=pf_seed_max, frac_seed_div=frac_div,
        gr_match_oracle=gr_match_oracle, gs=gs, gr_nan_frac_ev=gr_nan_frac_ev,
        pos_lin_resid=pos_lin_resid, pos_lin_r2=pos_lin_r2,
        dip_known=dip_known, dip_eval_true=dip_eval_true, dip_mismatch=dip_mismatch,
        pos_extrap_rmse=pos_extrap_rmse, pos_range_eval=pos_range_eval,
        # pooled集計用
        _sse_pf=float(np.sum(ens_err ** 2)), _sse_pers=float(np.sum(persist_err ** 2)),
        _n=int(okm.sum()),
    )


def main():
    files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    wids = [Path(f).name.split("__")[0] for f in files]
    print(f"processing {len(wids)} wells with 8 procs, {N_SEEDS} seeds x {N_PART} particles ...")
    with Pool(8) as pool:
        rows = pool.map(process, wids)
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)

    # pooled sanity
    pooled_pf = float(np.sqrt(df["_sse_pf"].sum() / df["_n"].sum()))
    pooled_pers = float(np.sqrt(df["_sse_pers"].sum() / df["_n"].sum()))
    print(f"wells used = {len(df)}")
    print(f"[SANITY] pooled flat persistence = {pooled_pers:.4f}  (公式 15.9099 と一致なら集計OK)")
    print(f"[SANITY] pooled full PF ({N_SEEDS}seed) = {pooled_pf:.4f}  (exp012の~11付近なら忠実)")

    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    out = ROOT / "EXP" / "exp096" / "well_metrics.csv"
    df.to_csv(out, index=False)
    print(f"saved {out}  ({len(df)} rows, {len(df.columns)} cols)")
    print(df[["pf_rmse", "persist_rmse", "gr_match_oracle", "pos_extrap_rmse", "dip_mismatch", "pos_lin_resid"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
