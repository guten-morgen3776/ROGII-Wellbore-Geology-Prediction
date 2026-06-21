"""
exp099 Stage A — 正準PF(dip外挿+GR, exp096で pooled 11.17)を再帰実行し、
各 eval step の PF診断特徴(尤度・粒子分布・分散・seed発散)を抽出する。

出力: EXP/exp099/pf_step_features.parquet
  列: well, step(井内0始まりev順), + PF診断特徴, true_tvt, last_tvt, target_dtvt(=true-last)
  → train_correction.py で exp075 parquet(幾何/GR特徴/d_sub1)と [well, step] で結合。

正準PFは pf_core.pf_ensemble_run と同一ダイナミクス(MOM/VN/PN/RP/RR/RESAMP, 散布, 尤度)を
seed毎にステップ展開しながら per-step 診断を記録する点だけ拡張。

サニティ: pooled flat=15.9099 / pooled pf_ens≈11.17(exp096) / pooled hgb(=last+target相当の真値ではなく
  exp075 d_sub1)≈10.41 は train_correction 側で確認。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp099/extract_features.py [n_wells]
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402

MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP
N_SEEDS, N_PART, SCALE = 16, 300, 5.0


def run_well(wid):
    try:
        hw, tw = pf.load_well(wid, "train")
    except Exception:
        return None
    if "TVT" not in hw.columns:
        return None
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    gprime = np.gradient(tw_gr, tw_tvt)  # dGR/dTVT (位置感度用)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n < 3 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index]

    # per-seed per-step 記録
    S = N_SEEDS
    pred_s = np.empty((S, n))        # post pred (TVT)
    prior_s = np.empty((S, n))       # GR前(運動のみ)pred
    pstd_s = np.empty((S, n))        # 粒子TVT std (post)
    neff_s = np.empty((S, n))        # ESS (pre-resample)
    ll_step_s = np.empty((S, n))     # log avg lik this step
    resamp_s = np.zeros((S, n))      # resampled flag
    liks = np.empty(S)               # 総対数尤度(アンサンブル重み用)

    for s in range(S):
        rng = np.random.default_rng(s)
        N = N_PART
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N)
        w = np.ones(N) / N
        ll = 0.0
        prev_MD = last_MD
        for i in range(n):
            dm_step = max(md_v[i] - prev_MD, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
            pos = tvt_p + z_v[i]
            # GR前(運動のみ)の重み付き予測
            prior_s[s, i] = float(np.dot(w, tvt_p))
            eg = np.interp(tvt_p, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
            avg_lk = float((w * lk).sum())
            ll += np.log(max(avg_lk, 1e-300))
            ll_step_s[s, i] = np.log(max(avg_lk, 1e-300))
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
            ne = 1.0 / (w ** 2).sum()
            neff_s[s, i] = ne
            if ne < RESAMP * N:
                cum = np.cumsum(w)
                u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N
                resamp_s[s, i] = 1.0
            tvt_now = pos - z_v[i]
            pred_s[s, i] = float(np.dot(w, tvt_now))
            pstd_s[s, i] = float(np.sqrt(np.dot(w, (tvt_now - pred_s[s, i]) ** 2)))
            prev_MD = md_v[i]
        liks[s] = ll

    # アンサンブル(尤度加重)= 正準PFの出力(11.17)
    wts = np.exp((liks - liks.max()) / SCALE)
    wts /= wts.sum()
    pf_ens = (wts[:, None] * pred_s).sum(0)
    pf_pred_mean = pred_s.mean(0)
    seed_spread = pred_s.std(0)
    prior_pred_mean = prior_s.mean(0)
    gr_shift_mean = (pred_s - prior_s).mean(0)
    particle_std_mean = pstd_s.mean(0)
    neff_mean = neff_s.mean(0)
    loglik_mean = ll_step_s.mean(0)
    resamp_frac = resamp_s.mean(0)

    # アンサンブル位置での GR ミスマッチ / 位置感度
    g_at_pred = np.interp(pf_ens, tw_tvt, tw_gr)
    gr_resid_ens = (gr_v - g_at_pred)
    gr_sens_ens = np.abs(np.interp(pf_ens, tw_tvt, gprime)) / gs
    drift_anchor = pf_ens - last_tvt

    return pd.DataFrame({
        "well": wid,
        "step": np.arange(n),
        "pf_ens_pred": pf_ens,
        "pf_pred_mean": pf_pred_mean,
        "seed_spread": seed_spread,
        "prior_pred_mean": prior_pred_mean,
        "gr_shift_mean": gr_shift_mean,
        "particle_std_mean": particle_std_mean,
        "neff_mean": neff_mean,
        "loglik_mean": loglik_mean,
        "resamp_frac": resamp_frac,
        "gr_resid_ens": gr_resid_ens,
        "gr_sens_ens": gr_sens_ens,
        "drift_anchor": drift_anchor,
        "last_tvt": last_tvt,
        "true_tvt": tvt_true,
        "target_dtvt": tvt_true - last_tvt,
    })


def main():
    wids = pf.list_train_wells()
    if len(sys.argv) > 1:
        wids = wids[: int(sys.argv[1])]
    print(f"extracting PF step features: {len(wids)} wells, {N_SEEDS} seeds x {N_PART} part, 8 procs ...")
    with Pool(8) as p:
        parts = [r for r in p.map(run_well, wids) if r is not None]
    df = pd.concat(parts, ignore_index=True)
    out = ROOT / "EXP/exp099/pf_step_features.parquet"
    df.to_parquet(out, index=False)

    # サニティ(pooled, true有り行のみ)
    ok = df["true_tvt"].notna()
    def pooled(pred):
        e = (df.loc[ok, pred] - df.loc[ok, "true_tvt"]).values
        return float(np.sqrt(np.mean(e ** 2)))
    flat = float(np.sqrt(np.mean((df.loc[ok, "last_tvt"] - df.loc[ok, "true_tvt"]).values ** 2)))
    print(f"wells={df['well'].nunique()} rows={len(df)}")
    print(f"[SANITY] pooled flat persistence = {flat:.4f}  (=15.9099?)")
    print(f"[SANITY] pooled pf_ens (正準PF)   = {pooled('pf_ens_pred'):.4f}  (exp096=11.169?)")
    print(f"         pooled pf_pred_mean      = {pooled('pf_pred_mean'):.4f}")
    print(f"saved {out}  ({len(df.columns)} cols)")


if __name__ == "__main__":
    main()
