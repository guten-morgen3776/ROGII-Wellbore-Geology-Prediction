"""
exp097 共通 — pf_core.pf_ensemble_run を「粒子数 / seed数 / GR強度(gs_mult) / GR有無」可変にした版。
gs_mult>1 で尤度を平坦化(GRの効きを弱める)、use_gr=False で運動のみ。返り値: ensemble予測, 真値, per-seed RMSE。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def ensemble(hw, tw, n_particles=300, n_seeds=32, gs_mult=1.0, use_gr=True, scale=5.0):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n == 0:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0)) * gs_mult
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    mm = dm > 0
    ir = float(np.median((dt + dz)[mm] / dm[mm])) if mm.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index] if "TVT" in hw.columns else None

    preds, liks = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(s); N = n_particles
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
        out = np.empty(n); ll = 0.0; prev_MD = last_MD
        for i in range(n):
            dm_step = max(md_v[i] - prev_MD, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
            pos = tvt_p + z_v[i]
            if use_gr:
                eg = np.interp(tvt_p, tw_tvt, tw_gr)
                d = (gr_v[i] - eg) / gs
                lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
                ll += np.log(max(float((w * lk).sum()), 1e-300))
                w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
                if 1.0 / (w ** 2).sum() < RESAMP * N:
                    cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                    idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                    pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
                    w = np.ones(N) / N
            out[i] = float(np.dot(w, pos - z_v[i]))
            prev_MD = md_v[i]
        preds.append(out); liks.append(ll)
    preds = np.stack(preds, 0); liks = np.array(liks)
    wt = np.exp((liks - liks.max()) / scale); wt /= wt.sum()
    ens = (wt[:, None] * preds).sum(0)
    ok = ~np.isnan(tvt_true)
    seed_rmse = np.sqrt(np.mean((preds[:, ok] - tvt_true[ok]) ** 2, axis=1))
    return dict(ens=ens[ok], true=tvt_true[ok], md=md_v[ok], z=z_v[ok], gr=gr_v[ok],
                preds=preds[:, ok], seed_rmse=seed_rmse,
                ens_rmse=float(np.sqrt(np.mean((ens[ok] - tvt_true[ok]) ** 2))),
                last_tvt=last_tvt)
