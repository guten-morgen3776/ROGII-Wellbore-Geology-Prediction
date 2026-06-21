"""
exp100 共有コア — 「dipをMLで補正する逐次PF」。

PFは毎step粒子を撒き(運動モデル=dip外挿)、その尤度でtypewellに揃うようdipを補正する。
本実装はその dip補正 を ML に置き換える:
  各stepで [近傍幾何(exp075) + 粒子分布 + 確率分布(重み) + 生の尤度] を特徴に、
  ML が dip補正 Δdip を出力 → rate(dip) を補正 → 伝播。逐次・ループ内。

★学習時(Round0=GR-PF軌道に沿って特徴+真dip補正target を記録)と実行時(ML補正を回す)で
  特徴計算を完全一致させるため、特徴計算と再帰ループをここに一元化する。

run_filter():
  corrector=None  -> Round0: Δdip=0 で GR-PF を回し、各stepの live特徴 と target_dip を記録。
  corrector=fn    -> 実行: 各step concat(geom[i], live) を fn で predict→Δdip→rate補正→伝播。pred を返す。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP

# live特徴(毎step粒子群から計算, seed集約)。学習/実行で同順・同定義。
LIVE_NAMES = ["rate_mean", "rate_std", "drift", "particle_std", "seed_spread",
              "neff", "loglik", "lk_max", "w_entropy", "gr_shift", "gr_resid", "gr_sens"]


def load_setup(wid, split="train"):
    hw, tw = pf.load_well(wid, split)
    if "TVT" not in hw.columns:
        return None
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    gprime = np.gradient(tw_gr, tw_tvt)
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
    # 真の局所dip(pos=TVT+Z 空間)。target_dip の教師。先頭は last_pos から。
    last_pos = last_tvt + last_Z
    true_pos = tvt_true + z_v
    prev_pos = np.concatenate([[last_pos], true_pos[:-1]])
    prev_md = np.concatenate([[last_MD], md_v[:-1]])
    dmd = np.maximum(md_v - prev_md, 1.0)
    true_local_dip = (true_pos - prev_pos) / dmd
    return dict(md_v=md_v, z_v=z_v, gr_v=gr_v, tvt_true=tvt_true, true_local_dip=true_local_dip,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
                tw_tvt=tw_tvt, tw_gr=tw_gr, gprime=gprime, gs=gs, n=n)


def _gr_lik(tvt_p, S):
    eg = np.interp(tvt_p, S["tw_tvt"], S["tw_gr"])
    d = (S["_gr_i"] - eg) / S["gs"]
    return np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)


def step_features(tvt_t, rate_prior, w, lk, S):
    """seed集約 live特徴(LIVE_NAMES順)。tvt_t/rate_prior/w/lk: (Sd,N)。"""
    per_seed_pred = (w * tvt_t).sum(1)                       # (Sd,)
    prior_pred = float(per_seed_pred.mean())
    seed_spread = float(per_seed_pred.std())
    rate_mean = float((w * rate_prior).sum(1).mean())
    rate_std = float(rate_prior.std(1).mean())
    particle_std = float(tvt_t.std(1).mean())
    neff = float((1.0 / (w ** 2).sum(1)).mean())
    avg_lk = (w * lk).sum(1)
    loglik = float(np.log(np.maximum(avg_lk, 1e-300)).mean())
    lk_max = float(lk.max(1).mean())
    wn = w * lk
    wn = wn / np.maximum(wn.sum(1, keepdims=True), 1e-300)
    w_entropy = float((-(wn * np.log(wn + 1e-12)).sum(1)).mean())
    gr_shift = float(((wn * tvt_t).sum(1) - per_seed_pred).mean())
    g_at = float(np.interp(prior_pred, S["tw_tvt"], S["tw_gr"]))
    gr_resid = float(S["_gr_i"] - g_at)
    gr_sens = float(abs(np.interp(prior_pred, S["tw_tvt"], S["gprime"])) / S["gs"])
    return np.array([rate_mean, rate_std, prior_pred - S["last_tvt"], particle_std, seed_spread,
                     neff, loglik, lk_max, w_entropy, gr_shift, gr_resid, gr_sens], dtype=np.float64), prior_pred


def run_filter(S, geom=None, corrector=None, gr_on=True, n_seeds=8, n_part=150, seed0=0, alpha=1.0):
    """corrector=None: Round0記録(feats,target_dip)。corrector: 実行(pred)。alpha=dip補正の強さ(0=GR-PF)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    last_tvt, last_Z, last_MD, ir = S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    lo, hi = S["tw_tvt"][0] - 100, S["tw_tvt"][-1] + 100
    n, Sd, N = S["n"], n_seeds, n_part
    K = len(LIVE_NAMES)
    rng = np.random.default_rng(seed0)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal((Sd, N))
    rate = ir + 0.01 * rng.standard_normal((Sd, N))
    w = np.ones((Sd, N)) / N
    pred = np.empty(n)
    feats = np.empty((n, K)) if corrector is None else None
    tgt = np.empty(n) if corrector is None else None
    prev = last_MD
    for i in range(n):
        S["_gr_i"] = gr_v[i]
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal((Sd, N))          # prior dip
        pn = PN * rng.standard_normal((Sd, N))
        pos_t = pos + rate * dm + pn                                   # tentative 伝播
        tvt_t = np.clip(pos_t - z_v[i], lo, hi)
        lk = _gr_lik(tvt_t, S)                                         # 生の尤度(特徴)
        live, prior_pred = step_features(tvt_t, rate, w, lk, S)
        if corrector is None:
            feats[i] = live
            tgt[i] = S["true_local_dip"][i] - live[0]                  # target = 真dip - rate_mean
            delta = 0.0
        else:
            full = np.concatenate([geom[i], live])[None, :]
            delta = alpha * float(corrector(full))
        rate = rate + delta                                           # dip補正(alpha倍)
        pos = pos + rate * dm + pn                                    # 補正dipで再伝播(同PN)
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]
        if gr_on:
            S["_gr_i"] = gr_v[i]
            lk2 = _gr_lik(tvt_p, S)
            w = w * lk2
            ws = w.sum(1, keepdims=True)
            w = np.where(ws > 0, w / ws, 1.0 / N)
            for s in range(Sd):                                       # seed毎 resample
                if 1.0 / (w[s] ** 2).sum() < RESAMP * N:
                    cum = np.cumsum(w[s]); u0 = rng.uniform(0, 1.0 / N)
                    idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                    pos[s] = pos[s][idx] + RP * rng.standard_normal(N)
                    rate[s] = rate[s][idx] + RR * rng.standard_normal(N)
                    w[s] = 1.0 / N
        pred[i] = float((w * (pos - z_v[i])).sum(1).mean())
        prev = md_v[i]
    if corrector is None:
        return dict(feats=feats, tgt=tgt, pred=pred)
    return dict(pred=pred)
