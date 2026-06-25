"""
exp125 — confidence関数用の per-step 特徴抽出(尤度加重マルチseedアンサンブルPF, ベクトル化)。

pf_core.pf_ensemble_run と同式・同ハイパラ(MOM/VN/PN/RP/RR/RESAMP, seed重み=softmax(ll/scale))。
状態 (Sd, N): pos=TVT+Z, rate=dip, w。各stepで以下の per-step 特徴を記録(seed重みW_sで集約):
  disagree : seed間予測の重み付きstd  = 発散/大外しの主信号(exp096)
  width    : 各seed事後信念のTVT重み付きstd の集約 = 雲の幅(U字, exp125)
  neff     : 実効粒子数の集約(弱い)
  loglik   : 各seedのGR適合 log(avg_lk) の集約 = GR適合の良さ
  ens_pred : アンサンブル予測(seed重み付き平均) → |ens_pred - true| = 誤差
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_instrument as P  # noqa: E402

MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def run_ensemble(S, n_seeds=16, n_part=200, seed0=0, scale=5.0):
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tvt_true = S["tvt_true"]
    n, Sd, N = S["n"], n_seeds, n_part
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed0)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal((Sd, N))
    rate = ir + 0.01 * rng.standard_normal((Sd, N))
    w = np.ones((Sd, N)) / N
    ll = np.zeros(Sd)

    pred_s = np.empty((Sd, n)); std_s = np.empty((Sd, n))
    neff_s = np.empty((Sd, n)); lik_s = np.empty((Sd, n))
    prev = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal((Sd, N))
        pos = pos + rate * dm + PN * rng.standard_normal((Sd, N))
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)   # (Sd,N)
        avg_lk = (w * lk).sum(1)                                            # (Sd,)
        ll += np.log(np.maximum(avg_lk, 1e-300))
        lik_s[:, i] = avg_lk
        w = w * lk
        ws = w.sum(1, keepdims=True)
        w = np.where(ws > 0, w / ws, 1.0 / N)
        tvt_now = pos - z_v[i]
        # posterior(リサンプル前)の belief: 重み付き平均/std/neff
        m = (w * tvt_now).sum(1)
        std_s[:, i] = np.sqrt(np.maximum((w * (tvt_now - m[:, None]) ** 2).sum(1), 0.0))
        neff_s[:, i] = 1.0 / (w ** 2).sum(1)
        # seed毎 resample
        for s in range(Sd):
            if neff_s[s, i] < RESAMP * N:
                cum = np.cumsum(w[s]); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos[s] = pos[s][idx] + RP * rng.standard_normal(N)
                rate[s] = rate[s][idx] + RR * rng.standard_normal(N)
                w[s] = 1.0 / N
        pred_s[:, i] = (w * (pos - z_v[i])).sum(1)                          # リサンプル後 ≈ 単純平均
        prev = md_v[i]

    W = np.exp((ll - ll.max()) / scale); W /= W.sum()                       # seed重み
    ens_pred = (W[:, None] * pred_s).sum(0)
    disagree = np.sqrt((W[:, None] * (pred_s - ens_pred[None, :]) ** 2).sum(0))
    width = (W[:, None] * std_s).sum(0)
    neff = (W[:, None] * neff_s).sum(0)
    loglik = (W[:, None] * np.log(np.maximum(lik_s, 1e-300))).sum(0)
    ae = np.abs(ens_pred - tvt_true) if tvt_true is not None else None
    return dict(n=n, ens_pred=ens_pred, disagree=disagree, width=width,
                neff=neff, loglik=loglik, ae=ae, md_v=md_v, tvt_true=tvt_true)
