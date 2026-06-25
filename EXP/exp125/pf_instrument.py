"""
exp125 — PF の「粒子散布 → 運動モデルのdip補正」を可視化するための計装PF。

viz/PF_viz/pf_core.py の instrumented_pf と同じ式・同じハイパラ(MOM/VN/PN/RP/RR/RESAMP)。
可視化のために各ステップで以下を追加記録する:
  prior cloud   : 運動モデルで伝播した直後(GR重み付け前)の粒子 (pos, rate)
  likelihood    : 各粒子の GR 尤度 lk
  posterior     : GR 重み付け後の重み w(リサンプル前)/ リサンプル後の (pos, rate)
  per-step means: prior 平均 pos / posterior 重み付き平均 pos / prior 平均 dip(rate) /
                  posterior 重み付き平均 dip / 真 pos / 真 dip

状態は pos = TVT + Z(自由度はこれだけ; Z 既知)。rate = pos の MD あたり速度 = 地層 dip。
TVT = pos - Z。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402

MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def setup(hw, tw):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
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
    gr_raw = hw["GR"].values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index] if "TVT" in hw.columns else None
    return dict(tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, ir=ir, n=n,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD,
                md_v=md_v, z_v=z_v, gr_v=gr_v, gr_raw=gr_raw, tvt_true=tvt_true,
                known_md=kn["MD"].values.astype(float),
                known_tvt=kn["TVT_input"].values.astype(float),
                known_z=kn["Z"].values.astype(float))


def run(S, n_particles=400, seed=0, gr_on=True, snap_steps=None):
    """計装PF。gr_on=False で運動モデル単独(GR補正なし)。snap_steps: 詳細記録するstep index list。"""
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tvt_true = S["tvt_true"]
    n, N = S["n"], n_particles
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N

    pred = np.empty(n)
    prior_pos_mean = np.empty(n); post_pos_mean = np.empty(n)
    prior_dip_mean = np.empty(n); post_dip_mean = np.empty(n)
    post_std = np.empty(n)            # 事後信念のTVT重み付きstd(=fig2の青い雲の幅, リサンプル前)
    band = np.empty((n, 5))           # tvt 5/25/50/75/95
    pos_band = np.empty((n, 5))       # pos 5/25/50/75/95
    neff = np.empty(n); resampled = np.zeros(n, bool)
    true_pos = (tvt_true + z_v) if tvt_true is not None else None

    snaps = {}
    snap_set = set(snap_steps or [])
    prev_MD = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev_MD, 1.0)
        # --- 運動モデル: dip(rate) を momentum 外挿 + 微小ノイズ → pos 伝播(=粒子散布) ---
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]
        prior_pos = pos.copy(); prior_rate = rate.copy()
        w_in = w.copy()                                 # このstepのGR観測を入れる前の重み(事前信念)
        prior_pos_mean[i] = float(np.dot(w_in, pos))    # 事前信念の重み付き平均(運動伝播後・GR前)
        prior_dip_mean[i] = float(np.dot(w_in, rate))

        # --- GR 尤度(各粒子の候補TVTでの期待GRと観測GRの一致度) ---
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.0)), 1e-300)

        if gr_on:
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
        w_post = w.copy()  # リサンプル前の posterior 重み
        # posterior 重み付き量(リサンプル前; これが dip 補正の中身)
        post_pos_mean[i] = float(np.dot(w, pos))
        post_dip_mean[i] = float(np.dot(w, rate))
        _tvt_post = pos - z_v[i]
        _m = float(np.dot(w, _tvt_post))
        post_std[i] = float(np.sqrt(max(np.dot(w, (_tvt_post - _m) ** 2), 0.0)))

        ne = 1.0 / (w**2).sum(); neff[i] = ne
        did_resamp = False
        if gr_on and ne < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)   # ★rate も pos と一緒に複製 → dip が選択される
            w = np.ones(N) / N
            resampled[i] = did_resamp = True

        tvt_now = pos - z_v[i]
        pred[i] = float(np.dot(w, tvt_now))
        band[i] = np.percentile(tvt_now, [5, 25, 50, 75, 95])
        pos_band[i] = np.percentile(pos, [5, 25, 50, 75, 95])

        if i in snap_set:
            snaps[i] = dict(
                step=i, md=float(md_v[i]), z=float(z_v[i]), dm=float(dm),
                gr_obs=float(gr_v[i]), gs=gs,
                prior_pos=prior_pos, prior_rate=prior_rate, prior_tvt=prior_pos - z_v[i],
                lk=lk, w_post=w_post, w_prior=w_in,
                post_pos=pos.copy(), post_rate=rate.copy(), post_tvt=tvt_now.copy(),
                prior_pos_mean=prior_pos_mean[i], post_pos_mean=post_pos_mean[i],
                prior_dip_mean=prior_dip_mean[i], post_dip_mean=post_dip_mean[i],
                pred=pred[i], neff=ne, resampled=did_resamp,
                true_tvt=(float(tvt_true[i]) if tvt_true is not None else None),
                true_pos=(float(true_pos[i]) if true_pos is not None else None),
            )
        prev_MD = md_v[i]

    return dict(
        n=n, pred=pred, band=band, pos_band=pos_band,
        prior_pos_mean=prior_pos_mean, post_pos_mean=post_pos_mean,
        prior_dip_mean=prior_dip_mean, post_dip_mean=post_dip_mean,
        post_std=post_std, neff=neff, resampled=resampled, snaps=snaps,
        md_v=md_v, z_v=z_v, gr_v=gr_v, tvt_true=tvt_true, true_pos=true_pos,
        ir=ir, gs=gs, last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD,
        tw_tvt=tw_tvt, tw_gr=tw_gr,
    )


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2)))
