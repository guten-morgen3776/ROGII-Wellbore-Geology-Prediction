"""
exp193 パラメトリック PF: 遷移(predict)ステップの物理補正候補を1エンジンでトグル。

baseline cfg (mom=0.998, vn=0.002, pn=0.005, revert_kappa=0, revert_target=None,
motion_dist='dmd', noise_scale='const') は pf_vec.run_ens(bitexact=True, seeds=0..127)
= exp011 と **ビット一致**(RNG 引き順を保存)。各候補は1ノブだけ変える。

遷移(1 step):
  sc      = sqrt(dm) if noise_scale=='sqrt_dm' else 1.0
  r_noise = randn()                                  # ← rate 用ドロー(baseline と同順)
  rate    = mom*rate + kappa*(mu - rate) + (vn*sc)*r_noise
  p_noise = randn()                                  # ← pos 用ドロー(baseline と同順)
  pos     = pos + rate*dist + (pn*sc)*p_noise        # dist = dhoriz if motion=='dhoriz' else dm
  tvt     = clip(pos - z, lo, hi); pos = tvt + z
  (mu = ir if target=='ir'; 0.0 if target=='zero'; kappa=0 なら reversion 項は無効=baseline)

motion=='dhoriz' のとき init rate も ir_horiz(=dEGFDL/dHoriz)に切替(概念的に1変更)。

CFGS に名前→cfg を定義。run193.py から名前で呼ぶ。
"""
import numpy as np
from pf_common193 import MOM, VN, PN, RP, RR, RESAMP


def _default_cfg():
    return dict(mom=MOM, vn=VN, pn=PN, revert_kappa=0.0, revert_target=None,
               motion_dist="dmd", noise_scale="const")


CFGS = {
    # --- baseline(sanity: pooled 11.0791 / persist 15.9099, exp011 bit一致) ---
    "base": _default_cfg(),

    # --- ★RANK1: flat-TVT attractor(rate revert 先を 0=pos-freeze から g=dz/dm へ) ---
    # baseline は rate->0 で pos 凍結→TVT が -Σdz 一方向 drift。g へ revert すると GR 沈黙域で dTVT->0(flat)。
    # retention は mom 据置(既存 kappa 形と異なり timescale 不変)、attractor だけ 0->g。
    "revg": {**_default_cfg(), "revert_target": "g"},
    # STEP3: flat-TVT 引きを強める(mom↓ = attractor g への収束を速く)+ 生 attractor(平滑なし)
    "revg_m999": {**_default_cfg(), "revert_target": "g", "mom": 0.999},
    "revg_m99":  {**_default_cfg(), "revert_target": "g", "mom": 0.99},
    "revg_m95":  {**_default_cfg(), "revert_target": "g", "mom": 0.95},
    "revg_raw":  {**_default_cfg(), "revert_target": "g", "mug_raw": True},
    "revg_raw_m99": {**_default_cfg(), "revert_target": "g", "mug_raw": True, "mom": 0.99},

    # --- RANK2: ir-seed-shrink(初期 dip のみ縮小。GR は残す=外科的) ---
    "ir05":  {**_default_cfg(), "ir_shrink": 0.5},
    "ir025": {**_default_cfg(), "ir_shrink": 0.25},
    "ir0":   {**_default_cfg(), "ir_shrink": 0.0},
    # revg 上乗せ(plan: flat-TVT fallback があると seed-shrink が安全)
    "revg_ir05": {**_default_cfg(), "revert_target": "g", "ir_shrink": 0.5},

    # --- A0: drift leash(mom を下げ dip を 0 へ減衰=persistence へ leash) ---
    "mom0.99":  {**_default_cfg(), "mom": 0.99},
    "mom0.95":  {**_default_cfg(), "mom": 0.95},
    "mom0.90":  {**_default_cfg(), "mom": 0.90},
    "mom0.80":  {**_default_cfg(), "mom": 0.80},

    # --- A_ir: 構造アンカー(rate を ir=PS dip へ mean-revert) ---
    "revir_k002": {**_default_cfg(), "revert_target": "ir", "revert_kappa": 0.002},
    "revir_k01":  {**_default_cfg(), "revert_target": "ir", "revert_kappa": 0.01},
    "revir_k05":  {**_default_cfg(), "revert_target": "ir", "revert_kappa": 0.05},

    # --- A_zero: rate を 0 へ明示 mean-revert(mom は据置=A0 と別パラメタ化) ---
    "rev0_k01":   {**_default_cfg(), "revert_target": "zero", "revert_kappa": 0.01},
    "rev0_k05":   {**_default_cfg(), "revert_target": "zero", "revert_kappa": 0.05},

    # --- G: 幾何(motion ∝ dHoriz, ir=ir_horiz) ---
    "dhoriz": {**_default_cfg(), "motion_dist": "dhoriz"},

    # --- N: process noise Brownian scaling(vn,pn ∝ sqrt(dm)) ---
    "noise_sqrtdm": {**_default_cfg(), "noise_scale": "sqrt_dm"},

    # --- process noise magnitude sweep ---
    "vn0.01":  {**_default_cfg(), "vn": 0.01},
    "pn0.02":  {**_default_cfg(), "pn": 0.02},
}


def _interp2d(x2d, xp, fp):
    return np.interp(x2d.ravel(), xp, fp).reshape(x2d.shape)


def run_filter(S, cfg, n_seeds=128, n_particles=500, seeds=None):
    """returns preds (Sd, n_eval), log_lik (Sd,). bitexact per-seed PCG streams (exp011順)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs, lo, hi = S["gs"], S["lo"], S["hi"]
    dm_v = S["dm_v"]
    Sd, N = n_seeds, n_particles
    n = len(md_v)
    base = S["last_tvt"] + S["last_Z"]
    ar = np.arange(N) / N
    if seeds is None:
        seeds = list(range(Sd))

    mom = cfg["mom"]; vn = cfg["vn"]; pn = cfg["pn"]
    kappa = cfg["revert_kappa"]; target = cfg["revert_target"]
    motion = cfg["motion_dist"]; nscale = cfg["noise_scale"]

    if motion == "dhoriz":
        ir = S["ir_horiz"]; dist_v = S["dhoriz_v"]
    else:
        ir = S["ir"]; dist_v = dm_v

    if target == "ir":
        mu = ir
    elif target == "zero":
        mu = 0.0
    else:
        mu = None
    if target == "g":
        mu_g = S["mu_g_raw"] if cfg.get("mug_raw") else S["mu_g"]
    else:
        mu_g = None

    rngs = [np.random.default_rng(int(seeds[s])) for s in range(Sd)]

    def randn():  # (Sd,N), exp011 と同じ per-seed 順
        return np.stack([g.standard_normal(N) for g in rngs])

    ir_shrink = cfg.get("ir_shrink", 1.0)   # rank-2: 初期 dip seed のみ縮小(sh=1.0 で base bit一致)
    pos = base + 2.0 * randn()
    rate = ir_shrink * ir + 0.01 * randn()
    w = np.ones((Sd, N)) / N
    preds = np.empty((Sd, n))
    log_lik = np.zeros(Sd)

    for i in range(n):
        dm = dm_v[i]
        dist = dist_v[i]
        sc = np.sqrt(dm) if nscale == "sqrt_dm" else 1.0

        r_noise = randn()
        if target == "g":
            # flat-TVT attractor: retention=mom 据置、reversion 先を 0→mu_g(=flat rate dz/dm)
            rate = mom * rate + (1.0 - mom) * mu_g[i] + (vn * sc) * r_noise
        elif mu is not None:
            rate = mom * rate + kappa * (mu - rate) + (vn * sc) * r_noise
        else:
            rate = mom * rate + (vn * sc) * r_noise
        p_noise = randn()
        pos = pos + rate * dist + (pn * sc) * p_noise

        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]

        eg = _interp2d(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        avg_lk = (w * lk).sum(1)
        log_lik += np.log(np.maximum(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum(1, keepdims=True)
        w = np.where(ws > 0, w / ws, 1.0 / N)

        n_eff = 1.0 / (w ** 2).sum(1)
        mask = n_eff < RESAMP * N
        if mask.any():
            for s in np.nonzero(mask)[0]:
                cum = np.cumsum(w[s])
                u0 = rngs[s].uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + ar), 0, N - 1)
                pos[s] = pos[s][idx] + RP * rngs[s].standard_normal(N)
                rate[s] = rate[s][idx] + RR * rngs[s].standard_normal(N)
                w[s] = 1.0 / N

        preds[:, i] = (w * (pos - z_v[i])).sum(1)

    return preds, log_lik


def run_ens(S, cfg, n_seeds=128, n_particles=500, scale=5.0, seeds=None):
    preds, liks = run_filter(S, cfg, n_seeds=n_seeds, n_particles=n_particles, seeds=seeds)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    return (weights[:, None] * preds).sum(0)
