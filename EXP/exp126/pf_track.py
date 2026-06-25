"""
exp126 — 発散の「戻れなくなる点(point of no return)」と正解パスの到達可能性を調べるための計装PF。

pf_core / pf_instrument と同式・同ハイパラ(MOM/VN/PN/RP/RR/RESAMP)。単一seed・多粒子で、
各stepの粒子雲から以下を記録する:
  pred                : PF予測(重み付き平均TVT)
  q01..q99            : 粒子TVT分位(到達可能エンベロープ)
  mindist             : min_粒子 |tvt - true_tvt|  (真が雲に居るか)
  frac_near           : |tvt-true|<=NEAR の粒子割合(真モードの生存度)
  rate_mean/std       : dip 分布(物理的に動かせる範囲の指標)
  reach_lo/reach_hi   : 1step先までに到達しうる pos 由来 TVT の範囲(rate分布×dm)
オプション:
  inject_step/inject_frac : counterfactual。指定stepで粒子の一部を「真の pos・真の局所dip」に
                            置換(GR重み付け前)→以降は通常PF(GRのみ・追加チートなし)。
                            真パスを"残した"ら追従し続けるか(=ビーム探索で救えるか)を検証。
  cloud_steps             : 指定stepで粒子TVT配列をフル保存(可視化用)。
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
NEAR = 3.0


def setup(wid):
    hw, tw = pf.load_well(wid)
    if "TVT" not in hw.columns:
        return None
    S = P.setup(hw, tw)
    if S is None:
        return None
    # 真の局所dip(pos=TVT+Z 空間)。注入の教師。
    tvt_true, z_v, md_v = S["tvt_true"], S["z_v"], S["md_v"]
    last_pos = S["last_tvt"] + S["last_Z"]
    true_pos = tvt_true + z_v
    prev_pos = np.concatenate([[last_pos], true_pos[:-1]])
    prev_md = np.concatenate([[S["last_MD"]], md_v[:-1]])
    dmd = np.maximum(md_v - prev_md, 1.0)
    S["true_pos"] = true_pos
    S["true_local_dip"] = (true_pos - prev_pos) / dmd
    return S


def run_track(S, seed=0, n_part=1000, inject_step=None, inject_frac=0.3,
              inject_noise_pos=1.0, inject_noise_rate=0.005, cloud_steps=None):
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tvt_true, true_pos, true_dip = S["tvt_true"], S["true_pos"], S["true_local_dip"]
    n, N = S["n"], n_part
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N

    pred = np.empty(n); mindist = np.empty(n); frac_near = np.empty(n)
    rate_mean = np.empty(n); rate_std = np.empty(n); neff = np.empty(n)
    Q = np.empty((n, 7))   # 1,5,25,50,75,95,99
    reach_lo = np.empty(n); reach_hi = np.empty(n)
    clouds = {}
    cloud_set = set(cloud_steps or [])
    prev = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]

        # --- counterfactual injection(真パスを残す): GR重み付け前に一部粒子を真へ ---
        if inject_step is not None and i == inject_step:
            k = max(1, int(inject_frac * N))
            jidx = rng.choice(N, size=k, replace=False)
            pos[jidx] = (true_pos[i]) + inject_noise_pos * rng.standard_normal(k)
            rate[jidx] = true_dip[i] + inject_noise_rate * rng.standard_normal(k)
            tvt_p = np.clip(pos - z_v[i], lo, hi); pos = tvt_p + z_v[i]
            w[jidx] = w.mean()      # 注入粒子に均等な存在感
            w = w / w.sum()

        tvt_now = pos - z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        w = w * lk
        ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N

        neff[i] = 1.0 / (w ** 2).sum()
        # 記録(リサンプル前の posterior 雲)
        adist = np.abs(tvt_now - tvt_true[i])
        mindist[i] = adist.min()
        frac_near[i] = float((adist <= NEAR).mean())
        rate_mean[i] = float(np.dot(w, rate)); rate_std[i] = float(rate.std())
        Q[i] = np.percentile(tvt_now, [1, 5, 25, 50, 75, 95, 99])
        # 1step到達範囲(rate分布の端×dm; PNも少し): pos の次step移動の目安
        nxt = dm  # 近似: 次stepの dm をこの dm で代用
        reach_lo[i] = float((tvt_now + (rate.min()) * nxt).min())
        reach_hi[i] = float((tvt_now + (rate.max()) * nxt).max())
        if i in cloud_set:
            clouds[i] = dict(tvt=tvt_now.copy(), w=w.copy(), rate=rate.copy(),
                             true=float(tvt_true[i]), md=float(md_v[i]))

        if neff[i] < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        pred[i] = float(np.dot(w, pos - z_v[i]))
        prev = md_v[i]

    err = pred - tvt_true
    return dict(n=n, pred=pred, err=err, gap=np.abs(err), tvt_true=tvt_true,
                md_v=md_v, mindist=mindist, frac_near=frac_near, Q=Q,
                rate_mean=rate_mean, rate_std=rate_std, neff=neff,
                reach_lo=reach_lo, reach_hi=reach_hi, clouds=clouds)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def detect(r, REC=5.0, BIG=20.0, DIPMAX=0.08, NEAR_=NEAR):
    """発散の onset(最後に追従できていたstep)と PONR(物理的に戻れなくなるstep)を検出。
    big-miss でなければ None。
      onset = gap<=REC だった最後のstep(以降は終端まで平均 gap>REC)
      PONR  = onset 以降で初めて gap が「残りMDで閉じられる上限 DIPMAX*R」を超えるstep
    """
    gap = r["gap"]; md = r["md_v"]; n = r["n"]
    if n < 30 or gap.max() < BIG:
        return None
    ok = np.where(gap <= REC)[0]
    onset = int(ok[-1]) if len(ok) else 0
    if onset >= n - 5 or float(np.mean(gap[onset + 1:])) < REC:
        return None
    R = md[-1] - md
    reach = DIPMAX * np.maximum(R, 1.0)
    unrec = np.where((np.arange(n) > onset) & (gap > reach))[0]
    ponr = int(unrec[0]) if len(unrec) else n - 1
    # 真が雲を離れるstep(onset以降で初めて mindist>NEAR)
    left = np.where((np.arange(n) > onset) & (r["mindist"] > NEAR_))[0]
    leave = int(left[0]) if len(left) else n - 1
    return dict(
        n=n, onset=onset, ponr=ponr, leave=leave,
        onset_frac=onset / n, ponr_frac=ponr / n,
        lead_md=float(md[ponr] - md[onset]),
        leave_minus_onset_md=float(md[leave] - md[onset]),
        rmse=float(np.sqrt(np.mean(r["err"] ** 2))),
        maxgap=float(gap.max()), finalgap=float(gap[-1]),
        mindist_onset=float(r["mindist"][onset]),
        mindist_ponr=float(r["mindist"][ponr]),
        frac_near_onset=float(r["frac_near"][onset]),
    )
