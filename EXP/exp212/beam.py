"""
exp212 beam-family (backbone クラス = 離散 MAP)。設計WF synthesis 準拠。

★A_beam_perrow (軸A 単独, THE key arm):
  PF と **同一の生成モデル**上の per-row (pos,rate) Viterbi/beam を MAP 出力で解く。
  transition = PF そのもの: rate'~N(MOM*rate, VN), pos'~N(pos+rate'*dm, PN)。
  emission = 同一 Gaussian-capped (gr-typewellGR(tvt))/gs。init spread も PF に一致。
  → readout(事後平均 vs argmax経路)だけが base と違う=軸A を清く分離。
  (mc_argmax=across-seed argmax とは別物。あれは confound probe=A_lite)

full_backbone (A+B+C): セグメント(h_len,ΔTVT)格子 beam + Cauchy = 別途 seg_beam。

standalone RMSE が健全帯(base±1.5ft, full は base 未満へ)であること・grid 収束を確認して
初めて ρ を信用する(壊れ beam の偽低ρ回避)。
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import MOM, VN, PN  # noqa


def _emis_neg(gr_i, tvt, tw_tvt, tw_gr, gs, use_cauchy):
    eg = np.interp(tvt, tw_tvt, tw_gr)
    d = (gr_i - eg) / gs
    if use_cauchy:
        return np.log1p(d * d)                 # Cauchy neg-log
    return 0.5 * np.minimum(d * d, 600.0)      # Gaussian-capped neg-log (PF 同一)


def beam_perrow(S, use_cauchy=0, K=1500, n_g=17, g_span=4.0,
                pos_bucket=0.25, rate_bucket=0.002):
    """軸A: PF 生成モデル上の per-row (pos,rate) Viterbi beam, MAP 出力。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs, lo, hi = S["gs"], S["lo"], S["hi"]
    last_tvt, last_Z, last_MD, ir = S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    n = len(md_v)
    g = np.linspace(-g_span, g_span, n_g)          # standard-normal quantile grid
    g_cost = 0.5 * g * g                            # transition neg-logprob

    # init cloud: pos0=base±2(5pts), rate0=ir±0.01(5pts), PF init spread に一致
    base = last_tvt + last_Z
    p0 = base + 2.0 * np.linspace(-2, 2, 5)
    r0 = ir + 0.01 * np.linspace(-2, 2, 5)
    P, R = np.meshgrid(p0, r0)
    pos = P.ravel(); rate = R.ravel()
    cost = 0.5 * ((pos - base) / 2.0) ** 2 + 0.5 * ((rate - ir) / 0.01) ** 2

    back_parent = np.empty((n, K), np.int32)
    back_pos = np.empty((n, K), np.float64)
    prevMD = last_MD
    for i in range(n):
        dm = md_v[i] - prevMD
        if dm < 1.0:
            dm = 1.0
        H = len(pos)
        rate_ch = MOM * rate[:, None] + VN * g[None, :]        # (H, n_g)
        pos_ch = pos[:, None] + rate_ch * dm
        tvt = np.clip(pos_ch - z_v[i], lo, hi)
        pos_ch = tvt + z_v[i]
        ce = _emis_neg(gr_v[i], tvt.ravel(), tw_tvt, tw_gr, gs, use_cauchy).reshape(H, -1)
        cc = cost[:, None] + g_cost[None, :] + ce
        cand_cost = cc.ravel()
        cand_pos = pos_ch.ravel()
        cand_rate = rate_ch.ravel()
        cand_par = np.repeat(np.arange(H), rate_ch.shape[1])
        # Viterbi merge: (pos,rate) バケットごと min-cost path のみ残す
        key = (np.round(cand_pos / pos_bucket).astype(np.int64) << 24) + \
            np.round(cand_rate / rate_bucket).astype(np.int64)
        order = np.argsort(cand_cost, kind="stable")
        _, first = np.unique(key[order], return_index=True)
        keep = order[first]                                    # 各バケット min-cost
        if len(keep) > K:
            keep = keep[np.argpartition(cand_cost[keep], K)[:K]]
        pos = cand_pos[keep]; rate = cand_rate[keep]; cost = cand_cost[keep]
        m = len(keep)
        back_parent[i, :m] = cand_par[keep]
        back_pos[i, :m] = pos
        if m < K:
            back_parent[i, m:] = -1
        prevMD = md_v[i]

    pred = np.empty(n)
    j = int(np.argmin(cost))
    for i in range(n - 1, -1, -1):
        pred[i] = back_pos[i, j] - z_v[i]
        j = int(back_parent[i, j])
        if j < 0:
            j = 0
    return pred


def seg_beam(S, use_cauchy=1, K=256, n_rate=21, rate_span=0.01, sig_r=0.003, seg_cost=6.0):
    """full_backbone (A+C, +B if cauchy): TVT空間の区分線形 MAP beam。
    row 単位で「continue(rate維持=無料) / break(rate 再抽選=seg_cost+persistence)」の離散DP。
    ★注: 純 MAP over segments は GR alias を追って発散する(writeup 9.99 には未到達=別prior要)。
    init rate は 0 中心(評価ゾーン TVT≈flat)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs, lo, hi = S["gs"], S["lo"], S["hi"]
    last_tvt, last_MD = S["last_tvt"], S["last_MD"]
    n = len(md_v)
    rate_grid = np.linspace(-rate_span, rate_span, n_rate)
    K_ = K
    pos = np.full(n_rate, last_tvt, float)     # TVT空間(Z引かない=writeup ΔTVTセグメント)
    rate = rate_grid.copy()                     # init rate 0中心(eval TVT flat)
    cost = 0.5 * (rate / sig_r) ** 2
    back_parent = np.empty((n, max(K_, 4 * n_rate)), np.int32)
    back_pos = np.empty((n, max(K_, 4 * n_rate)), np.float64)
    prevMD = last_MD
    for i in range(n):
        dm = md_v[i] - prevMD
        if dm < 1.0:
            dm = 1.0
        H = len(pos)
        # continue (rate 維持, 無料)
        cont_pos = pos + rate * dm
        cont_rate = rate
        cont_cost = cost.copy()
        cont_par = np.arange(H)
        # break (rate を grid から, seg_cost + persistence)
        br_rate = (rate[:, None] + rate_grid[None, :]).ravel()
        br_par = np.repeat(np.arange(H), n_rate)
        br_pos = pos[br_par] + br_rate * dm
        br_cost = cost[br_par] + seg_cost + 0.5 * ((br_rate - rate[br_par]) / sig_r) ** 2
        c_pos = np.concatenate([cont_pos, br_pos])
        c_rate = np.concatenate([cont_rate, br_rate])
        c_cost = np.concatenate([cont_cost, br_cost])
        c_par = np.concatenate([cont_par, br_par])
        tvt = np.clip(c_pos, lo, hi)
        c_pos = tvt
        c_cost = c_cost + _emis_neg(gr_v[i], tvt, tw_tvt, tw_gr, gs, use_cauchy)
        if len(c_cost) > K_:
            keep = np.argpartition(c_cost, K_)[:K_]
        else:
            keep = np.arange(len(c_cost))
        pos = c_pos[keep]; rate = c_rate[keep]; cost = c_cost[keep]
        m = len(keep)
        back_parent[i, :m] = c_par[keep]
        back_pos[i, :m] = pos
        if m < back_parent.shape[1]:
            back_parent[i, m:] = -1
        prevMD = md_v[i]
    pred = np.empty(n)
    j = int(np.argmin(cost))
    for i in range(n - 1, -1, -1):
        pred[i] = back_pos[i, j]
        j = int(back_parent[i, j])
        if j < 0:
            j = 0
    return pred


def run_all(S):
    return {
        "A_beam_perrow": beam_perrow(S, use_cauchy=0),        # 軸A 単独
        "full_backbone": seg_beam(S, use_cauchy=1),           # A+B+C
        "full_backbone_gauss": seg_beam(S, use_cauchy=0),     # A+C (Cauchy 抜き)
    }


if __name__ == "__main__":
    from pf_common import prep_well, list_train_wells
    import time
    wells = list_train_wells()[:40]
    fns = {"A_beam_perrow": lambda S: beam_perrow(S, 0),
           "full_backbone": lambda S: seg_beam(S, 1),
           "full_backbone_gauss": lambda S: seg_beam(S, 0)}
    sse = {k: 0.0 for k in list(fns) + ["persist"]}
    npt = 0; t0 = time.time()
    for wid in wells:
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        t = S["true"]; npt += len(t)
        for k, f in fns.items():
            sse[k] += np.sum((t - f(S)) ** 2)
        sse["persist"] += np.sum((t - S["last_tvt"]) ** 2)
    print("standalone sanity (n=%d wells, %d pts, %.0fs):" % (len(wells), npt, time.time() - t0))
    for k in sse:
        print("  %-20s RMSE %.3f" % (k, np.sqrt(sse[k] / npt)))
