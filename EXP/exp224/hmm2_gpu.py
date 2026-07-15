"""
exp224: exp223 の HMM forward-backward スムーサーを PyTorch でベクトル化(MPS ローカル / CUDA Kaggle 両対応)。

方針(GPU化がPFと同様に可能な理由):
- P(位置格子)は band_pad=150/step0.20 支配で全wellほぼ一定 =1502 → 格子は [B,P,R] で P パディング不要。
- 各時刻の更新は「rate混合(帯行列 log-matmul)」+「位置シフト(5-tap gather+logsumexp)」+ emission の
  密ステンシル演算 → GPUで格子(P×R≈6万セル)を一括並列。時刻Tのみ逐次。
- 遷移テーブル(logM, b0, lp)は格子値に依らず t だけの関数 → 前計算。

v0(このファイル): B=1、alpha[T,P,R] 全保持(1-2.5GB, MPS/T4で可)。CPU hmm2 と CV等価を検証する土台。
数値: メッセージは f32(CPU と同じ)、テーブルは numpy f64 で作り f32 化(CPU=「f32メッセージ+f64スカラ」に一致)。
"""
import numpy as np
import torch

NEG = -1.0e18


def _prep(hw, tw, step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
          df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
          r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero"):
    """run_hmm2(hmm2_cpu) の numpy 前処理を逐語再現し、FB に渡す配列/定数を返す。"""
    # ★sigma_mode は "std"(a=1,b=0 の無較正 + gs=std)しか実装していない。
    #   "mad"(affine 較正)を渡しても黙って std で走るため、sweep が「振ったつもりで振れていない」事故になる。
    if sigma_mode != "std":
        raise NotImplementedError(f'_prep は sigma_mode="std" のみ実装(渡された値: {sigma_mode!r})。'
                                  'affine 較正版が要るなら hmm2_cpu.run_hmm2 の mad 分岐を移植すること')
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return None

    # --- prefix_stats(GR affine + ir) と gs(sigma_mode="std") ---
    ktvt = kn["TVT_input"].to_numpy(float)
    tw_at_k = np.interp(ktvt, tw_tvt, tw_gr)
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dzz = np.diff(tail["Z"].values); dmm = np.diff(tail["MD"].values)
    m = dmm > 0
    ir = float(np.median((dt + dzz)[m] / dmm[m])) if m.sum() >= 3 else 0.0

    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10., 60.))
    a_use, b_use = 1.0, 0.0

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - band_pad)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + band_pad)
    grid = np.arange(gmin, gmax + step, step)
    gr_grid = a_use * np.interp(grid, tw_tvt, tw_gr) + b_use

    md = ev["MD"].to_numpy(float)
    z = ev["Z"].to_numpy(float)
    gr = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)[ev.index]
    dm = np.maximum(np.diff(np.concatenate([[float(last["MD"])], md])), 1.0)
    dz = np.diff(np.concatenate([[float(last["Z"])], z]))

    zsc = (gr[:, None] - gr_grid[None, :]) / gs
    if emission == "t":
        em = (-0.5 * (df + 1.0) * np.log1p(zsc ** 2 / df)).astype(np.float32)
    else:
        em = (-0.5 * np.minimum(zsc ** 2, 600.0)).astype(np.float32)

    if rate_center == "zero":
        span = max(rate_span, abs(ir) + 0.04)
        rates = np.linspace(-span, span, n_rates)
    else:
        span = rate_span
        rates = ir + np.linspace(-span, span, n_rates)
    start_p = float((last_tvt - gmin) / step)

    return dict(em=em, dm=dm, dz=dz, grid=grid.astype(np.float64), rates=rates.astype(np.float64),
                sp=float(step), sig_r=float(sig_r), sig_p=float(sig_p), start_p=start_p,
                start_sig=float(start_sig), r0=float(ir), r0_sig=float(r0_sig), lam=float(lam),
                mom=float(mom), ev_index=ev.index.values, n_full=len(hw),
                tvt_input=hw["TVT_input"].to_numpy(float))


def _build_tables(S):
    """遷移テーブル logM_all[T,R,R], b0_all[T,R], lp_all[T,R,5] を numpy(f64)で前計算。
    CPU _hmm2_fb の per-step lrk / b0 / lp と数式一致(OU の tot>0.9 クリップ, spe 床込み)。"""
    dm, dz, rates = S["dm"], S["dz"], S["rates"]
    sp, sig_r, sig_p, mom = S["sp"], S["sig_r"], S["sig_p"], S["mom"]
    T, R = len(dm), len(rates)
    sr = rates[1] - rates[0]
    logM = np.full((T, R, R), NEG, np.float64)
    b0 = np.zeros((T, R), np.int64)
    lp = np.zeros((T, R, 5), np.float64)
    ridx = np.arange(R)
    for t in range(T):
        v_r = (sig_r * np.sqrt(dm[t]) / sr) ** 2
        m_r = -(1.0 - mom) * rates * dm[t] / sr            # [R]
        pp = 0.5 * (v_r + m_r); pm = 0.5 * (v_r - m_r)
        pp = np.maximum(pp, 1e-12); pm = np.maximum(pm, 1e-12)
        tot = pp + pm
        big = tot > 0.9
        pp = np.where(big, pp * 0.9 / tot, pp)
        pm = np.where(big, pm * 0.9 / tot, pm)
        mid = 1.0 - pp - pm
        # logM[r, r+1]=log(pp)  ; logM[r,r]=log(mid) ; logM[r,r-1]=log(pm)
        up = ridx[:-1]      # r with r+1 valid
        logM[t, up, up + 1] = np.log(pp[up])
        logM[t, ridx, ridx] = np.log(mid)
        dn = ridx[1:]       # r with r-1 valid
        logM[t, dn, dn - 1] = np.log(pm[dn])
        # position
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        mu = rates * dm[t] - dz[t]                          # [R]
        b0t = np.floor(mu / sp + 0.5).astype(np.int64)      # [R]
        k = np.arange(5)
        d = (b0t[:, None] - 2 + k[None, :]) * sp - mu[:, None]   # [R,5]
        lpt = -0.5 * (d / spe) ** 2
        lpt = lpt - _lse_np(lpt, axis=1, keepdims=True)     # normalize over k
        b0[t] = b0t; lp[t] = lpt
    return logM, b0, lp


def _lse_np(a, axis, keepdims=False):
    mx = np.max(a, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _fb_torch(S, logM_all, b0_all, lp_all, device):
    """B=1 forward-backward。alpha[T,P,R] 全保持。mean[T] を返す。"""
    dev = torch.device(device)
    f32 = torch.float32
    em = torch.from_numpy(S["em"]).to(dev, f32)              # [T,P]
    grid = torch.from_numpy(S["grid"]).to(dev, f32)          # [P]
    rates = S["rates"]
    T, P = em.shape
    R = len(rates)
    lam = S["lam"]
    logM = torch.from_numpy(logM_all).to(dev, f32)           # [T,R,R]
    b0 = torch.from_numpy(b0_all).to(dev)                    # [T,R] long
    lp = torch.from_numpy(lp_all).to(dev, f32)               # [T,R,5]

    p_idx = torch.arange(P, device=dev).view(P, 1, 1)        # [P,1,1]
    koff = torch.arange(5, device=dev).view(1, 1, 5)         # [1,1,5]

    # --- init A0[P,R] ---
    dpos = (torch.arange(P, device=dev, dtype=f32) - S["start_p"]) * S["sp"]
    lp0 = -0.5 * (dpos / S["start_sig"]) ** 2                # [P]
    skip = lp0 < -60.0
    rate_term = -0.5 * ((torch.from_numpy(rates).to(dev, f32) - S["r0"]) / S["r0_sig"]) ** 2  # [R]
    A = lp0[:, None] + rate_term[None, :]                    # [P,R]
    A = torch.where(skip[:, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T, P, R), device=dev, dtype=f32)

    # ---------- forward ----------
    for t in range(T):
        # rate mix: tmp[p,r2] = logsumexp_r (A[p,r] + logM[t,r,r2])
        tmp = torch.logsumexp(A.unsqueeze(-1) + logM[t].unsqueeze(0), dim=1)   # [P,R]
        # position shift: src p1 = p2 - (b0-2+k)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src = p_idx - shifts                                 # [P,R,5]
        valid = (src >= 0) & (src < P)
        src_cl = src.clamp(0, P - 1)
        gathered = torch.gather(tmp.unsqueeze(-1).expand(P, R, 5), 0, src_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)                  # + lp[r2,k]
        val = val.masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=2) + lam * em[t].unsqueeze(-1)          # [P,R]
        A = cur
        alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty(T, device=dev, dtype=f32)
    beta = torch.zeros((P, R), device=dev, dtype=f32)
    logjoint = torch.logsumexp(alpha[T - 1] + beta, dim=-1)  # [P]
    mean[T - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()
    for t in range(T - 1, 0, -1):
        contrib = lam * em[t].unsqueeze(-1) + beta           # [P,R] (em at p2)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src2 = p_idx + shifts                                # [P,R,5] p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < P)
        src2_cl = src2.clamp(0, P - 1)
        gathered = torch.gather(contrib.unsqueeze(-1).expand(P, R, 5), 0, src2_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)
        val = val.masked_fill(~valid, NEG)
        btmp = torch.logsumexp(val, dim=2)                   # [P,R]
        # rate: bcur[p,r] = logsumexp_r2 (btmp[p,r2] + logM[t,r,r2])
        bcur = torch.logsumexp(btmp.unsqueeze(1) + logM[t].unsqueeze(0), dim=2)     # [P,R]
        beta = bcur
        logjoint = torch.logsumexp(alpha[t - 1] + beta, dim=-1)
        mean[t - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()

    return mean.detach().to("cpu").numpy().astype(np.float64)


def run_hmm2_gpu(hw, tw, device="mps", **cfg):
    S = _prep(hw, tw, **cfg)
    out = hw["TVT_input"].to_numpy(float).copy()
    if S is None:
        return dict(pred=out)
    logM_all, b0_all, lp_all = _build_tables(S)
    mean = _fb_torch(S, logM_all, b0_all, lp_all, device)
    out[S["ev_index"]] = mean
    return dict(pred=out, mean_eval=mean, ev_index=S["ev_index"])


# =====================================================================
# v1: batched forward-backward (ragged T via identity-pad, ragged P via per-well Pw mask)
# =====================================================================
def _identity_pad_tables(S, T_max, R):
    """1井の実テーブル(_build_tables)を T_max まで恒等遷移で右パッド。
    恒等ステップ: rate=対角のみ0, pos=k2(shift0)のみ0, em=0 → メッセージ不変(短井の余剰ステップを無害化)。"""
    logM, b0, lp = _build_tables(S)               # [Tw,R,R],[Tw,R],[Tw,R,5]
    Tw = logM.shape[0]
    LM = np.full((T_max, R, R), NEG, np.float64)
    LM[:Tw] = logM
    if Tw < T_max:
        idx = np.arange(R)
        LM[Tw:, idx, idx] = 0.0                    # identity rate kernel
    B0 = np.zeros((T_max, R), np.int64); B0[:Tw] = b0
    LP = np.full((T_max, R, 5), NEG, np.float64); LP[:Tw] = lp
    if Tw < T_max:
        LP[Tw:, :, 2] = 0.0                        # delta at k=2 => shift 0
    return LM, B0, LP, Tw


def _fb_torch_batch(S_list, device):
    """B井を一括で forward-backward。各井の mean(長さ Tw)を list で返す。alpha[T_max,B,P_max,R] 全保持。"""
    dev = torch.device(device); f32 = torch.float32
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]

    em = np.zeros((B, T_max, P_max), np.float32)   # 0=時刻パッド(emission無), 位置パッドは後で NEG
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int64)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    start_p = np.zeros(B, np.float32); r0 = np.zeros(B, np.float32)
    rates_np = np.empty((B, R), np.float64)        # ★rates は井ごと(span=max(rate_span,|ir|+0.04))
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0; LP[b] = lpp
        em[b, :, Pw[b]:] = NEG                      # 位置パッド(p>=Pw)は全 t で NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        start_p[b] = S["start_p"]; r0[b] = S["r0"]
        rates_np[b] = S["rates"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    rates = torch.from_numpy(rates_np).to(dev, f32)   # [B,R]

    em = torch.from_numpy(em).to(dev, f32)         # [B,T,P]
    LM = torch.from_numpy(LM).to(dev, f32)         # [B,T,R,R]
    B0 = torch.from_numpy(B0).to(dev)              # [B,T,R]
    LP = torch.from_numpy(LP).to(dev, f32)         # [B,T,R,5]
    grid = torch.from_numpy(grid).to(dev, f32)     # [B,P]
    Pw_t = torch.tensor(Pw, device=dev).view(B, 1, 1, 1)
    p_idx = torch.arange(P_max, device=dev).view(1, P_max, 1, 1)
    koff = torch.arange(5, device=dev).view(1, 1, 1, 5)

    # init A0[B,P,R]
    pcol = torch.arange(P_max, device=dev, dtype=f32).view(1, P_max)
    dpos = (pcol - torch.from_numpy(start_p).to(dev, f32).view(B, 1)) * sp      # [B,P]
    lp0 = -0.5 * (dpos / start_sig) ** 2
    skip = lp0 < -60.0
    rate_term = -0.5 * ((rates - torch.from_numpy(r0).to(dev, f32).view(B, 1)) / r0_sig) ** 2  # [B,R] ★per-well rates
    A = lp0[:, :, None] + rate_term[:, None, :]                                 # [B,P,R]
    ppad = torch.arange(P_max, device=dev).view(1, P_max) >= Pw_t.view(B, 1)    # [B,P]
    A = torch.where((skip | ppad)[:, :, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T_max, B, P_max, R), device=dev, dtype=f32)

    def pos_gather(src_field, b0t, add_field):
        """src_field[B,P,R] を per-column shift で 5-tap gather。add_field[B,P] を最後に足す。forward用(src=p2-shift)。"""
        shifts = b0t.view(B, 1, R, 1) - 2 + koff              # [B,1,R,5]
        src = p_idx - shifts                                  # [B,P,R,5]
        valid = (src >= 0) & (src < Pw_t)
        src_cl = src.clamp(0, P_max - 1)
        g = torch.gather(src_field.unsqueeze(-1).expand(B, P_max, R, 5), 1, src_cl)
        return g, valid

    # ---------- forward ----------
    for t in range(T_max):
        tmp = torch.logsumexp(A.unsqueeze(-1) + LM[:, t].unsqueeze(1), dim=2)   # [B,P,R]
        g, valid = pos_gather(tmp, B0[:, t], None)
        val = (g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=3) + lam * em[:, t].unsqueeze(-1)        # [B,P,R]
        A = cur; alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty((T_max, B), device=dev, dtype=f32)
    var = torch.empty((T_max, B), device=dev, dtype=f32)

    def readout(t, beta):
        lj = torch.logsumexp(alpha[t] + beta, dim=-1)         # [B,P]
        w = torch.softmax(lj, dim=-1)                         # [B,P]
        m = (w * grid).sum(-1)
        v = (w * grid ** 2).sum(-1) - m ** 2
        mean[t] = m; var[t] = v

    beta = torch.zeros((B, P_max, R), device=dev, dtype=f32)
    readout(T_max - 1, beta)
    for t in range(T_max - 1, 0, -1):
        contrib = lam * em[:, t].unsqueeze(-1) + beta         # [B,P,R]
        shifts = B0[:, t].view(B, 1, R, 1) - 2 + koff         # [B,1,R,5]
        src2 = p_idx + shifts                                 # p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < Pw_t)
        src2_cl = src2.clamp(0, P_max - 1)
        g = torch.gather(contrib.unsqueeze(-1).expand(B, P_max, R, 5), 1, src2_cl)
        btmp = torch.logsumexp((g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG), dim=3)  # [B,P,R]
        bcur = torch.logsumexp(btmp.unsqueeze(2) + LM[:, t].unsqueeze(1), dim=3)             # [B,P,R]
        beta = bcur
        readout(t - 1, beta)

    mean = mean.detach().to("cpu").numpy()
    std = np.sqrt(np.maximum(var.detach().to("cpu").numpy(), 0.0))
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, device="mps", **cfg):
    """[(wid,hw,tw),...] を一括処理。 {wid: dict(pred, mean_eval, std_eval, ev_index)} を返す。"""
    preps, keep = [], []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S); keep.append(wid)
    if not preps:
        return {}
    res = _fb_torch_batch(preps, device)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out
