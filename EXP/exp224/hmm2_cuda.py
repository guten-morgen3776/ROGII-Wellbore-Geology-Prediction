"""
exp224 v2: exp223 HMM forward-backward を numba.cuda 融合カーネルで高速化(PF流儀 = exp180/181)。

設計:
- 井をバッチ [B,P,R]。時刻T のみ逐次(kernel-per-step)。各ステップの P×R 格子更新を全スレッド並列。
- ★forward/backward とも「1ステップ=1融合カーネル」: 出力セル(p2,r2)ごとに 15項(5 pos-tap × 3 rate)を
  直接 gather して logsumexp(中間 tmp バッファ不要=launch/mem 最小)。PF が 1井=1スレッドで T ループを1カーネルに
  畳んだのと同趣旨(HMMは格子 reduction のため kernel-per-step だが融合で launch を最小化)。
- ragged T = 恒等パッド(短井の余剰ステップ無害化), ragged P = per-well Pw マスク。テーブルは f64→f32、メッセージ f32。
- ALPHA[T+1,B,P,R]: ALPHA[0]=init, ALPHA[s+1]=forward step s。marginal(index t)は ALPHA[t+1]+beta[t]。

実速度・full-773 CV等価は Kaggle T4 で測る(ローカルNVIDIA無し)。カーネル論理は verify_cuda.py が
小さな合成ケースで numpy 参照と CUDASIM 突合して検証。
"""
import numpy as np
from numba import cuda
import math

NEG = np.float32(-1.0e18)

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)


def _batch_arrays(S_list):
    """S_list(prep dict list)から batched numpy 配列 + A0 を組む(torch _fb_torch_batch と同一構成)。"""
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    # ★rates は井ごと(span=max(rate_span,|ir|+0.04) が ir 依存, 773中27井で 0.11/0.12)。
    #   A0 の rate 事前は必ず S["rates"] を使う(先頭井の格子を流用すると初期dipが誤セルに載る)。

    em = np.zeros((B, T_max, P_max), np.float32)
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int32)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    A0 = np.full((B, P_max, R), NEG, np.float32)
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0.astype(np.int32); LP[b] = lpp
        em[b, :, Pw[b]:] = NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        # init A0[p,r]
        pcol = np.arange(Pw[b])
        dpos = (pcol - S["start_p"]) * sp
        lp0 = -0.5 * (dpos / start_sig) ** 2
        skip = lp0 < -60.0
        rterm = -0.5 * ((S["rates"].astype(np.float64) - S["r0"]) / r0_sig) ** 2  # [R] ★井ごとの rates
        a0 = lp0[:, None] + rterm[None, :]
        a0[skip, :] = NEG
        A0[b, :Pw[b], :] = a0.astype(np.float32)
    return dict(em=em, LM=LM, B0=B0, LP=LP, grid=grid, A0=A0,
                Pw=np.array(Pw, np.int32), Tw=Tw, B=B, T_max=T_max, P_max=P_max, R=R, lam=np.float32(lam))


# ======================= CUDA kernels =======================
@cuda.jit
def _fwd_kernel(ALPHA, s, LM, B0, LP, em, Pw, lam):
    """ALPHA[s] -> ALPHA[s+1]。cur[b,p2,r2] = lam*em[b,s,p2] + logsumexp_{k,r}(ALPHA[s,b,p1,r]+logM[b,s,r,r2]+lp[b,s,r2,k]),
    p1 = p2-(b0-2+k), r in {r2-1,r2,r2+1}。"""
    idx = cuda.grid(1)
    B, P, R = ALPHA.shape[1], ALPHA.shape[2], ALPHA.shape[3]
    if idx >= B * P * R:
        return
    b = idx // (P * R); rem = idx - b * (P * R); p2 = rem // R; r2 = rem - p2 * R
    pw = Pw[b]
    if p2 >= pw:
        ALPHA[s + 1, b, p2, r2] = NEG
        return
    b0 = B0[b, s, r2]
    m = NEG
    for k in range(5):
        p1 = p2 - (b0 - 2 + k)
        if p1 < 0 or p1 >= pw:
            continue
        lpk = LP[b, s, r2, k]
        for rr in range(r2 - 1, r2 + 2):
            if rr < 0 or rr >= R:
                continue
            v = ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk
            if v > m:
                m = v
    if m <= -5.0e17:
        ALPHA[s + 1, b, p2, r2] = NEG
        return
    ss = 0.0
    for k in range(5):
        p1 = p2 - (b0 - 2 + k)
        if p1 < 0 or p1 >= pw:
            continue
        lpk = LP[b, s, r2, k]
        for rr in range(r2 - 1, r2 + 2):
            if rr < 0 or rr >= R:
                continue
            ss += math.exp(ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk - m)
    ALPHA[s + 1, b, p2, r2] = m + math.log(ss) + lam * em[b, s, p2]


@cuda.jit
def _bwd_kernel(beta_in, beta_out, t, LM, B0, LP, em, Pw, lam):
    """bcur[b,p,r] = logsumexp_{r2,k}( logM[b,t,r,r2] + lp[b,t,r2,k] + lam*em[b,t,p2] + beta_in[b,p2,r2] ),
    p2 = p+(b0[r2]-2+k), r2 in {r-1,r,r+1}。beta_out=bcur。"""
    idx = cuda.grid(1)
    B, P, R = beta_in.shape
    if idx >= B * P * R:
        return
    b = idx // (P * R); rem = idx - b * (P * R); p = rem // R; r = rem - p * R
    pw = Pw[b]
    if p >= pw:
        beta_out[b, p, r] = NEG
        return
    m = NEG
    for r2 in range(r - 1, r + 2):
        if r2 < 0 or r2 >= R:
            continue
        lmv = LM[b, t, r, r2]
        b0 = B0[b, t, r2]
        for k in range(5):
            p2 = p + (b0 - 2 + k)
            if p2 < 0 or p2 >= pw:
                continue
            v = lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2]
            if v > m:
                m = v
    if m <= -5.0e17:
        beta_out[b, p, r] = NEG
        return
    ss = 0.0
    for r2 in range(r - 1, r + 2):
        if r2 < 0 or r2 >= R:
            continue
        lmv = LM[b, t, r, r2]
        b0 = B0[b, t, r2]
        for k in range(5):
            p2 = p + (b0 - 2 + k)
            if p2 < 0 or p2 >= pw:
                continue
            ss += math.exp(lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2] - m)
    beta_out[b, p, r] = m + math.log(ss)


@cuda.jit
def _logjoint_kernel(ALPHA, ai, beta, logjoint, Pw):
    """logjoint[b,p] = logsumexp_r( ALPHA[ai,b,p,r] + beta[b,p,r] )。p>=Pw は NEG。"""
    idx = cuda.grid(1)
    B, P = logjoint.shape
    R = beta.shape[2]
    if idx >= B * P:
        return
    b = idx // P; p = idx - b * P
    if p >= Pw[b]:
        logjoint[b, p] = NEG
        return
    m = NEG
    for r in range(R):
        v = ALPHA[ai, b, p, r] + beta[b, p, r]
        if v > m:
            m = v
    ss = 0.0
    for r in range(R):
        ss += math.exp(ALPHA[ai, b, p, r] + beta[b, p, r] - m)
    logjoint[b, p] = m + math.log(ss)


@cuda.jit
def _readout_kernel(logjoint, grid, mean_out, var_out, ti, Pw):
    """1スレッド=1井。softmax_p(logjoint)・加重平均/分散 → mean_out[ti,b], var_out[ti,b]。"""
    b = cuda.grid(1)
    if b >= logjoint.shape[0]:
        return
    pw = Pw[b]
    m = NEG
    for p in range(pw):
        if logjoint[b, p] > m:
            m = logjoint[b, p]
    Z = 0.0
    for p in range(pw):
        Z += math.exp(logjoint[b, p] - m)
    s1 = 0.0; s2 = 0.0
    for p in range(pw):
        w = math.exp(logjoint[b, p] - m) / Z
        g = grid[b, p]
        s1 += w * g; s2 += w * g * g
    mean_out[ti, b] = s1
    var_out[ti, b] = s2 - s1 * s1


# ======================= host driver =======================
def run_batch_cuda(S_list, tpb=128):
    A = _batch_arrays(S_list)
    B, T, P, R = A["B"], A["T_max"], A["P_max"], A["R"]
    # ALPHA[0]=init, ALPHA[s+1]=forward step s(1..T は全て kernel が書く)。
    # ★ホスト側に (T+1,B,P,R) を確保して丸ごと H2D すると、**未初期化の ~8GB を毎バケット転送**する
    #   (773井1configで ~940GB の PCIe トラフィック + ホスト RSS 8GB スパイク)。
    #   device 上で確保し、A0 スライスだけ転送する。数値は完全に同一(t>=1 は必ず上書きされる)。
    try:
        d_alpha = cuda.device_array((T + 1, B, P, R), np.float32)
        d_alpha[0].copy_to_device(np.ascontiguousarray(A["A0"]))
    except Exception:   # 万一の numba API 差異でも 8h ラン全体を落とさない
        ALPHA = np.empty((T + 1, B, P, R), np.float32)
        ALPHA[0] = A["A0"]
        d_alpha = cuda.to_device(ALPHA)
    d_LM = cuda.to_device(A["LM"]); d_B0 = cuda.to_device(A["B0"]); d_LP = cuda.to_device(A["LP"])
    d_em = cuda.to_device(A["em"]); d_grid = cuda.to_device(A["grid"]); d_Pw = cuda.to_device(A["Pw"])
    d_beta = cuda.to_device(np.zeros((B, P, R), np.float32))
    d_beta2 = cuda.device_array((B, P, R), np.float32)
    d_lj = cuda.device_array((B, P), np.float32)
    d_mean = cuda.device_array((T, B), np.float32)
    d_var = cuda.device_array((T, B), np.float32)
    lam = A["lam"]
    ncell = B * P * R; blk = (ncell + tpb - 1) // tpb
    nbp = B * P; blk2 = (nbp + tpb - 1) // tpb
    blkB = (B + tpb - 1) // tpb

    for s in range(T):
        _fwd_kernel[blk, tpb](d_alpha, s, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
    # marginal at T-1: ALPHA[T] + beta0
    _logjoint_kernel[blk2, tpb](d_alpha, T, d_beta, d_lj, d_Pw)
    _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, T - 1, d_Pw)
    cur, nxt = d_beta, d_beta2
    for t in range(T - 1, 0, -1):
        _bwd_kernel[blk, tpb](cur, nxt, t, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
        cur, nxt = nxt, cur
        _logjoint_kernel[blk2, tpb](d_alpha, t, cur, d_lj, d_Pw)   # ALPHA[t] + beta[t-1]
        _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, t - 1, d_Pw)

    mean = d_mean.copy_to_host(); var = d_var.copy_to_host()
    std = np.sqrt(np.maximum(var, 0.0))
    Tw = A["Tw"]
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, tpb=128, **cfg):
    preps = []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S)
    if not preps:
        return {}
    res = run_batch_cuda(preps, tpb=tpb)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out
