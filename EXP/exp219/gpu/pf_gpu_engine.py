"""
exp219 GPU — exp219 blend の PF系統(base / stiff / combined / cseg)を numba.cuda batched に移植。

- **momentum 系(base/stiff/combined)** = exp180/exp184 の GPU fused kernel を verbatim 継承
  (1 block=1 seed, 1 thread=1 particle, xoroshiro128p, TPB=512, f32 モード=pos fp64/尤度 fp32/cap120)。
  - base   : exp184 base と bit 一致(Kaggle 実測 10.8123 = exp181)。
  - stiff  : base の process noise を pn_mult(=0.7)倍(VN/PN/RP/RR のみ, MOM 不変)= exp201/exp211 stiff の GPU 版。
  - combined: 自ビルド×型井 ramp 参照(REF=1)= exp184 combined と同軸。
- **cseg(区分線形セグメント SMC)** = exp212 seg_pf の dynamics(pos, r=dip, md_rem; 境界で r 再抽選+
  LogNormal 長; 境界間 r 凍結で直進)を **新規 CUDA kernel** に移植。emission/resample/readout は base と同一。

★RNG が numba MT→xoroshiro128p ゆえ CV は numba 版から ~+0.09 シフト(exp186: 制御不能な seed 実現 draw)。
  GPU 化自体はスコア非影響。よって GPU 版は **λ を GPU 実現の 773 honest CV で測り直す**(build_cv_nb)。
安全網 = batched⇔per-well parity gate(median|Δ|>30ft なら per-well fallback)。

このモジュールは Kaggle 提出 NB / CV NB に **source ごと埋め込む**(自己完結)。
"""
import os
import sys
import math
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # exp011/exp160 と同一ハイパラ

TPB = int(os.environ.get("EXP180_TPB", "512"))
assert (TPB & (TPB - 1)) == 0, "TPB must be a power of 2"

from numba import cuda, float32, float64
from numba.cuda.random import (create_xoroshiro128p_states,
    xoroshiro128p_normal_float32, xoroshiro128p_normal_float64,
    xoroshiro128p_uniform_float32)

# cseg(exp212 C_segment_pf)ハイパラ
MU_L = math.log(40.0)
SIG_L = 0.6
SIG_R = 0.01


@cuda.jit(device=True, inline=True)
def _interp_off(a, off, ln, v, vmin, step):
    """flat 配列 a[off:off+ln] を等間隔 vmin/step で O(1) 補間(範囲外=端値)。"""
    t = (v - vmin) / step
    i = int(t)
    if i < 0:
        return a[off]
    if i >= ln - 1:
        return a[off + ln - 1]
    f = t - i
    return a[off + i] * (1.0 - f) + a[off + i + 1] * f


@cuda.jit(device=True)
def _bsum(val, buf):
    j = cuda.threadIdx.x
    buf[j] = val
    cuda.syncthreads()
    k = TPB // 2
    while k > 0:
        if j < k:
            buf[j] += buf[j + k]
        cuda.syncthreads()
        k //= 2
    r = buf[0]
    cuda.syncthreads()
    return r


def _build_grid(tvt, gr, step=0.1):
    vmin = float(tvt[0]); vmax = float(tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    return np.interp(xs, tvt, gr).astype(np.float64), vmin, step


def _chunks(preps, wids, n_seeds, cdt, max_buf_gb):
    """buf 上限で井をチャンク分割(exp180/184 と同一ロジック)。"""
    order = [w for w in wids if w in preps]
    itemsize = np.dtype(cdt).itemsize
    out = []
    i0 = 0
    while i0 < len(order):
        chunk, max_n, i = [], 0, i0
        while i < len(order):
            nn = len(preps[order[i]]["md_v"]); mn = max(max_n, nn)
            if chunk and (len(chunk) + 1) * n_seeds * mn * itemsize > max_buf_gb * (1 << 30):
                break
            chunk.append(order[i]); max_n = mn; i += 1
        out.append(chunk); i0 = i
    return out


# =============================================================================
# momentum engine: base / stiff(pn_mult) / combined(REF)
# =============================================================================
def build_momentum_engine(variant, pn_mult=1.0, prec="f32", rng_seed=12345):
    REF = 1 if variant == "combined" else 0
    if prec == "f32":
        POS_DT, CMP_DT, NRM, CAP = float64, float32, xoroshiro128p_normal_float32, 120.0
    else:
        POS_DT, CMP_DT, NRM, CAP = float64, float64, xoroshiro128p_normal_float64, 600.0
    cdt = np.float32 if prec == "f32" else np.float64
    VNs = VN * pn_mult; PNs = PN * pn_mult; RPs = RP * pn_mult; RRs = RR * pn_mult  # stiff scaling

    @cuda.jit
    def pf_bt(md_all, z_all, gr_all, gg_all, md_off, gg_off, nlen, gvmin, gstep, gs_a,
              base0_a, base_tvt_a, ir_a, lo_a, hi_a, last_MD_a,
              ggb_all, ggb_off, ggb_len_a, vminb_a, stepb_a, a0b_a, a1b_a, hasb_a, wst_all,
              n_seeds, rng, preds, logliks):
        blk = cuda.blockIdx.x; wk = blk // n_seeds; s = blk - wk * n_seeds
        j = cuda.threadIdx.x; g = blk * TPB + j
        pos = cuda.shared.array(TPB, dtype=POS_DT); rate = cuda.shared.array(TPB, dtype=CMP_DT)
        w = cuda.shared.array(TPB, dtype=CMP_DT); buf = cuda.shared.array(TPB, dtype=CMP_DT)
        pos2 = cuda.shared.array(TPB, dtype=POS_DT); rate2 = cuda.shared.array(TPB, dtype=CMP_DT)
        u0sh = cuda.shared.array(1, dtype=CMP_DT)
        moff = md_off[wk]; goff = gg_off[wk]; n = nlen[wk]
        glen = (gg_off[wk + 1] - goff) if (wk + 1) < md_off.shape[0] else (gg_all.shape[0] - goff)
        vmin = gvmin[wk]; step = gstep[wk]; gs = gs_a[wk]
        base0 = base0_a[wk]; base_tvt = base_tvt_a[wk]; ir = ir_a[wk]
        lo = lo_a[wk]; hi = hi_a[wk]; prev = last_MD_a[wk]
        goffb = ggb_off[wk]; glenb = ggb_len_a[wk]; vminb = vminb_a[wk]; stepb = stepb_a[wk]
        a0b = a0b_a[wk]; a1b = a1b_a[wk]; hasb = hasb_a[wk]
        pos[j] = base0 + 2.0 * NRM(rng, g); rate[j] = ir + 0.01 * NRM(rng, g); w[j] = 1.0 / TPB
        ll = 0.0
        cuda.syncthreads()
        for i in range(n):
            zi = z_all[moff + i]; dm = md_all[moff + i] - prev
            if dm < 1.0: dm = 1.0
            rate[j] = MOM * rate[j] + NRM(rng, g) * VNs
            p = pos[j] + rate[j] * dm + PNs * NRM(rng, g)
            tvt = p - zi
            if tvt < lo: tvt = lo
            elif tvt > hi: tvt = hi
            pos[j] = tvt + zi
            eg = _interp_off(gg_all, goff, glen, tvt, vmin, step)
            if REF == 1 and hasb == 1:
                wi = wst_all[moff + i]
                if wi > 0.0 and tvt >= a0b and tvt <= a1b:
                    egb = _interp_off(ggb_all, goffb, glenb, tvt, vminb, stepb)
                    eg = wi * egb + (1.0 - wi) * eg
            d = (gr_all[moff + i] - eg) / gs
            dd = d * d
            if dd > CAP: dd = CAP
            lk = math.exp(-0.5 * dd)
            if lk < 1e-30: lk = 1e-30
            w[j] = w[j] * lk
            ws = _bsum(w[j], buf)
            if j == 0: ll += math.log(ws if ws > 1e-30 else 1e-30)
            if ws > 0.0: w[j] = w[j] / ws
            else: w[j] = 1.0 / TPB
            ess_inv = _bsum(w[j] * w[j], buf)
            if (1.0 / ess_inv) < (RESAMP * TPB):
                buf[j] = w[j]; cuda.syncthreads(); dstep = 1
                while dstep < TPB:
                    if j >= dstep: t = buf[j - dstep]
                    else: t = 0.0
                    cuda.syncthreads(); buf[j] += t; cuda.syncthreads(); dstep *= 2
                if j == 0: u0sh[0] = xoroshiro128p_uniform_float32(rng, g) / TPB
                cuda.syncthreads(); u = u0sh[0] + CMP_DT(j) / TPB; lo_i = 0; hi_i = TPB - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if buf[mid] < u: lo_i = mid + 1
                    else: hi_i = mid
                pos2[j] = pos[lo_i] + RPs * NRM(rng, g); rate2[j] = rate[lo_i] + RRs * NRM(rng, g)
                cuda.syncthreads(); pos[j] = pos2[j]; rate[j] = rate2[j]; w[j] = 1.0 / TPB; cuda.syncthreads()
            m = _bsum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0: preds[blk, i] = base_tvt + m
            prev = md_all[moff + i]
        if j == 0: logliks[wk, s] = ll

    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0):
        """返り {wid: {scale: pred(n,)}}。scales に複数 scale を渡すと同一 per-seed から
        lik 加重 mean を各 scale で作る(selector の scale-routing 用)= numba の
        eng.combine(preds,liks,s) と同一式。"""
        scales = tuple(float(s) for s in scales)
        out = {}
        for chunk in _chunks(preps, wids, n_seeds, cdt, max_buf_gb):
            W = len(chunk); ns = [len(preps[w]["md_v"]) for w in chunk]; max_n = max(ns)
            md_all=[]; z_all=[]; gr_all=[]; gg_all=[]; ggb_all=[]; wst_all=[]
            md_off=np.zeros(W,np.int64); gg_off=np.zeros(W,np.int64); nlen=np.zeros(W,np.int64)
            gvmin=np.zeros(W); gstep=np.zeros(W); gs=np.zeros(W); base0=np.zeros(W); base_tvt=np.zeros(W)
            ir=np.zeros(W); lo=np.zeros(W); hi=np.zeros(W); last_MD=np.zeros(W)
            ggb_off=np.zeros(W,np.int64); ggb_len=np.zeros(W,np.int64); vminb=np.zeros(W); stepb=np.ones(W)
            a0b=np.zeros(W); a1b=-np.ones(W); hasb=np.zeros(W,np.int32)
            mo=go=gob=0
            for k,wid in enumerate(chunk):
                S=preps[wid]; gg,vmin,step=_build_grid(S["tw_tvt"],S["tw_gr"])
                md_off[k]=mo; gg_off[k]=go; nlen[k]=len(S["md_v"])
                md_all.append(np.asarray(S["md_v"],np.float64)); z_all.append(np.asarray(S["z_v"],np.float64))
                gr_all.append(np.asarray(S["gr_v"],cdt)); gg_all.append(np.asarray(gg,cdt))
                gvmin[k]=vmin; gstep[k]=step; gs[k]=S["gs"]; base0[k]=S["last_tvt"]+S["last_Z"]; base_tvt[k]=S["last_tvt"]
                ir[k]=S["ir"]; lo[k]=S["lo"]; hi[k]=S["hi"]; last_MD[k]=S["last_MD"]
                if REF == 1 and S.get("has_build", False):
                    gb=np.asarray(S["ggb"],cdt); ggb_all.append(gb); ggb_off[k]=gob; ggb_len[k]=len(gb)
                    vminb[k]=S["vminb"]; stepb[k]=S["stepb"]; a0b[k]=S["a0b"]; a1b[k]=S["a1b"]; hasb[k]=1; gob+=len(gb)
                    wst_all.append(np.asarray(S["w_steps"],cdt))
                else:
                    ggb_all.append(np.zeros(1,cdt)); ggb_off[k]=gob; ggb_len[k]=1; gob+=1
                    wst_all.append(np.zeros(len(S["md_v"]),cdt))
                mo+=len(S["md_v"]); go+=len(gg)
            dev=lambda a: cuda.to_device(np.ascontiguousarray(a))
            d_preds=cuda.device_array((W*n_seeds,max_n),dtype=cdt); d_liks=cuda.device_array((W,n_seeds),dtype=np.float64)
            states=create_xoroshiro128p_states(W*n_seeds*TPB, seed=rng_seed)
            pf_bt[W*n_seeds, TPB](dev(np.concatenate(md_all)),dev(np.concatenate(z_all)),dev(np.concatenate(gr_all)),
                dev(np.concatenate(gg_all)),dev(md_off),dev(gg_off),dev(nlen),dev(gvmin),dev(gstep),dev(gs),
                dev(base0),dev(base_tvt),dev(ir),dev(lo),dev(hi),dev(last_MD),
                dev(np.concatenate(ggb_all)),dev(ggb_off),dev(ggb_len),dev(vminb),dev(stepb),dev(a0b),dev(a1b),dev(hasb),
                dev(np.concatenate(wst_all)),np.int32(n_seeds),states,d_preds,d_liks)
            preds=d_preds.copy_to_host().astype(np.float64); liks=d_liks.copy_to_host(); cuda.synchronize()
            for k,wid in enumerate(chunk):
                nn=ns[k]; pk=preds[k*n_seeds:(k+1)*n_seeds,:nn]; lk=liks[k]
                out[wid]={s: (lambda wg: (wg/wg.sum())[:,None]*pk)(np.exp((lk-lk.max())/s)).sum(0) for s in scales}
        return out

    return dict(run_batched=run_batched, variant=variant, pn_mult=pn_mult, REF=REF)


# =============================================================================
# segment engine: cseg (exp212 C_segment_pf の CUDA 移植)
# =============================================================================
def build_seg_engine(mu_L=MU_L, sig_L=SIG_L, sig_r=SIG_R, prec="f32", rng_seed=12345):
    if prec == "f32":
        POS_DT, CMP_DT, NRM, CAP = float64, float32, xoroshiro128p_normal_float32, 120.0
    else:
        POS_DT, CMP_DT, NRM, CAP = float64, float64, xoroshiro128p_normal_float64, 600.0
    cdt = np.float32 if prec == "f32" else np.float64

    @cuda.jit
    def seg_bt(md_all, z_all, gr_all, gg_all, md_off, gg_off, nlen, gvmin, gstep, gs_a,
               base0_a, base_tvt_a, ir_a, lo_a, hi_a, last_MD_a, n_seeds, rng, preds, logliks):
        blk = cuda.blockIdx.x; wk = blk // n_seeds; s = blk - wk * n_seeds
        j = cuda.threadIdx.x; g = blk * TPB + j
        pos = cuda.shared.array(TPB, dtype=POS_DT); r = cuda.shared.array(TPB, dtype=CMP_DT)
        mdrem = cuda.shared.array(TPB, dtype=CMP_DT); w = cuda.shared.array(TPB, dtype=CMP_DT)
        buf = cuda.shared.array(TPB, dtype=CMP_DT)
        pos2 = cuda.shared.array(TPB, dtype=POS_DT); r2 = cuda.shared.array(TPB, dtype=CMP_DT)
        mdrem2 = cuda.shared.array(TPB, dtype=CMP_DT); u0sh = cuda.shared.array(1, dtype=CMP_DT)
        moff = md_off[wk]; goff = gg_off[wk]; n = nlen[wk]
        glen = (gg_off[wk + 1] - goff) if (wk + 1) < md_off.shape[0] else (gg_all.shape[0] - goff)
        vmin = gvmin[wk]; step = gstep[wk]; gs = gs_a[wk]
        base0 = base0_a[wk]; base_tvt = base_tvt_a[wk]; ir = ir_a[wk]
        lo = lo_a[wk]; hi = hi_a[wk]; prev = last_MD_a[wk]
        pos[j] = base0 + 2.0 * NRM(rng, g)
        r[j] = ir + 0.01 * NRM(rng, g)
        mdrem[j] = math.exp(mu_L + sig_L * NRM(rng, g))
        w[j] = 1.0 / TPB
        ll = 0.0
        cuda.syncthreads()
        for i in range(n):
            zi = z_all[moff + i]; dm = md_all[moff + i] - prev
            if dm < 1.0: dm = 1.0
            # --- segment dynamics(境界で r 再抽選 + LogNormal 長, 境界間 r 凍結)---
            mdrem[j] = mdrem[j] - dm
            if mdrem[j] <= 0.0:
                r[j] = r[j] + sig_r * NRM(rng, g)
                mdrem[j] = math.exp(mu_L + sig_L * NRM(rng, g))
            p = pos[j] + r[j] * dm
            tvt = p - zi
            if tvt < lo: tvt = lo
            elif tvt > hi: tvt = hi
            pos[j] = tvt + zi
            eg = _interp_off(gg_all, goff, glen, tvt, vmin, step)
            d = (gr_all[moff + i] - eg) / gs
            dd = d * d
            if dd > CAP: dd = CAP
            lk = math.exp(-0.5 * dd)
            if lk < 1e-30: lk = 1e-30
            w[j] = w[j] * lk
            ws = _bsum(w[j], buf)
            if j == 0: ll += math.log(ws if ws > 1e-30 else 1e-30)
            if ws > 0.0: w[j] = w[j] / ws
            else: w[j] = 1.0 / TPB
            ess_inv = _bsum(w[j] * w[j], buf)
            if (1.0 / ess_inv) < (RESAMP * TPB):
                buf[j] = w[j]; cuda.syncthreads(); dstep = 1
                while dstep < TPB:
                    if j >= dstep: t = buf[j - dstep]
                    else: t = 0.0
                    cuda.syncthreads(); buf[j] += t; cuda.syncthreads(); dstep *= 2
                if j == 0: u0sh[0] = xoroshiro128p_uniform_float32(rng, g) / TPB
                cuda.syncthreads(); u = u0sh[0] + CMP_DT(j) / TPB; lo_i = 0; hi_i = TPB - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if buf[mid] < u: lo_i = mid + 1
                    else: hi_i = mid
                pos2[j] = pos[lo_i] + RP * NRM(rng, g)
                r2[j] = r[lo_i] + RR * NRM(rng, g)
                mdrem2[j] = mdrem[lo_i]
                cuda.syncthreads()
                pos[j] = pos2[j]; r[j] = r2[j]; mdrem[j] = mdrem2[j]; w[j] = 1.0 / TPB
                cuda.syncthreads()
            m = _bsum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0: preds[blk, i] = base_tvt + m
            prev = md_all[moff + i]
        if j == 0: logliks[wk, s] = ll

    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0):
        """返り {wid: {scale: pred(n,)}}(cseg は通常 scale=5 のみ使う)。"""
        scales = tuple(float(s) for s in scales)
        out = {}
        for chunk in _chunks(preps, wids, n_seeds, cdt, max_buf_gb):
            W = len(chunk); ns = [len(preps[w]["md_v"]) for w in chunk]; max_n = max(ns)
            md_all=[]; z_all=[]; gr_all=[]; gg_all=[]
            md_off=np.zeros(W,np.int64); gg_off=np.zeros(W,np.int64); nlen=np.zeros(W,np.int64)
            gvmin=np.zeros(W); gstep=np.zeros(W); gs=np.zeros(W); base0=np.zeros(W); base_tvt=np.zeros(W)
            ir=np.zeros(W); lo=np.zeros(W); hi=np.zeros(W); last_MD=np.zeros(W); mo=go=0
            for k,wid in enumerate(chunk):
                S=preps[wid]; gg,vmin,step=_build_grid(S["tw_tvt"],S["tw_gr"])
                md_off[k]=mo; gg_off[k]=go; nlen[k]=len(S["md_v"])
                md_all.append(np.asarray(S["md_v"],np.float64)); z_all.append(np.asarray(S["z_v"],np.float64))
                gr_all.append(np.asarray(S["gr_v"],cdt)); gg_all.append(np.asarray(gg,cdt))
                gvmin[k]=vmin; gstep[k]=step; gs[k]=S["gs"]; base0[k]=S["last_tvt"]+S["last_Z"]; base_tvt[k]=S["last_tvt"]
                ir[k]=S["ir"]; lo[k]=S["lo"]; hi[k]=S["hi"]; last_MD[k]=S["last_MD"]
                mo+=len(S["md_v"]); go+=len(gg)
            dev=lambda a: cuda.to_device(np.ascontiguousarray(a))
            d_preds=cuda.device_array((W*n_seeds,max_n),dtype=cdt); d_liks=cuda.device_array((W,n_seeds),dtype=np.float64)
            states=create_xoroshiro128p_states(W*n_seeds*TPB, seed=rng_seed)
            seg_bt[W*n_seeds, TPB](dev(np.concatenate(md_all)),dev(np.concatenate(z_all)),dev(np.concatenate(gr_all)),
                dev(np.concatenate(gg_all)),dev(md_off),dev(gg_off),dev(nlen),dev(gvmin),dev(gstep),dev(gs),
                dev(base0),dev(base_tvt),dev(ir),dev(lo),dev(hi),dev(last_MD),np.int32(n_seeds),states,d_preds,d_liks)
            preds=d_preds.copy_to_host().astype(np.float64); liks=d_liks.copy_to_host(); cuda.synchronize()
            for k,wid in enumerate(chunk):
                nn=ns[k]; pk=preds[k*n_seeds:(k+1)*n_seeds,:nn]; lk=liks[k]
                out[wid]={s: (lambda wg: (wg/wg.sum())[:,None]*pk)(np.exp((lk-lk.max())/s)).sum(0) for s in scales}
        return out

    return dict(run_batched=run_batched, variant="cseg")
