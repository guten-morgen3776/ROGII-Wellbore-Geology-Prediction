"""exp184: PF 亜種(t8 / combined / kde)を GPU(numba.cuda)per-well+batched に移植。
base = exp180 GPU batched。exp166 pf_engine の3軸をフラグ(closure 定数)で切替:
  KERNEL: 0 gaussian exp(-0.5*min(d^2,cap)) / 1 Student-t (1+d^2/NU)^(-(NU+1)/2)   (t8: NU=8)
  REF   : 0 typewell grid / 1 combined  eg = w*GR_build(tvt)+(1-w)*GR_tw(tvt)        (combined)
          (build grid が [a0b,a1b] を覆い w_steps[i]>0 のときだけ blend)
  PROP  : 0 gaussian-momentum rate=MOM*rate+VN*N / 1 KDE-bank rate=mom*rate+innov[rand],clip  (kde)
他(MOM/VN/PN/RP/RR/RESAMP・systematic resample・lik集約・init spread=2)は base と同一。
各亜種は独立に走らせ pooled CV を測る(exp166 と同枠組み・512粒子/128seed)。
"""
import os, sys, math
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # exp011/exp160 と同一

TPB = int(os.environ.get("EXP180_TPB", "512"))
assert (TPB & (TPB - 1)) == 0

from numba import cuda, float32, float64
from numba.cuda.random import (create_xoroshiro128p_states,
    xoroshiro128p_normal_float32, xoroshiro128p_normal_float64,
    xoroshiro128p_uniform_float32)

# variant -> (KERNEL, REF, PROP, NU)
VARIANTS = {
    "base":     (0, 0, 0, 8.0),
    "t8":       (1, 0, 0, 8.0),
    "combined": (0, 1, 0, 8.0),
    "kde":      (0, 0, 1, 8.0),
}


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


def build_variant_engine(variant, prec="f32", rng_seed=12345):
    KERNEL, REF, PROP, NU = VARIANTS[variant]
    if prec == "f32":
        POS_DT, CMP_DT, NRM, CAP = float64, float32, xoroshiro128p_normal_float32, 120.0
    else:
        POS_DT, CMP_DT, NRM, CAP = float64, float64, xoroshiro128p_normal_float64, 600.0
    cdt = np.float32 if prec == "f32" else np.float64

    # ---- per-well kernel(1 block=1 seed)----
    @cuda.jit
    def pf_pw(md_v, z_v, gr_v, gg, vmin, step, gs, base0, base_tvt, ir, lo, hi, last_MD,
              ggb, vminb, stepb, ggb_len, a0b, a1b, has_build, w_steps,          # combined
              innov, nb, mom_kde, rlo, rhi,                                       # kde
              rng, preds, logliks):
        s = cuda.blockIdx.x; j = cuda.threadIdx.x; g = s * TPB + j
        pos = cuda.shared.array(TPB, dtype=POS_DT); rate = cuda.shared.array(TPB, dtype=CMP_DT)
        w = cuda.shared.array(TPB, dtype=CMP_DT); buf = cuda.shared.array(TPB, dtype=CMP_DT)
        pos2 = cuda.shared.array(TPB, dtype=POS_DT); rate2 = cuda.shared.array(TPB, dtype=CMP_DT)
        u0sh = cuda.shared.array(1, dtype=CMP_DT)
        pos[j] = base0 + 2.0 * NRM(rng, g); rate[j] = ir + 0.01 * NRM(rng, g); w[j] = 1.0 / TPB
        ll = 0.0; prev = last_MD; n = md_v.shape[0]
        cuda.syncthreads()
        for i in range(n):
            zi = z_v[i]; dm = md_v[i] - prev
            if dm < 1.0: dm = 1.0
            # --- proposal ---
            if PROP == 0:
                rate[j] = MOM * rate[j] + NRM(rng, g) * VN
            else:
                idx = int(xoroshiro128p_uniform_float32(rng, g) * nb)
                if idx >= nb: idx = nb - 1
                rj = mom_kde * rate[j] + innov[idx]
                if rj < rlo: rj = rlo
                elif rj > rhi: rj = rhi
                rate[j] = rj
            p = pos[j] + rate[j] * dm + PN * NRM(rng, g)
            tvt = p - zi
            if tvt < lo: tvt = lo
            elif tvt > hi: tvt = hi
            pos[j] = tvt + zi
            # --- likelihood reference ---
            eg = _interp_off(gg, 0, gg.shape[0], tvt, vmin, step)
            if REF == 1 and has_build == 1:
                wi = w_steps[i]
                if wi > 0.0 and tvt >= a0b and tvt <= a1b:
                    egb = _interp_off(ggb, 0, ggb_len, tvt, vminb, stepb)
                    eg = wi * egb + (1.0 - wi) * eg
            d = (gr_v[i] - eg) / gs
            # --- likelihood kernel ---
            if KERNEL == 0:
                dd = d * d
                if dd > CAP: dd = CAP
                lk = math.exp(-0.5 * dd)
            else:
                lk = (1.0 + d * d / NU) ** (-(NU + 1.0) * 0.5)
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
                pos2[j] = pos[lo_i] + RP * NRM(rng, g); rate2[j] = rate[lo_i] + RR * NRM(rng, g)
                cuda.syncthreads(); pos[j] = pos2[j]; rate[j] = rate2[j]; w[j] = 1.0 / TPB; cuda.syncthreads()
            m = _bsum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0: preds[s, i] = base_tvt + m
            prev = md_v[i]
        if j == 0: logliks[s] = ll

    def run_cuda(S, n_seeds=128, scale=5.0):
        n = len(S["md_v"]); gg, vmin, step = _build_grid(S["tw_tvt"], S["tw_gr"])
        d_md = cuda.to_device(np.ascontiguousarray(S["md_v"], np.float64))
        d_z = cuda.to_device(np.ascontiguousarray(S["z_v"], np.float64))
        d_gr = cuda.to_device(np.ascontiguousarray(S["gr_v"], cdt))
        d_gg = cuda.to_device(np.ascontiguousarray(gg, cdt))
        # combined
        if REF == 1 and S.get("has_build", False):
            ggb = np.ascontiguousarray(S["ggb"], cdt); hasb = 1
            vminb = float(S["vminb"]); stepb = float(S["stepb"]); a0b = float(S["a0b"]); a1b = float(S["a1b"])
            wst = np.ascontiguousarray(S["w_steps"], cdt)
        else:
            ggb = np.zeros(1, cdt); hasb = 0; vminb = 0.0; stepb = 1.0; a0b = 0.0; a1b = -1.0
            wst = np.zeros(n, cdt)
        d_ggb = cuda.to_device(ggb); d_wst = cuda.to_device(wst)
        # kde
        if PROP == 1 and S.get("innov", None) is not None:
            inn = np.ascontiguousarray(S["innov"], cdt); nb = len(inn)
            mom_kde = float(S["mom_kde"]); rlo = float(S["rlo"]); rhi = float(S["rhi"])
        else:
            inn = np.zeros(1, cdt); nb = 1; mom_kde = MOM; rlo = -1e9; rhi = 1e9
        d_inn = cuda.to_device(inn)
        d_preds = cuda.device_array((n_seeds, n), dtype=cdt)
        d_liks = cuda.device_array(n_seeds, dtype=np.float64)
        states = create_xoroshiro128p_states(n_seeds * TPB, seed=rng_seed)
        pf_pw[n_seeds, TPB](d_md, d_z, d_gr, d_gg, np.float64(vmin), np.float64(step),
            np.float64(S["gs"]), np.float64(S["last_tvt"] + S["last_Z"]), np.float64(S["last_tvt"]),
            np.float64(S["ir"]), np.float64(S["lo"]), np.float64(S["hi"]), np.float64(S["last_MD"]),
            d_ggb, np.float64(vminb), np.float64(stepb), np.int64(len(ggb)), np.float64(a0b), np.float64(a1b),
            np.int32(hasb), d_wst, d_inn, np.int64(nb), np.float64(mom_kde), np.float64(rlo), np.float64(rhi),
            states, d_preds, d_liks)
        preds = d_preds.copy_to_host().astype(np.float64); liks = d_liks.copy_to_host()
        wts = np.exp((liks - liks.max()) / scale); wts /= wts.sum()
        return (wts[:, None] * preds).sum(0)

    # ---- batched kernel(1 grid で複数井。exp180 pf_kernel_batched + 亜種3軸)----
    @cuda.jit
    def pf_bt(md_all, z_all, gr_all, gg_all, md_off, gg_off, nlen, gvmin, gstep, gs_a,
              base0_a, base_tvt_a, ir_a, lo_a, hi_a, last_MD_a,
              ggb_all, ggb_off, ggb_len_a, vminb_a, stepb_a, a0b_a, a1b_a, hasb_a, wst_all,
              innov_all, innov_off, innov_len_a, momkde_a, rlo_a, rhi_a,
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
        ioff = innov_off[wk]; nb = innov_len_a[wk]; mom_kde = momkde_a[wk]; rlo = rlo_a[wk]; rhi = rhi_a[wk]
        pos[j] = base0 + 2.0 * NRM(rng, g); rate[j] = ir + 0.01 * NRM(rng, g); w[j] = 1.0 / TPB
        ll = 0.0
        cuda.syncthreads()
        for i in range(n):
            zi = z_all[moff + i]; dm = md_all[moff + i] - prev
            if dm < 1.0: dm = 1.0
            if PROP == 0:
                rate[j] = MOM * rate[j] + NRM(rng, g) * VN
            else:
                idx = int(xoroshiro128p_uniform_float32(rng, g) * nb)
                if idx >= nb: idx = nb - 1
                rj = mom_kde * rate[j] + innov_all[ioff + idx]
                if rj < rlo: rj = rlo
                elif rj > rhi: rj = rhi
                rate[j] = rj
            p = pos[j] + rate[j] * dm + PN * NRM(rng, g)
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
            if KERNEL == 0:
                dd = d * d
                if dd > CAP: dd = CAP
                lk = math.exp(-0.5 * dd)
            else:
                lk = (1.0 + d * d / NU) ** (-(NU + 1.0) * 0.5)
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
                pos2[j] = pos[lo_i] + RP * NRM(rng, g); rate2[j] = rate[lo_i] + RR * NRM(rng, g)
                cuda.syncthreads(); pos[j] = pos2[j]; rate[j] = rate2[j]; w[j] = 1.0 / TPB; cuda.syncthreads()
            m = _bsum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0: preds[blk, i] = base_tvt + m
            prev = md_all[moff + i]
        if j == 0: logliks[wk, s] = ll

    def run_cuda_batched(preps, wids, n_seeds=128, scale=5.0, max_buf_gb=2.0):
        order = [w for w in wids if w in preps]; out = {}; i0 = 0; itemsize = np.dtype(cdt).itemsize
        while i0 < len(order):
            chunk = []; max_n = 0; i = i0
            while i < len(order):
                nn = len(preps[order[i]]["md_v"]); mn = max(max_n, nn)
                cells_ = (len(chunk) + 1) * n_seeds * mn
                if chunk and cells_ * itemsize > max_buf_gb * (1 << 30): break
                chunk.append(order[i]); max_n = mn; i += 1
            W = len(chunk); ns = [len(preps[w]["md_v"]) for w in chunk]; max_n = max(ns)
            md_all=[]; z_all=[]; gr_all=[]; gg_all=[]; ggb_all=[]; wst_all=[]; innov_all=[]
            md_off=np.zeros(W,np.int64); gg_off=np.zeros(W,np.int64); nlen=np.zeros(W,np.int64)
            gvmin=np.zeros(W); gstep=np.zeros(W); gs=np.zeros(W); base0=np.zeros(W); base_tvt=np.zeros(W)
            ir=np.zeros(W); lo=np.zeros(W); hi=np.zeros(W); last_MD=np.zeros(W)
            ggb_off=np.zeros(W,np.int64); ggb_len=np.zeros(W,np.int64); vminb=np.zeros(W); stepb=np.ones(W)
            a0b=np.zeros(W); a1b=-np.ones(W); hasb=np.zeros(W,np.int32)
            innov_off=np.zeros(W,np.int64); innov_len=np.ones(W,np.int64); momkde=np.full(W,MOM); rloa=np.full(W,-1e9); rhia=np.full(W,1e9)
            mo=go=gob=io=0
            for k,wid in enumerate(chunk):
                S=preps[wid]; gg,vmin,step=_build_grid(S["tw_tvt"],S["tw_gr"])
                md_off[k]=mo; gg_off[k]=go; nlen[k]=len(S["md_v"])
                md_all.append(np.asarray(S["md_v"],np.float64)); z_all.append(np.asarray(S["z_v"],np.float64))
                gr_all.append(np.asarray(S["gr_v"],cdt)); gg_all.append(np.asarray(gg,cdt))
                gvmin[k]=vmin; gstep[k]=step; gs[k]=S["gs"]; base0[k]=S["last_tvt"]+S["last_Z"]; base_tvt[k]=S["last_tvt"]
                ir[k]=S["ir"]; lo[k]=S["lo"]; hi[k]=S["hi"]; last_MD[k]=S["last_MD"]
                # combined
                if REF == 1 and S.get("has_build", False):
                    gb=np.asarray(S["ggb"],cdt); ggb_all.append(gb); ggb_off[k]=gob; ggb_len[k]=len(gb)
                    vminb[k]=S["vminb"]; stepb[k]=S["stepb"]; a0b[k]=S["a0b"]; a1b[k]=S["a1b"]; hasb[k]=1
                    wst_all.append(np.asarray(S["w_steps"],cdt)); gob+=len(gb)
                else:
                    ggb_all.append(np.zeros(1,cdt)); ggb_off[k]=gob; ggb_len[k]=1; gob+=1
                    wst_all.append(np.zeros(len(S["md_v"]),cdt))
                # kde
                if PROP == 1 and S.get("innov", None) is not None:
                    iv=np.asarray(S["innov"],cdt); innov_all.append(iv); innov_off[k]=io; innov_len[k]=len(iv)
                    momkde[k]=S["mom_kde"]; rloa[k]=S["rlo"]; rhia[k]=S["rhi"]; io+=len(iv)
                else:
                    innov_all.append(np.zeros(1,cdt)); innov_off[k]=io; innov_len[k]=1; io+=1
                mo+=len(S["md_v"]); go+=len(gg)
            dev=lambda a: cuda.to_device(np.ascontiguousarray(a))
            d_preds=cuda.device_array((W*n_seeds,max_n),dtype=cdt); d_liks=cuda.device_array((W,n_seeds),dtype=np.float64)
            states=create_xoroshiro128p_states(W*n_seeds*TPB, seed=rng_seed)
            pf_bt[W*n_seeds, TPB](dev(np.concatenate(md_all)),dev(np.concatenate(z_all)),dev(np.concatenate(gr_all)),
                dev(np.concatenate(gg_all)),dev(md_off),dev(gg_off),dev(nlen),dev(gvmin),dev(gstep),dev(gs),
                dev(base0),dev(base_tvt),dev(ir),dev(lo),dev(hi),dev(last_MD),
                dev(np.concatenate(ggb_all)),dev(ggb_off),dev(ggb_len),dev(vminb),dev(stepb),dev(a0b),dev(a1b),dev(hasb),
                dev(np.concatenate(wst_all)),dev(np.concatenate(innov_all)),dev(innov_off),dev(innov_len),
                dev(momkde),dev(rloa),dev(rhia),np.int32(n_seeds),states,d_preds,d_liks)
            preds=d_preds.copy_to_host().astype(np.float64); liks=d_liks.copy_to_host(); cuda.synchronize()
            for k,wid in enumerate(chunk):
                nn=ns[k]; pk=preds[k*n_seeds:(k+1)*n_seeds,:nn]; lk=liks[k]
                wgt=np.exp((lk-lk.max())/scale); wgt/=wgt.sum(); out[wid]=(wgt[:,None]*pk).sum(0)
            i0=i
        return out

    return dict(run_cuda=run_cuda, run_cuda_batched=run_cuda_batched, pf_pw=pf_pw, pf_bt=pf_bt,
                variant=variant, KERNEL=KERNEL, REF=REF, PROP=PROP)
