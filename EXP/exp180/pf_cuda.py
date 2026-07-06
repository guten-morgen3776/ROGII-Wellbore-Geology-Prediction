"""
exp180: GPU(CUDA)最速 PF — numba.cuda fused kernel 版。

設計(EXP/exp180/faster.md の推奨に忠実):
  - **1 seed = 1 block / 1 particle = 1 thread**。時間ループ全体を1回のカーネル起動で回す
    (fused kernel)。ホスト↔デバイスは最初の転送と最後の preds/logliks 回収のみ。
  - pos/rate/w を shared memory に常駐。重み正規化・ESS・加重平均は block 内 tree reduction、
    systematic resampling は Hillis–Steele inclusive scan + 二分探索(ダブルバッファ)。
  - 粒子数は 500→**512(=TPB, 2の冪)** に丸める(scan/reduction が素直、精度は微増方向)。
  - RNG は numba.cuda.random(xoroshiro128p)。CPU(exp011/exp160)とビット一致はしないが、
    「128 seed 尤度重みアンサンブル」なので seed 実現分散に吸収される(exp160 の numba 検証と同枠組み)。
  - 精度2モード:
      prec="f64": 全 fp64・dd cap=600(exp011 と同じ cap)。CV パリティ確認用の安全版(P100 向き)。
      prec="f32": **pos のみ fp64**(絶対値 ~11,747 の累積を保護)+ rate/w/尤度は fp32・dd cap=120。
                  T4(fp64 が fp32 の 1/32)向けの高速版。faster.md 推奨(b)。

アルゴリズムは exp160 pf_ref/pf_numba(=exp011)と同一手順(伝播→clip→GR尤度→正規化→ESS/resample
→加重平均、log_lik は正規化前 avg_lk の対数和)。検証は CPU 版との pooled CV 一致(seed 実現帯 ±0.35ft 内)で行う。

3段フォールバック: cuda.is_available() → (無ければ) pf_numba(grid) → (それも無ければ) pf_vec(numpy)。
"""
import os
import sys
import math
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)

# exp011/exp160 と同一ハイパラ・同一 prep を共有(setup を1ビットも変えない)
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # noqa: E402

TPB = int(os.environ.get("EXP180_TPB", "512"))  # threads/block = particles/block(2の冪, >=500)。
# scan/reduction/binsearch はこの TPB(2の冪)前提。CUDASIM 検証時のみ小さくできる(EXP180_TPB=32 等)。
assert (TPB & (TPB - 1)) == 0, "TPB must be a power of 2"

# ---- CUDA 検出(import 時に失敗しても壊れない) --------------------------------
try:
    from numba import cuda, float32, float64
    from numba.cuda.random import (
        create_xoroshiro128p_states,
        xoroshiro128p_normal_float32,
        xoroshiro128p_normal_float64,
        xoroshiro128p_uniform_float32,
    )
    _NUMBA_OK = True
except Exception:  # numba 自体が無い環境
    _NUMBA_OK = False


def cuda_available():
    """実 GPU(CUDASIM 含む)で kernel を回せるか。"""
    if not _NUMBA_OK:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


# =============================================================================
# device helpers(dtype 汎用: numba device 関数は call-site の型で再コンパイルされる)
# =============================================================================
if _NUMBA_OK:

    @cuda.jit(device=True, inline=True)
    def _interp1_dev(gg, v, vmin, step):
        """等間隔グリッド gg(vmin から step 刻み)の O(1) 線形補間。範囲外は端値(np.interp と同挙動)。"""
        n = gg.shape[0] - 1
        t = (v - vmin) / step
        i = int(t)
        if i < 0:
            return gg[0]
        if i >= n:
            return gg[n]
        f = t - i
        return gg[i] * (1.0 - f) + gg[i + 1] * f

    @cuda.jit(device=True)
    def _block_sum(val, buf):
        """block 内 tree reduction。全 thread が同じ合計を受け取る。buf は共有 work 配列(TPB)。"""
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
        cuda.syncthreads()  # 全 thread が r を読むまで buf を次で上書きしない
        return r


def _build_pf_kernel(POS_DT, CMP_DT, normal_fn, DD_CAP):
    """(shared dtype, RNG normal, dd cap)を焼き込んだ per-well fused kernel を生成。"""

    @cuda.jit
    def pf_kernel(md_v, z_v, gr_v, gg, vmin, step,
                  gs, base0, base_tvt, ir, lo, hi, last_MD,
                  rng, preds, logliks):
        s = cuda.blockIdx.x      # seed
        j = cuda.threadIdx.x     # particle
        g = s * TPB + j          # RNG substream index(block ごとに [s*TPB, s*TPB+TPB) を占有=一意)

        pos = cuda.shared.array(TPB, dtype=POS_DT)    # 累積 → fp64 推奨
        rate = cuda.shared.array(TPB, dtype=CMP_DT)
        w = cuda.shared.array(TPB, dtype=CMP_DT)
        buf = cuda.shared.array(TPB, dtype=CMP_DT)    # reduction / scan 兼用
        pos2 = cuda.shared.array(TPB, dtype=POS_DT)   # resample ダブルバッファ
        rate2 = cuda.shared.array(TPB, dtype=CMP_DT)
        u0sh = cuda.shared.array(1, dtype=CMP_DT)

        pos[j] = base0 + 2.0 * normal_fn(rng, g)
        rate[j] = ir + 0.01 * normal_fn(rng, g)
        w[j] = 1.0 / TPB
        ll = 0.0                 # thread0 の fp64 レジスタで log_lik を累積
        prev = last_MD
        n = md_v.shape[0]
        cuda.syncthreads()

        for i in range(n):
            zi = z_v[i]
            dm = md_v[i] - prev
            if dm < 1.0:
                dm = 1.0
            # --- 伝播(pos は fp64 のまま累積) ---
            rate[j] = MOM * rate[j] + VN * normal_fn(rng, g)
            p = pos[j] + rate[j] * dm + PN * normal_fn(rng, g)
            tvt = p - zi
            if tvt < lo:
                tvt = lo
            elif tvt > hi:
                tvt = hi
            pos[j] = tvt + zi
            # --- GR 尤度(尤度チェーンは CMP_DT で。grid は 0.1ft 粗いので tvt→CMP キャストで十分) ---
            eg = _interp1_dev(gg, tvt, vmin, step)
            d = (gr_v[i] - eg) / gs
            dd = d * d
            if dd > DD_CAP:
                dd = DD_CAP
            w[j] = w[j] * math.exp(-0.5 * dd)

            # --- 正規化 + log_lik(ws == sum_j w_prev*lk == avg_lk。w_prev は各 step 頭で sum=1) ---
            ws = _block_sum(w[j], buf)
            if j == 0:
                ll += math.log(ws if ws > 1e-30 else 1e-30)
            if ws > 0.0:
                w[j] = w[j] / ws
            else:
                w[j] = 1.0 / TPB

            # --- ESS(block 一様判定 → warp divergence なし) ---
            ess_inv = _block_sum(w[j] * w[j], buf)
            if (1.0 / ess_inv) < (RESAMP * TPB):
                # inclusive scan(Hillis–Steele, read→sync→write→sync でハザード無し)
                buf[j] = w[j]
                cuda.syncthreads()
                dstep = 1
                while dstep < TPB:
                    if j >= dstep:
                        t = buf[j - dstep]
                    else:
                        t = 0.0
                    cuda.syncthreads()
                    buf[j] += t
                    cuda.syncthreads()
                    dstep *= 2
                if j == 0:
                    u0sh[0] = xoroshiro128p_uniform_float32(rng, g) / TPB
                cuda.syncthreads()
                u = u0sh[0] + CMP_DT(j) / TPB
                # 二分探索: cum[idx] >= u を満たす最小 idx(np.searchsorted side='left' と同じ)
                lo_i = 0
                hi_i = TPB - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if buf[mid] < u:
                        lo_i = mid + 1
                    else:
                        hi_i = mid
                pos2[j] = pos[lo_i] + RP * normal_fn(rng, g)     # 旧 pos を読んでからスワップ
                rate2[j] = rate[lo_i] + RR * normal_fn(rng, g)
                cuda.syncthreads()                                # 全 thread の旧 pos/buf 読み終わり
                pos[j] = pos2[j]
                rate[j] = rate2[j]
                w[j] = 1.0 / TPB
                cuda.syncthreads()

            # --- 加重平均(large-magnitude f32 和を避け base_tvt からの偏差で reduce) ---
            m = _block_sum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0:
                preds[s, i] = base_tvt + m
            prev = md_v[i]

        if j == 0:
            logliks[s] = ll

    return pf_kernel


# 精度モード別 kernel(import 時に1度だけ build。実 GPU が無くても build 自体は軽い)
_KERNELS = {}
if _NUMBA_OK:
    _KERNELS["f64"] = _build_pf_kernel(float64, float64, xoroshiro128p_normal_float64, 600.0)
    _KERNELS["f32"] = _build_pf_kernel(float64, float32, xoroshiro128p_normal_float32, 120.0)


def _build_grid(tw_tvt, tw_gr, step=0.1):
    """typewell を等間隔 0.1ft グリッドに(pf_numba._build_grid と同一)。"""
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


# =============================================================================
# host wrapper: per-well fused kernel
# =============================================================================
def run_ens_cuda(S, n_seeds=128, scale=5.0, prec="f32",
                 rng_seed=12345, states=None, stream=None, return_parts=False):
    """1 井の 128-seed 尤度重みアンサンブルを GPU で計算し eval ゾーン予測 (n,) を返す。

    states: 既存の xoroshiro128p states を渡すと使い回す(渡さなければ井ごとに rng_seed で新規=井間で
            同一 substream=exp160 と同じ「井ごと同一 seed 集合」の決定的挙動)。
    """
    cdt = np.float32 if prec == "f32" else np.float64
    kernel = _KERNELS[prec]

    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    n = len(md_v)
    gg, vmin, step = _build_grid(tw_tvt, tw_gr)

    d_md = cuda.to_device(np.ascontiguousarray(md_v, np.float64), stream=stream)
    d_z = cuda.to_device(np.ascontiguousarray(z_v, np.float64), stream=stream)
    d_gr = cuda.to_device(np.ascontiguousarray(gr_v, cdt), stream=stream)
    d_gg = cuda.to_device(np.ascontiguousarray(gg, cdt), stream=stream)
    d_preds = cuda.device_array((n_seeds, n), dtype=cdt, stream=stream)
    d_liks = cuda.device_array(n_seeds, dtype=np.float64, stream=stream)

    if states is None:
        states = create_xoroshiro128p_states(n_seeds * TPB, seed=rng_seed, stream=stream)

    base0 = float(S["last_tvt"] + S["last_Z"])
    base_tvt = float(S["last_tvt"])
    kernel[n_seeds, TPB, stream](
        d_md, d_z, d_gr, d_gg, np.float64(vmin), np.float64(step),
        np.float64(S["gs"]), np.float64(base0), np.float64(base_tvt),
        np.float64(S["ir"]), np.float64(S["lo"]), np.float64(S["hi"]),
        np.float64(S["last_MD"]), states, d_preds, d_liks,
    )
    preds = d_preds.copy_to_host(stream=stream).astype(np.float64)
    liks = d_liks.copy_to_host(stream=stream)
    if stream is not None:
        stream.synchronize()

    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    out = (weights[:, None] * preds).sum(0)
    if return_parts:
        return out, preds, liks
    return out


# =============================================================================
# host wrapper: batched(複数井を1回の grid で。カーネル起動/host 往復を井間で償却)
# =============================================================================
def run_ens_cuda_batched(preps, wids, n_seeds=128, scale=5.0, prec="f32",
                         rng_seed=12345, max_buf_gb=2.0):
    """複数井をまとめて処理。preds バッファ (W*n_seeds, max_n) が max_buf_gb を超えないよう
    チャンク分割し、各チャンクを1回のカーネル起動(grid = W*n_seeds blocks)で回す。
    返り値: {wid: pred(n,)}。per-well 版と別の RNG substream を使う(CV は各々検証)。
    """
    cdt = np.float32 if prec == "f32" else np.float64
    kernel = _batched_kernel(prec)
    itemsize = np.dtype(cdt).itemsize

    order = [w for w in wids if w in preps]
    out = {}
    i0 = 0
    while i0 < len(order):
        # このチャンクに詰められる井数を buf 上限から決める
        chunk, max_n, buf_cells = [], 0, 0
        i = i0
        while i < len(order):
            n = len(preps[order[i]]["md_v"])
            mn = max(max_n, n)
            cells = (len(chunk) + 1) * n_seeds * mn
            if chunk and cells * itemsize > max_buf_gb * (1 << 30):
                break
            chunk.append(order[i]); max_n = mn; buf_cells = cells
            i += 1
        _run_chunk(kernel, preps, chunk, n_seeds, scale, prec, cdt, rng_seed, out)
        i0 = i

    return out


def _run_chunk(kernel, preps, chunk, n_seeds, scale, prec, cdt, rng_seed, out):
    W = len(chunk)
    ns = [len(preps[w]["md_v"]) for w in chunk]
    max_n = max(ns)

    # ragged → flat: 各井の md/z/gr, gg を連結し (offset, len) を持たせる
    md_all, z_all, gr_all, gg_all = [], [], [], []
    md_off, gg_off = np.zeros(W, np.int64), np.zeros(W, np.int64)
    nlen = np.zeros(W, np.int64)
    gvmin = np.zeros(W, np.float64); gstep = np.zeros(W, np.float64)
    gs = np.zeros(W, np.float64); base0 = np.zeros(W, np.float64)
    base_tvt = np.zeros(W, np.float64); ir = np.zeros(W, np.float64)
    lo = np.zeros(W, np.float64); hi = np.zeros(W, np.float64); last_MD = np.zeros(W, np.float64)
    mo = go = 0
    for k, wid in enumerate(chunk):
        S = preps[wid]
        gg, vmin, step = _build_grid(S["tw_tvt"], S["tw_gr"])
        md_off[k] = mo; gg_off[k] = go; nlen[k] = len(S["md_v"])
        md_all.append(np.asarray(S["md_v"], np.float64))
        z_all.append(np.asarray(S["z_v"], np.float64))
        gr_all.append(np.asarray(S["gr_v"], cdt))
        gg_all.append(np.asarray(gg, cdt))
        gvmin[k] = vmin; gstep[k] = step; gs[k] = S["gs"]
        base0[k] = S["last_tvt"] + S["last_Z"]; base_tvt[k] = S["last_tvt"]
        ir[k] = S["ir"]; lo[k] = S["lo"]; hi[k] = S["hi"]; last_MD[k] = S["last_MD"]
        mo += len(S["md_v"]); go += len(gg)

    d_md = cuda.to_device(np.concatenate(md_all))
    d_z = cuda.to_device(np.concatenate(z_all))
    d_gr = cuda.to_device(np.concatenate(gr_all))
    d_gg = cuda.to_device(np.concatenate(gg_all))
    d_preds = cuda.device_array((W * n_seeds, max_n), dtype=cdt)
    d_liks = cuda.device_array((W, n_seeds), dtype=np.float64)
    meta = dict(
        d_md_off=cuda.to_device(md_off), d_gg_off=cuda.to_device(gg_off),
        d_nlen=cuda.to_device(nlen), d_gvmin=cuda.to_device(gvmin), d_gstep=cuda.to_device(gstep),
        d_gs=cuda.to_device(gs), d_base0=cuda.to_device(base0), d_base_tvt=cuda.to_device(base_tvt),
        d_ir=cuda.to_device(ir), d_lo=cuda.to_device(lo), d_hi=cuda.to_device(hi),
        d_last_MD=cuda.to_device(last_MD),
    )
    states = create_xoroshiro128p_states(W * n_seeds * TPB, seed=rng_seed)

    kernel[W * n_seeds, TPB](
        d_md, d_z, d_gr, d_gg, meta["d_md_off"], meta["d_gg_off"], meta["d_nlen"],
        meta["d_gvmin"], meta["d_gstep"], meta["d_gs"], meta["d_base0"], meta["d_base_tvt"],
        meta["d_ir"], meta["d_lo"], meta["d_hi"], meta["d_last_MD"],
        np.int32(n_seeds), states, d_preds, d_liks,
    )
    preds = d_preds.copy_to_host().astype(np.float64)
    liks = d_liks.copy_to_host()
    cuda.synchronize()

    for k, wid in enumerate(chunk):
        n = ns[k]
        pk = preds[k * n_seeds:(k + 1) * n_seeds, :n]
        lk = liks[k]
        wgt = np.exp((lk - lk.max()) / scale)
        wgt /= wgt.sum()
        out[wid] = (wgt[:, None] * pk).sum(0)


_BATCHED = {}


def _batched_kernel(prec):
    if prec in _BATCHED:
        return _BATCHED[prec]
    if prec == "f32":
        POS_DT, CMP_DT, normal_fn, DD_CAP = float64, float32, xoroshiro128p_normal_float32, 120.0
    else:
        POS_DT, CMP_DT, normal_fn, DD_CAP = float64, float64, xoroshiro128p_normal_float64, 600.0

    @cuda.jit
    def pf_kernel_batched(md_all, z_all, gr_all, gg_all, md_off, gg_off, nlen,
                          gvmin, gstep, gs_a, base0_a, base_tvt_a, ir_a, lo_a, hi_a, last_MD_a,
                          n_seeds, rng, preds, logliks):
        blk = cuda.blockIdx.x
        wk = blk // n_seeds        # well index within chunk
        s = blk - wk * n_seeds     # seed
        j = cuda.threadIdx.x
        g = blk * TPB + j          # 各 (well,seed,thread) が一意 substream

        pos = cuda.shared.array(TPB, dtype=POS_DT)
        rate = cuda.shared.array(TPB, dtype=CMP_DT)
        w = cuda.shared.array(TPB, dtype=CMP_DT)
        buf = cuda.shared.array(TPB, dtype=CMP_DT)
        pos2 = cuda.shared.array(TPB, dtype=POS_DT)
        rate2 = cuda.shared.array(TPB, dtype=CMP_DT)
        u0sh = cuda.shared.array(1, dtype=CMP_DT)

        moff = md_off[wk]
        goff = gg_off[wk]
        n = nlen[wk]
        glen = (gg_off[wk + 1] - goff) if (wk + 1) < md_off.shape[0] else (gg_all.shape[0] - goff)
        vmin = gvmin[wk]; step = gstep[wk]; gs = gs_a[wk]
        base0 = base0_a[wk]; base_tvt = base_tvt_a[wk]; ir = ir_a[wk]
        lo = lo_a[wk]; hi = hi_a[wk]; prev = last_MD_a[wk]

        pos[j] = base0 + 2.0 * normal_fn(rng, g)
        rate[j] = ir + 0.01 * normal_fn(rng, g)
        w[j] = 1.0 / TPB
        ll = 0.0
        cuda.syncthreads()

        for i in range(n):
            zi = z_all[moff + i]
            dm = md_all[moff + i] - prev
            if dm < 1.0:
                dm = 1.0
            rate[j] = MOM * rate[j] + VN * normal_fn(rng, g)
            p = pos[j] + rate[j] * dm + PN * normal_fn(rng, g)
            tvt = p - zi
            if tvt < lo:
                tvt = lo
            elif tvt > hi:
                tvt = hi
            pos[j] = tvt + zi
            # inline interp over gg_all[goff:goff+glen]
            tt = (tvt - vmin) / step
            gi = int(tt)
            if gi < 0:
                eg = gg_all[goff]
            elif gi >= glen - 1:
                eg = gg_all[goff + glen - 1]
            else:
                ff = tt - gi
                eg = gg_all[goff + gi] * (1.0 - ff) + gg_all[goff + gi + 1] * ff
            d = (gr_all[moff + i] - eg) / gs
            dd = d * d
            if dd > DD_CAP:
                dd = DD_CAP
            w[j] = w[j] * math.exp(-0.5 * dd)

            ws = _block_sum(w[j], buf)
            if j == 0:
                ll += math.log(ws if ws > 1e-30 else 1e-30)
            if ws > 0.0:
                w[j] = w[j] / ws
            else:
                w[j] = 1.0 / TPB

            ess_inv = _block_sum(w[j] * w[j], buf)
            if (1.0 / ess_inv) < (RESAMP * TPB):
                buf[j] = w[j]
                cuda.syncthreads()
                dstep = 1
                while dstep < TPB:
                    if j >= dstep:
                        t = buf[j - dstep]
                    else:
                        t = 0.0
                    cuda.syncthreads()
                    buf[j] += t
                    cuda.syncthreads()
                    dstep *= 2
                if j == 0:
                    u0sh[0] = xoroshiro128p_uniform_float32(rng, g) / TPB
                cuda.syncthreads()
                u = u0sh[0] + CMP_DT(j) / TPB
                lo_i = 0
                hi_i = TPB - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if buf[mid] < u:
                        lo_i = mid + 1
                    else:
                        hi_i = mid
                pos2[j] = pos[lo_i] + RP * normal_fn(rng, g)
                rate2[j] = rate[lo_i] + RR * normal_fn(rng, g)
                cuda.syncthreads()
                pos[j] = pos2[j]
                rate[j] = rate2[j]
                w[j] = 1.0 / TPB
                cuda.syncthreads()

            m = _block_sum(w[j] * ((pos[j] - zi) - base_tvt), buf)
            if j == 0:
                preds[blk, i] = base_tvt + m
            prev = md_all[moff + i]

        if j == 0:
            logliks[wk, s] = ll

    _BATCHED[prec] = pf_kernel_batched
    return pf_kernel_batched


# =============================================================================
# フォールバック付き公開エントリ(提出/ベンチ共通)
# =============================================================================
def run_ens(S, n_seeds=128, n_particles=None, scale=5.0, prec="f32", engine="auto"):
    """engine="auto": CUDA があれば GPU、無ければ pf_numba(grid) → pf_vec(numpy)。
    n_particles は互換のため受けるが GPU 版は常に TPB(=512)粒子(引数は無視)。"""
    if engine in ("cuda", "auto") and cuda_available():
        return run_ens_cuda(S, n_seeds=n_seeds, scale=scale, prec=prec)
    # --- CPU フォールバック ---
    try:
        import pf_numba
        return pf_numba.run_ens(S, n_seeds=n_seeds, n_particles=n_particles or 500,
                                scale=scale, grid=True)
    except Exception:
        import pf_vec
        return pf_vec.run_ens(S, n_seeds=n_seeds, n_particles=n_particles or 500,
                              scale=scale, bitexact=False)
