"""
exp231 GPU PF エンジン — [EXP/exp219/gpu/pf_gpu_engine.py] の momentum engine(base/stiff/combined)を
**そのまま vendor** し、PF 特徴生成に必要な 2 点だけ足したもの。

  追加点(これだけ):
    1. run_batched(..., with_std=True)  → out[wid]["std"] = per-seed preds の点別 std  (= pf_seedstd)
    2. run_batched(..., with_liks=True) → out[wid]["liks"] = log-lik (Sd,)              (診断用)
  cseg kernel は exp231 では使わないので vendor していない。

★なぜ exp180/pf_cuda.py でなく exp219/gpu を使うか(ユーザ指定=「忠実 GPU ポート(exp180 pf_cuda)」への逸脱申告):
  a) exp219 の momentum kernel は **exp180 の fused kernel を verbatim 継承**(exp219/gpu/pf_gpu_engine.py:4)。
     pn_mult=1.0 / variant='base' は exp180 base と **同一アルゴリズム**(verify231 T2 でビット一致を実測)。
  b) exp180/pf_cuda.py は **combined(REF=1, 自ビルド×型井 ramp)を実装していない**。ところが aug_top50 で
     生き残っている PF 特徴は `pf_combined_d`(重要度 #2)と `pf_seedstd` の 2 本だけ = **combined 無しでは
     そもそも本実験が成立しない**。
  c) exp230 が**推論時に実際に回すのがこの exp219 GPU エンジン**。train 特徴も同じエンジンで作れば
     train/test の PF 実現が揃い、exp230 README の「CB は numba-MT 実現値で学習済ゆえ GPU PF を流用できない」
     という制約が外れる(= CB のテスト特徴生成 90-135 分を GPU PF の使い回しで消せる → exp230 ≈3.0-3.5h → ≈1.7h)。

  ∴ 「同一アルゴリズムの GPU 版に差し替える」というユーザ意図には忠実、かつ実利のある側の実装を選んだ。
  vendor 元との**ビット一致は verify231 T1 でゲート**している(drift 検出)。

CPU 正準(EXP/exp166/pf_engine.py)との構造差(exp186 で計測済・制御不能):
  粒子 500→TPB(512) / RNG MT19937→xoroshiro128p / f32 モードの尤度 dd cap=120(CPU は 600)。
  → PF standalone の CV は ~+0.09ft シフトするが、これは seed 実現 draw であって品質差ではない。
"""
import os
import math
import numpy as np

# exp011/exp160/exp166 と同一ハイパラ(EXP/exp160/pf_common.py と同値。verify231 T0 で照合)
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5

TPB = int(os.environ.get("EXP180_TPB", "512"))     # vendor 元と同じ env 名を使う(挙動を変えない)
assert (TPB & (TPB - 1)) == 0, "TPB must be a power of 2"

from numba import cuda, float32, float64
from numba.cuda.random import (create_xoroshiro128p_states,
    xoroshiro128p_normal_float32, xoroshiro128p_normal_float64,
    xoroshiro128p_uniform_float32)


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
    """buf 上限で井をチャンク分割(exp180/184/219 と同一ロジック)。"""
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
# momentum engine: base / stiff(pn_mult) / combined(REF)   ★exp219/gpu から verbatim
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
        # ★1 行 1 宣言(vendor 元は `;` で同一行に並べている)。実 GPU では完全に等価だが、
        #   numba の **CUDASIM は shared.array の割当を「呼び出し元の行番号」でキーイング**するため、
        #   同一行に 2 つ書くと pos↔rate / w↔buf / pos2↔rate2 が **同じバッファにエイリアス**して
        #   ローカル検証が丸ごと壊れる(粒子が clip 境界に張り付き log_lik>0 になる)。
        #   → 行を割ることで CUDASIM でも正しく走り、verify231 の数値ゲートが機能する。
        pos = cuda.shared.array(TPB, dtype=POS_DT)
        rate = cuda.shared.array(TPB, dtype=CMP_DT)
        w = cuda.shared.array(TPB, dtype=CMP_DT)
        buf = cuda.shared.array(TPB, dtype=CMP_DT)
        pos2 = cuda.shared.array(TPB, dtype=POS_DT)
        rate2 = cuda.shared.array(TPB, dtype=CMP_DT)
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

    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0,
                    with_std=False, with_liks=False, with_branch=False):
        """返り {wid: {scale: pred(n,), ["std": (n,)], ["liks": (Sd,)], ["seed_level": (Sd,)]}}。

        scales に複数 scale を渡すと同一 per-seed から lik 加重 mean を各 scale で作る
        (= numba の eng.combine(preds, liks, s) と同一式)。
        ★exp231 追加: with_std=True で per-seed preds の点別 std(= exp170 の pf_seedstd = pb.std(axis=0))。
        ★exp272 追加: with_branch=True で **seed-branch 二峰ヘッジ**に必要な per-seed 統計を返す:
            out[wid]["seed_level"] = per-seed の評価ゾーン中央値 level (Sd,)  = 各 seed が言う datum
            out[wid]["liks"]       = per-seed log-lik (Sd,)                  = seed 重みの素
          ★prep_well の md_v/true は eval ゾーンのみ(=pk の全行が評価点)なので nanmedian(pk,axis=1) が
           そのまま公開 NB の nanmedian(pred_arr[:, eval_mask], axis=1) に一致する(別途 eval_mask 不要)。
          2 クラスタ分割・shift は NB 側(pure numpy)で行い、GPU を回さずにハイパラを掃引できるようにする。
        """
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
                if with_std:
                    out[wid]["std"] = pk.std(axis=0)      # ← exp170: pf_seedstd = pb.std(axis=0)(unweighted)
                if with_liks:
                    out[wid]["liks"] = lk
                if with_branch:
                    out[wid]["seed_level"] = np.nanmedian(pk, axis=1)   # (Sd,) 各 seed の評価ゾーン中央値 datum
                    out[wid]["liks"] = lk                               # (Sd,) seed 重み用(with_liks と冪等)
        return out

    return dict(run_batched=run_batched, variant=variant, pn_mult=pn_mult, REF=REF)


# =============================================================================
# build 参照(REF=1)のセットアップ — EXP/exp170/exp170_build_feats.py build_setup と同一
# =============================================================================
def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def make_ref(tvt, gr):
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2:
        return None, None
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    u, idx = np.unique(tvt, return_inverse=True)
    g = np.zeros_like(u); c = np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0)
    return u, g / c


def build_setup(hw, n_eval, ev_X, ev_Y):
    """自ビルド区間(incl<85°)の GR-vs-TVT 参照 + 距離減衰 ramp 重み(exp132)。exp170 と同一。"""
    hw = hw.copy(); hw["incl"] = incl_deg(hw)
    hor = hw.incl.values >= 85
    il = int(np.argmax(hor)) if hor.any() else len(hw)
    build = hw.iloc[:il]
    Ta, Ga = make_ref(build.TVT_input.values, build.GR.values)
    if Ta is None or len(Ta) < 2:
        return dict(has_build=False)
    ggb, vminb, stepb = _build_grid(Ta, Ga)
    bx, by = build.X.values, build.Y.values
    if len(bx) > 0:
        d_ev = np.sqrt((ev_X[:, None] - bx[None, :]) ** 2 + (ev_Y[:, None] - by[None, :]) ** 2).min(axis=1)
    else:
        d_ev = np.full(n_eval, 1e9)
    w_steps = np.clip(1.0 - d_ev / 2400.0, 0.0, 1.0).astype(np.float64)
    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,
                a0b=float(Ta[0]), a1b=float(Ta[-1]), w_steps=w_steps)
