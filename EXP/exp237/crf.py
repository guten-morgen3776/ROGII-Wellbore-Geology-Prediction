"""
exp237 — 微分可能 線形鎖 CRF(= exp223/exp224 HMM のポテンシャルを学習可能にしたもの)。

★不変条件(このファイルの存在理由):
  `CRFParams()` の初期値(= lambda_HMM)で、EXP/exp224/hmm2_cpu.run_hmm2 の予測を復元する。
  → **CRF の出発点は honest 773 CV = 11.0444(HMM)**であって、exp088 の 15.35 ではない。
  検証: verify_crf.py ゲートA(|Δ| <= 0.02 ft vs numba CPU 参照)。

設計(README.md §4-5):
- 状態 (p: TVT 格子, r: dip-rate 格子)。emission / 遷移 / 初期事前 / 読み出し を lambda でパラメータ化。
- ★**物理単位でパラメータ化**(sig_p[ft], sig_r, sig_w[ft], start_sig[ft])→ 学習は粗格子、deploy は本格子で転移。
- ★**b0 = floor(mu/sp + .5) は整数シフトのまま**(mu = rates*dm - dz は幾何のみで lambda を含まない)。
  勾配は連続な tap 対数確率 lp(sig_p / sig_w 依存)経由でのみ流れる。
- ★**周辺分布は grad(logZ, u) で得る**: unary に加算するダミー u[b,t,p] を置くと
  ∂logZ/∂u[b,t,p] = Σ_r q_t(b,p,r) = q_t(b,p)(正規化済の位置事後周辺)。
  → forward だけ実装すれば FB の後ろ向きパスは autograd が導出する(hmm2_gpu の明示 backward が不要)。
- ★rate 混合は **3-tap 帯**(密 [R,R] matmul は autograd で [B,P,R,R] を毎ステップ保持 = メモリ破綻)。
- 時刻方向は `torch.utils.checkpoint`(use_reentrant=False = 高階微分対応)でチャンク分割。

dtype: 検証は CPU f64、学習は MPS/CUDA f32(MPS は f64 非対応)。params と batch の dtype は一致させる。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NEG = -1.0e18

# ---- HMM deploy config(exp223/224 と同一 = lambda_HMM 復元の基準)-----------------
HMM_CFG = dict(step=0.20, n_rates=41, rate_span=0.10, band_pad=150.0)
HMM_LAM = dict(lam=1.0, sig_p=0.07, sig_r=0.002, mom=0.998, start_sig=0.75, r0_sig=0.01)
# ★sig_p=0.07 は CPU 実装の spe = max(sig_p=0.02, 0.35*step=0.07) の「実効値」。
#   CRF では床を撤廃し spe そのものを ft 単位で学習する(exp235: sig_p は床に殺されて不活性だった)。

# 学習用の粗格子。band_pad は exp224 H1(pad150 で真値の最小マージン ~45ft)より **>=105ft 必須**。
TRAIN_CFG = dict(step=0.50, n_rates=41, rate_span=0.10, band_pad=120.0)

# 断層 wide-tap のオフセット [ft](対称。0 近傍は narrow が持つので含めない)
WIDE_FT = np.array([-16., -10., -6., -3.5, -2., -1., 1., 2., 3.5, 6., 10., 16.])

PARAM_REF = dict(   # 初期値 = lambda_HMM(l2_to_hmm の中心でもある)
    log_lam=float(np.log(HMM_LAM["lam"])),
    log_sig_p=float(np.log(HMM_LAM["sig_p"])),
    log_sig_r=float(np.log(HMM_LAM["sig_r"])),
    logit_mom=float(np.log(0.998 / 0.002)),
    log_start_sig=float(np.log(HMM_LAM["start_sig"])),
    log_r0_sig=float(np.log(HMM_LAM["r0_sig"])),
    r0_scale=1.0,
    logit_pi=-12.0, log_df=float(np.log(4.0)),
    g_s=0.0, g_m=0.0, logit_wmad=-12.0, beta_b=0.0,
    log_wpull=-12.0, log_s0=float(np.log(30.0)), log_kap=float(np.log(0.01)),
    eps_w0=-12.0, log_sig_w=float(np.log(3.0)),
    log_gamma=0.0,
)


# =====================================================================
# 1. 前処理(hmm2_gpu._prep を逐語再現 + CRF 用の追加特徴)
# =====================================================================
def prep_well(hw, tw, step=0.20, n_rates=41, rate_span=0.10, band_pad=150.0):
    """1井 -> numpy 配列。emission は z スコアの材料まで作り、非線形化は torch 側(lambda 依存)で行う。"""
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) == 0:
        return None

    ktvt = kn["TVT_input"].to_numpy(float)
    kgr = kn["GR"].to_numpy(float)
    tw_at_k = np.interp(ktvt, tw_tvt, tw_gr)

    # 初期 dip 事前 ir = pre-PS 末尾30点の median (dTVT+dZ)/dMD  (hmm2.py:29-32 と同一)
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values)
    dzz = np.diff(tail["Z"].values)
    dmm = np.diff(tail["MD"].values)
    mm = dmm > 0
    ir = float(np.median((dt + dzz)[mm] / dmm[mm])) if mm.sum() >= 3 else 0.0

    # emission sigma: 現行 deploy(std, 無較正)と exp224 Tier2-5(a=1固定 + robust offset + MAD)の両方を渡し、
    # どちらをどれだけ使うかは lambda(logit_wmad / beta_b)に決めさせる。
    gs_std = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    v = np.isfinite(kgr) & np.isfinite(tw_at_k)
    if v.sum() > 20:
        res = kgr[v] - tw_at_k[v]                       # a=1 固定(OLS の希薄化トラップ回避, exp142)
        b_rob = float(np.median(res))
        gs_mad = float(np.clip(1.4826 * np.median(np.abs(res - b_rob)), 8.0, 60.0))
    else:
        b_rob, gs_mad = 0.0, gs_std

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - band_pad)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + band_pad)
    grid = np.arange(gmin, gmax + step, step)
    gr_grid = np.interp(grid, tw_tvt, tw_gr)            # [P] 型井 GR を候補 TVT 上へ

    md = ev["MD"].to_numpy(float)
    z = ev["Z"].to_numpy(float)
    gr_raw = hw["GR"].to_numpy(float)[ev.index]         # 欠損マスク用(補間前)
    gr = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)[ev.index]
    dm = np.maximum(np.diff(np.concatenate([[float(last["MD"])], md])), 1.0)
    dz = np.diff(np.concatenate([[float(last["Z"])], z]))

    span = max(rate_span, abs(ir) + 0.04)               # ★井ごと(exp235 の batched バグはここ)
    rates = np.linspace(-span, span, n_rates)
    start_p = float((last_tvt - gmin) / step)

    # ---- CRF 追加特徴 ----
    s_p = np.abs(np.gradient(gr_grid, step))            # 型井 GR の局所情報量 |dGR/dTVT|(p)
    s_p = (s_p - s_p.mean()) / (s_p.std() + 1e-6)       # per-well 標準化

    miss = (~np.isfinite(gr_raw)).astype(np.float64)    # GR 欠損(=補間値)フラグ

    W = 31
    ker = np.ones(W) / W
    pad = np.pad(gr, (W // 2, W // 2), mode="edge")
    gmed = np.convolve(pad, ker, mode="valid")[:len(gr)]
    g2 = np.convolve(np.pad(gr ** 2, (W // 2, W // 2), mode="edge"), ker, mode="valid")[:len(gr)]
    d1 = np.abs(np.diff(np.concatenate([[gr[0]], gr]))) / gs_std      # |dGR|/sigma
    d2 = np.abs(gr - gmed) / gs_std                                   # 局所中央からの乖離
    d3 = np.sqrt(np.maximum(g2 - gmed ** 2, 0.0)) / gs_std            # 局所ボラティリティ
    xj = np.stack([np.clip(d1, 0, 6), np.clip(d2, 0, 6), np.clip(d3, 0, 6), miss], 1)   # [T,4]

    return dict(
        grid=grid, gr_grid=gr_grid, s_p=s_p, gr=gr, miss=miss, xj=xj,
        dmd=md - float(last["MD"]), dm=dm, dz=dz, rates=rates, sp=float(step),
        gs_std=gs_std, gs_mad=gs_mad, b_rob=b_rob,
        start_p=start_p, last_tvt=last_tvt, r0=ir,
        ev_index=ev.index.values, tvt_input=hw["TVT_input"].to_numpy(float),
    )


# =====================================================================
# 2. パラメータ(lambda)
# =====================================================================
class CRFParams(nn.Module):
    """初期値 = lambda_HMM。use_* を全て False にすると構造的に現行 HMM そのものになる。"""

    def __init__(self, use_tstud=False, use_emgate=False, use_jump=False,
                 use_pull=False, use_gamma=False, use_calib=False, dtype=torch.float64):
        super().__init__()
        self.use_tstud, self.use_emgate, self.use_jump = use_tstud, use_emgate, use_jump
        self.use_pull, self.use_gamma, self.use_calib = use_pull, use_gamma, use_calib
        self.dt = dtype
        for k, v in PARAM_REF.items():
            setattr(self, k, nn.Parameter(torch.tensor(v, dtype=dtype)))
        self.eps_w = nn.Parameter(torch.zeros(4, dtype=dtype))

    def vals(self):
        return dict(
            lam=self.log_lam.exp(), sig_p=self.log_sig_p.exp(), sig_r=self.log_sig_r.exp(),
            mom=torch.sigmoid(self.logit_mom), start_sig=self.log_start_sig.exp(),
            r0_sig=self.log_r0_sig.exp(), r0_scale=self.r0_scale,
            pi=torch.sigmoid(self.logit_pi), df=self.log_df.exp(),
            g_s=self.g_s, g_m=self.g_m, w_mad=torch.sigmoid(self.logit_wmad), beta_b=self.beta_b,
            wpull=self.log_wpull.exp(), s0=self.log_s0.exp(), kap=self.log_kap.exp(),
            eps_w0=self.eps_w0, eps_w=self.eps_w, sig_w=self.log_sig_w.exp(),
            gamma=self.log_gamma.exp(),
        )

    def l2_to_hmm(self):
        """★正則化は 0 でなく lambda_HMM に向けて引く(exp088「自由に動かすと +11ft」への構造的防御)。"""
        tot = self.eps_w.pow(2).sum()
        for k, v in PARAM_REF.items():
            p = getattr(self, k)
            tot = tot + (p - torch.as_tensor(v, dtype=p.dtype, device=p.device)).pow(2)
        return tot

    def report(self):
        v = {k: float(getattr(self, k).detach()) for k in PARAM_REF}
        w = self.vals()
        return dict(raw=v, lam=float(w["lam"]), sig_p=float(w["sig_p"]), sig_r=float(w["sig_r"]),
                    mom=float(w["mom"]), start_sig=float(w["start_sig"]), r0_sig=float(w["r0_sig"]),
                    pi=float(w["pi"]), gamma=float(w["gamma"]), sig_w=float(w["sig_w"]),
                    eps0=float(torch.sigmoid(w["eps_w0"])), eps_w=[float(x) for x in w["eps_w"]])


# =====================================================================
# 3. バッチ組み立て(ragged T = 恒等パッド / ragged P = NEG マスク)
# =====================================================================
def build_batch(preps, device="cpu", dtype=torch.float64):
    dev = torch.device(device)
    B = len(preps)
    Tw = [len(S["dm"]) for S in preps]
    Pw = [len(S["grid"]) for S in preps]
    R = len(preps[0]["rates"])
    Tm, Pm = max(Tw), max(Pw)

    gr = np.zeros((B, Tm)); miss = np.zeros((B, Tm)); xj = np.zeros((B, Tm, 4)); dmd = np.zeros((B, Tm))
    dm = np.ones((B, Tm)); dz = np.zeros((B, Tm))
    grid = np.zeros((B, Pm)); gr_grid = np.zeros((B, Pm)); s_p = np.zeros((B, Pm))
    rates = np.zeros((B, R)); scal = np.zeros((B, 6))
    for b, S in enumerate(preps):
        t, p = Tw[b], Pw[b]
        gr[b, :t] = S["gr"]; miss[b, :t] = S["miss"]; xj[b, :t] = S["xj"]; dmd[b, :t] = S["dmd"]
        dm[b, :t] = S["dm"]; dz[b, :t] = S["dz"]
        grid[b, :p] = S["grid"]; gr_grid[b, :p] = S["gr_grid"]; s_p[b, :p] = S["s_p"]
        rates[b] = S["rates"]
        scal[b] = [S["gs_std"], S["gs_mad"], S["b_rob"], S["start_p"], S["last_tvt"], S["r0"]]

    def T(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dev, dtype)

    t_mask = T((np.arange(Tm)[None, :] < np.array(Tw)[:, None]).astype(np.float64))     # [B,T] 1/0
    p_pad = torch.from_numpy(
        (np.arange(Pm)[None, :] >= np.array(Pw)[:, None])).to(dev)                       # [B,P] bool
    return dict(gr=T(gr), miss=T(miss), xj=T(xj), dmd=T(dmd), dm=T(dm), dz=T(dz),
                grid=T(grid), gr_grid=T(gr_grid), s_p=T(s_p), rates=T(rates), scal=T(scal),
                t_mask=t_mask, p_pad=p_pad, Pw=torch.tensor(Pw, device=dev),
                sp=float(preps[0]["sp"]), B=B, T=Tm, P=Pm, R=R, Tw=Tw, Pw_list=Pw,
                device=dev, dtype=dtype)


# =====================================================================
# 4. ポテンシャル(lambda 依存・微分可能)
# =====================================================================
def build_potentials(par: CRFParams, ba, wide_ft=WIDE_FT):
    v = par.vals()
    dev, dt = ba["device"], ba["dtype"]
    B, Tm, P, R, sp = ba["B"], ba["T"], ba["P"], ba["R"], ba["sp"]
    tmask = ba["t_mask"]                                          # [B,T]

    gs_std, gs_mad, b_rob = ba["scal"][:, 0], ba["scal"][:, 1], ba["scal"][:, 2]
    start_p, r0 = ba["scal"][:, 3], ba["scal"][:, 5]

    # ---------- unary [B,T,P] ----------
    gs = (1 - v["w_mad"]) * gs_std + v["w_mad"] * gs_mad if par.use_calib else gs_std
    b_use = v["beta_b"] * b_rob if par.use_calib else torch.zeros_like(b_rob)
    gr_ref = ba["gr_grid"] + b_use[:, None]                                       # [B,P]
    z2 = ((ba["gr"][:, :, None] - gr_ref[:, None, :]) / gs[:, None, None]) ** 2   # [B,T,P]
    em = -0.5 * torch.clamp(z2, max=600.0)                                        # Gauss(現行)
    if par.use_tstud:
        em = (1 - v["pi"]) * em + v["pi"] * (-0.5 * (v["df"] + 1.0) * torch.log1p(z2 / v["df"]))

    if par.use_emgate:                                                            # 観測条件付き emission 温度
        gate = torch.exp(v["g_s"] * ba["s_p"][:, None, :] + v["g_m"] * ba["miss"][:, :, None])
        em = gate * em
    unary = v["lam"] * em

    if par.use_pull:                                                              # persistence 引力(init 0)
        d = ba["grid"][:, None, :] - ba["scal"][:, 4][:, None, None]
        wdt = v["s0"] ** 2 + v["kap"] * ba["dmd"][:, :, None].clamp(min=0.0)
        unary = unary - v["wpull"] * d ** 2 / wdt

    unary = unary * tmask[:, :, None]                                             # t>=Tw は emission 0(恒等)
    unary = unary.masked_fill(ba["p_pad"][:, None, :], NEG)                       # p>=Pw は常に NEG

    # ---------- rate カーネル: 3-tap 帯 lrk[B,T,R,3] = [log pm(r->r-1), log mid, log pp(r->r+1)] ----------
    rates, dm, dz = ba["rates"], ba["dm"], ba["dz"]
    sr = (rates[:, 1] - rates[:, 0])[:, None]                                     # [B,1]
    v_r = (v["sig_r"] * torch.sqrt(dm) / sr) ** 2                                 # [B,T]
    m_r = -(1.0 - v["mom"]) * rates[:, None, :] * dm[:, :, None] / sr[:, :, None] # [B,T,R]
    pp = (0.5 * (v_r[:, :, None] + m_r)).clamp(min=1e-12)
    pm = (0.5 * (v_r[:, :, None] - m_r)).clamp(min=1e-12)
    tot = pp + pm
    sc = torch.where(tot > 0.9, 0.9 / tot, torch.ones_like(tot))
    pp, pm = pp * sc, pm * sc
    lrk = torch.stack([torch.log(pm), torch.log(1.0 - pp - pm), torch.log(pp)], dim=-1)   # [B,T,R,3]
    ident3 = torch.tensor([NEG, 0.0, NEG], dtype=dt, device=dev)
    lrk = lrk * tmask[:, :, None, None] + ident3 * (1 - tmask[:, :, None, None])  # 恒等パッド

    # ---------- 位置カーネル ----------
    mu = rates[:, None, :] * dm[:, :, None] - dz[:, :, None]                      # [B,T,R]
    b0 = torch.floor(mu / sp + 0.5).long() * tmask.long()[:, :, None]             # ★整数 = 定数(勾配なし)
    k5 = torch.arange(5, device=dev, dtype=dt) - 2.0
    d_n = (b0.to(dt)[:, :, :, None] + k5) * sp - mu[:, :, :, None]                # [B,T,R,5]
    lp_n = -0.5 * (d_n / v["sig_p"]) ** 2
    lp_n = lp_n - torch.logsumexp(lp_n, dim=3, keepdim=True)
    delta5 = torch.full((5,), NEG, dtype=dt, device=dev); delta5[2] = 0.0
    lp_n = lp_n * tmask[:, :, None, None] + delta5 * (1 - tmask[:, :, None, None])

    pot = dict(unary=unary, lrk=lrk, b0=b0, lp_n=lp_n,
               start_p=start_p, r0=v["r0_scale"] * r0, start_sig=v["start_sig"],
               r0_sig=v["r0_sig"], rates=rates)

    # ---------- 断層ジャンプ(wide-tap, Cauchy = 重い裾)----------
    if par.use_jump:
        off_cell = torch.round(torch.as_tensor(wide_ft, dtype=dt, device=dev) / sp).long()   # 定数
        d_w = (b0.to(dt)[:, :, :, None] + off_cell.to(dt)) * sp - mu[:, :, :, None]
        lp_w = -torch.log1p((d_w / v["sig_w"]) ** 2)
        lp_w = lp_w - torch.logsumexp(lp_w, dim=3, keepdim=True)
        logit_eps = v["eps_w0"] + (ba["xj"] * v["eps_w"]).sum(-1)                 # [B,T]
        pot.update(lp_w=lp_w, off_cell=off_cell,
                   log_eps=F.logsigmoid(logit_eps) * tmask + NEG * (1 - tmask),   # 恒等パッドで jump 無効
                   log_1meps=F.logsigmoid(-logit_eps) * tmask)
    return pot


# =====================================================================
# 5. forward(logZ)。周辺分布は grad(logZ, u)。
# =====================================================================
def _rate_mix(A, lrk_t):
    """tmp[b,p,r2] = logsumexp_{r in {r2-1,r2,r2+1}} ( A[b,p,r] + lrk[b,t,r, r2-r+1] )。3-tap 帯。"""
    B, P, R = A.shape
    from_dn = A[:, :, :-1] + lrk_t[:, None, :-1, 2]        # r = r2-1 (up-shift: pp)
    from_up = A[:, :, 1:] + lrk_t[:, None, 1:, 0]          # r = r2+1 (dn-shift: pm)
    stay = A + lrk_t[:, None, :, 1]
    negcol = torch.full((B, P, 1), NEG, dtype=A.dtype, device=A.device)
    a = torch.cat([negcol, from_dn], dim=2)                # r2=0 は from_dn 無し
    c = torch.cat([from_up, negcol], dim=2)                # r2=R-1 は from_up 無し
    return torch.logsumexp(torch.stack([a, stay, c], dim=0), dim=0)


def _step(A, t, pot, ba, u_t):
    B, P, R = ba["B"], ba["P"], ba["R"]
    dev = ba["device"]
    tmp = _rate_mix(A, pot["lrk"][:, t])                                   # [B,P,R]

    p_idx = torch.arange(P, device=dev).view(1, P, 1, 1)
    Pw = ba["Pw"].view(B, 1, 1, 1)

    def taps(off, lp):
        src = p_idx - off                                                  # [B,P,R,K] p1 = p2 - shift
        valid = (src >= 0) & (src < Pw)
        g = torch.gather(tmp.unsqueeze(-1).expand(B, P, R, off.shape[-1]), 1, src.clamp(0, P - 1))
        return torch.logsumexp((g + lp.unsqueeze(1)).masked_fill(~valid, NEG), dim=3)

    k5 = torch.arange(5, device=dev).view(1, 1, 1, 5) - 2
    narrow = taps(pot["b0"][:, t].view(B, 1, R, 1) + k5, pot["lp_n"][:, t])

    if "lp_w" in pot:
        wide = taps(pot["b0"][:, t].view(B, 1, R, 1) + pot["off_cell"].view(1, 1, 1, -1), pot["lp_w"][:, t])
        cur = torch.logsumexp(torch.stack([
            pot["log_1meps"][:, t].view(B, 1, 1) + narrow,
            pot["log_eps"][:, t].view(B, 1, 1) + wide], dim=0), dim=0)
    else:
        cur = narrow
    return cur + (pot["unary"][:, t] + u_t).unsqueeze(-1)                   # emission は r 一様に加算


def _init_A(pot, ba):
    B, P = ba["B"], ba["P"]
    dt, dev, sp = ba["dtype"], ba["device"], ba["sp"]
    pcol = torch.arange(P, device=dev, dtype=dt).view(1, P)
    lp0 = -0.5 * (((pcol - pot["start_p"].view(B, 1)) * sp) / pot["start_sig"]) ** 2   # [B,P]
    skip = lp0 < -60.0
    rate_term = -0.5 * ((pot["rates"] - pot["r0"].view(B, 1)) / pot["r0_sig"]) ** 2    # [B,R]
    A = lp0[:, :, None] + rate_term[:, None, :]
    return torch.where((skip | ba["p_pad"])[:, :, None], torch.full_like(A, NEG), A)


def forward_logZ(par, ba, u, chunk=32, use_ckpt=True):
    pot = build_potentials(par, ba)
    A = _init_A(pot, ba)

    def run(A_in, t0, t1):
        for t in range(t0, t1):
            A_in = _step(A_in, t, pot, ba, u[:, t])
        return A_in

    for t0 in range(0, ba["T"], chunk):
        t1 = min(t0 + chunk, ba["T"])
        if use_ckpt and torch.is_grad_enabled():
            A = checkpoint(run, A, t0, t1, use_reentrant=False)
        else:
            A = run(A, t0, t1)
    return torch.logsumexp(A.reshape(ba["B"], -1), dim=1)                   # [B]


def posterior_mean(par, ba, chunk=32, use_ckpt=True, create_graph=True):
    """事後周辺平均 [B,T](微分可能)と 周辺分布 q [B,T,P] を返す。"""
    u = torch.zeros((ba["B"], ba["T"], ba["P"]), dtype=ba["dtype"],
                    device=ba["device"], requires_grad=True)
    logZ = forward_logZ(par, ba, u, chunk=chunk, use_ckpt=use_ckpt)
    (q,) = torch.autograd.grad(logZ.sum(), u, create_graph=create_graph)    # [B,T,P] = 正規化済 posterior
    if par.use_gamma:                                                       # power posterior(読み出しの学習)
        q = torch.softmax(par.vals()["gamma"] * torch.log(q.clamp_min(1e-30)), dim=-1)
        q = q.masked_fill(ba["p_pad"][:, None, :], 0.0)
        q = q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    return (q * ba["grid"][:, None, :]).sum(-1), q


def soft_cll_loss(par, ba, y, mask, tau=2.0, chunk=16, use_ckpt=True):
    """★学習用の損失 = 部分ラベル CRF の条件付き負対数尤度(soft-CLL)。

        L = logZ_free - logZ_clamped,
        logZ_clamped = 真値の許容カーネル log N(grid[p]; y_t, tau) を全 t の unary に足した分配関数。

    tau -> 0 で「真の位置経路」の厳密 CLL に一致する(rate は周辺化)。L >= 0。

    ★なぜ事後平均の MSE でなくこれなのか(実測に基づく設計判断, 2026-07-14):
      MSE-on-mean は q = grad(logZ, u) を経由するため **二階微分(create_graph=True)** が要り、
      その瞬間 torch.utils.checkpoint が無効化される(再計算グラフを保持するため)。
      実測: B=2 / T=1200 / P=481 で **RSS 9.0GB**(ローカル PC が落ちた)。B=8/T=4900 なら ~150GB で実行不能。
      soft-CLL は **一階微分のみ**なので checkpoint が正しく効き、メモリはチャンク幅で頭打ちになる。
      読み出しの sharpening(gamma)は FB を変えないので、**学習後に 1 次元探索で後付け**すればよい。
    """
    B, T, P = ba["B"], ba["T"], ba["P"]
    zero = torch.zeros((B, T, P), dtype=ba["dtype"], device=ba["device"])
    lz_free = forward_logZ(par, ba, zero, chunk=chunk, use_ckpt=use_ckpt)

    d = ba["grid"][:, None, :] - y[:, :, None]                       # [B,T,P]
    uc = (-0.5 * (d / tau) ** 2) * mask[:, :, None]                  # 観測が無い t(パッド)は 0
    lz_cl = forward_logZ(par, ba, uc, chunk=chunk, use_ckpt=use_ckpt)
    return (lz_free - lz_cl).sum() / mask.sum()


def predict(par, preps, device="cpu", dtype=torch.float64, chunk=64):
    """勾配は使わないが q は grad で得るので enable_grad が要る(パラメータ勾配は作らない)。"""
    ba = build_batch(preps, device, dtype)
    with torch.enable_grad():
        mean, _ = posterior_mean(par, ba, chunk=chunk, create_graph=False)
    mean = mean.detach().cpu().numpy()
    out = []
    for b, S in enumerate(preps):
        pred = S["tvt_input"].copy()
        pred[S["ev_index"]] = mean[b, :len(S["dm"])]
        out.append(dict(pred=pred, mean_eval=mean[b, :len(S["dm"])], ev_index=S["ev_index"]))
    return out
