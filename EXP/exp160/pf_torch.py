"""
変種4: GPU PF (torch)。device = CUDA(本番) > MPS(ローカルMac) > CPU フォールバック。

設計の要点(GPU で効かせるため):
  - 全粒子 (Sd, N) を device 上の 1 テンソルで保持。propagation/補間/尤度/重み/resample を
    全 seed×粒子 一括で実行。
  - **step ループを sync-free に**: resample 判定の if (mask.any()) は host 同期を生むため避け、
    毎 step「resample 計算を全 seed 分やって torch.where(n_eff<thr) で選ぶ」。masked seed では
    結果は条件版と同一、unmasked seed は捨てるだけ(余分計算は GPU では安い)。これで step 毎の
    CPU-GPU 同期が消え、GPU 稼働率が上がる。
  - 補間も systematic resample も torch.searchsorted の batched(行ごと独立)で実装。
  - float32(MPS は float64 非対応 / CUDA でも float32 が速い)。RNG/精度が exp011 と異なるため
    CV 同等性で検証する。

注意: 逐次 step は本質的に直列(状態依存)。1 step の (Sd,N)=64k は GPU には小さく、MPS では
カーネル起動オーバヘッドが効く。CUDA + 大バッチ(多seed/多well同時)でこそ本領。ベンチで実測する。
"""
import os
import numpy as np
import torch

from pf_common import MOM, VN, PN, RP, RR, RESAMP


def pick_device():
    env = os.environ.get("EXP160_DEVICE")
    if env:
        return torch.device(env)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _interp(x, xp, fp):
    """(Sd,N) を昇順テーブル (xp,fp) で線形補間。範囲外は端値(np.interp と同挙動)。"""
    xc = torch.clamp(x, xp[0], xp[-1])
    idx = torch.searchsorted(xp, xc.reshape(-1), right=True).clamp(1, xp.numel() - 1)
    x0 = xp[idx - 1]; x1 = xp[idx]
    y0 = fp[idx - 1]; y1 = fp[idx]
    denom = x1 - x0
    # tw_tvt が float32 化で連続重複すると denom=0 → 0/0=NaN。np.interp に倣い端点値を返す。
    t = torch.where(denom > 0, (xc.reshape(-1) - x0) / torch.where(denom > 0, denom, torch.ones_like(denom)),
                    torch.zeros_like(denom))
    return (y0 + t * (y1 - y0)).reshape(x.shape)


def run_filter(S, n_seeds=128, n_particles=500, seed0=0, device=None, dtype=torch.float32):
    dev = device or pick_device()
    Sd, N = n_seeds, n_particles
    # device 上で直接生成(CPU→device 転送を避ける)。MPS は Generator(device) 非対応版が
    # あるため global generator を manual_seed。cuda/cpu は device generator を使う。
    if dev.type == "mps":
        torch.manual_seed(seed0)
        randn = lambda: torch.randn(Sd, N, device=dev, dtype=dtype)
        unif = lambda: torch.rand(Sd, 1, device=dev, dtype=dtype)
    else:
        g = torch.Generator(device=dev); g.manual_seed(seed0)
        randn = lambda: torch.randn(Sd, N, generator=g, device=dev, dtype=dtype)
        unif = lambda: torch.rand(Sd, 1, generator=g, device=dev, dtype=dtype)

    # md/z/gr は host scalar として step ごとに渡す(device tensor の indexing→.item() による
    # per-step host 同期を避けるのが MPS/CUDA 効率の要)。tw テーブルのみ device に置く。
    md_h = S["md_v"]; z_h = S["z_v"]; gr_h = S["gr_v"]
    tw_tvt = torch.as_tensor(S["tw_tvt"], dtype=dtype, device=dev)
    tw_gr = torch.as_tensor(S["tw_gr"], dtype=dtype, device=dev)
    gs = float(S["gs"]); lo = float(S["lo"]); hi = float(S["hi"])
    n = len(md_h)
    base = float(S["last_tvt"] + S["last_Z"])
    arN = torch.arange(N, device=dev, dtype=dtype) / N
    # dm を host で前計算(状態非依存)
    prev = np.concatenate([[S["last_MD"]], md_h[:-1]])
    dm_h = np.maximum(md_h - prev, 1.0)

    pos = base + 2.0 * randn()
    rate = float(S["ir"]) + 0.01 * randn()
    w = torch.full((Sd, N), 1.0 / N, device=dev, dtype=dtype)
    preds = torch.empty((Sd, n), device=dev, dtype=dtype)
    log_lik = torch.zeros(Sd, device=dev, dtype=dtype)

    for i in range(n):
        dm = float(dm_h[i]); zi = float(z_h[i]); gri = float(gr_h[i])
        rate = MOM * rate + VN * randn()
        pos = pos + rate * dm + PN * randn()
        tvt_p = torch.clamp(pos - zi, lo, hi)
        pos = tvt_p + zi

        eg = _interp(tvt_p, tw_tvt, tw_gr)
        d = (gri - eg) / gs
        lk = torch.exp(-0.5 * torch.clamp(d * d, max=600.0)).clamp_min(1e-30)
        avg_lk = (w * lk).sum(1)
        log_lik = log_lik + torch.log(avg_lk.clamp_min(1e-30))
        w = w * lk
        ws = w.sum(1, keepdim=True)
        w = torch.where(ws > 0, w / ws, torch.full_like(w, 1.0 / N))

        n_eff = 1.0 / (w * w).sum(1)                                  # (Sd,)
        mask = (n_eff < RESAMP * N).unsqueeze(1)                      # (Sd,1)
        # systematic resample を全 seed 分 batched 計算(searchsorted は行独立)
        cum = torch.cumsum(w, dim=1)
        u = unif() * (1.0 / N) + arN.unsqueeze(0)                     # (Sd,N)
        idx = torch.searchsorted(cum, u).clamp(0, N - 1)
        pos_r = torch.gather(pos, 1, idx) + RP * randn()
        rate_r = torch.gather(rate, 1, idx) + RR * randn()
        pos = torch.where(mask, pos_r, pos)
        rate = torch.where(mask, rate_r, rate)
        w = torch.where(mask, torch.full_like(w, 1.0 / N), w)

        preds[:, i] = (w * (pos - zi)).sum(1)

    return preds, log_lik


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, device=None):
    preds, liks = run_filter(S, n_seeds=n_seeds, n_particles=n_particles, device=device)
    weights = torch.exp((liks - liks.max()) / scale)
    weights = weights / weights.sum()
    out = (weights.unsqueeze(1) * preds).sum(0)
    return out.detach().to("cpu").numpy().astype(np.float64)
