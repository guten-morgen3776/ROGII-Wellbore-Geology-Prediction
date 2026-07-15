"""
exp227 — 純GR WARP(exp204/207)を GPU(CUDA/Kaggle T4)で学習し 773 honest CV を算出する
自己完結ライブラリ。ノート `train_warp_cv_gpu.ipynb` に各セルとして埋め込む本体。

exp207 と同一の枠組み(SCA-U2Net backbone + typewell cross-attention + dTVT cumsum 積分 +
純GR 15ch特徴 + 同一 recovered_fold 分割 + EMA)を **device 非依存**に書き直したもの。
device は cuda(Kaggle T4)→ mps(ローカルMac)→ cpu の順で自動選択。

検証: ローカル train_ablation の all_cumsum(=同一設定)が exp207 を pooled 11.3089・全fold bit一致で
再現済。本 lib は同ロジックを CUDA でも動くように移植(RNG stream 差で bit一致はしないが CV は ~11.3)。
"""
import os, time, math, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader

# ── device: cuda(Kaggle T4) → mps(Mac) → cpu ────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                            else "cpu"))

TW_T = 192   # typewell を resample する固定トークン数(exp204 と一致)


# ═══════════════════════ モデル: SCA-U2Net(exp140/src/model.py 忠実移植) ═══════════════════════
@dataclass
class UNetRegConfig:
    in_ch: int = 15
    mid_ch: int = 16
    out_ch: int = 64
    sam_kernel: int = 7
    cam_reduction: int = 16


class REBNCONV(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


def _upsample_like(x, target_len):
    return F.interpolate(x, size=target_len, mode="linear", align_corners=False)


class RSU(nn.Module):
    def __init__(self, height, in_ch, mid_ch, out_ch):
        super().__init__()
        assert height >= 2
        self.height = height
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.enc = nn.ModuleList([REBNCONV(out_ch, mid_ch)])
        for _ in range(1, height - 1):
            self.enc.append(REBNCONV(mid_ch, mid_ch))
        self.bottleneck = REBNCONV(mid_ch, mid_ch, dilation=2)
        self.dec = nn.ModuleList()
        for _ in range(height - 2):
            self.dec.append(REBNCONV(mid_ch * 2, mid_ch))
        self.dec_last = REBNCONV(mid_ch * 2, out_ch)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)

    def forward(self, x):
        hxin = self.rebnconvin(x)
        enc_feats = [self.enc[0](hxin)]
        for i in range(1, self.height - 1):
            enc_feats.append(self.enc[i](self.pool(enc_feats[-1])))
        hx = self.bottleneck(enc_feats[-1])
        hx = self.dec[0](torch.cat([hx, enc_feats[-1]], dim=1))
        for i in range(1, self.height - 1):
            skip = enc_feats[self.height - 2 - i]
            hx = _upsample_like(hx, skip.shape[-1])
            hx = self.dec[i](torch.cat([hx, skip], dim=1)) if i < self.height - 2 else self.dec_last(torch.cat([hx, skip], dim=1))
        return hx + hxin


class RSU4F(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dilation=1)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dilation=2)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dilation=4)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dilation=8)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dilation=4)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dilation=2)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dilation=1)

    def forward(self, x):
        hxin = self.rebnconvin(x)
        hx1 = self.rebnconv1(hxin)
        hx2 = self.rebnconv2(hx1)
        hx3 = self.rebnconv3(hx2)
        hx4 = self.rebnconv4(hx3)
        hx3d = self.rebnconv3d(torch.cat([hx4, hx3], dim=1))
        hx2d = self.rebnconv2d(torch.cat([hx3d, hx2], dim=1))
        hx1d = self.rebnconv1d(torch.cat([hx2d, hx1], dim=1))
        return hx1d + hxin


class SAM(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1):
        max_c = torch.max(y1, dim=1, keepdim=True)[0]
        avg_c = torch.mean(y1, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([max_c, avg_c], dim=1))) * y1


class CAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=False), nn.Linear(hidden, channels))
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1):
        max_s = torch.max(y1, dim=2)[0]
        avg_s = torch.mean(y1, dim=2)
        attn = self.mlp(max_s) + self.mlp(avg_s)
        return self.sigmoid(attn).unsqueeze(-1) * y1


class USAE(nn.Module):
    def __init__(self, height, in_ch, mid_ch, out_ch, sam_kernel=7):
        super().__init__()
        self.rsu = RSU(height, in_ch, mid_ch, out_ch)
        self.sam = SAM(out_ch, kernel_size=sam_kernel)

    def forward(self, x):
        y1 = self.rsu(x)
        return y1, self.sam(y1)


class UCAE(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, reduction=16, bottom=False):
        super().__init__()
        self.rsu = RSU4F(in_ch, mid_ch, out_ch)
        self.cam = CAM(out_ch, reduction=reduction)
        self.bottom = bottom

    def forward(self, x):
        y1 = self.rsu(x)
        y2 = self.cam(y1)
        return y2 if self.bottom else (y1, y2)


class SCA_U2Net_Reg(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or UNetRegConfig()
        c, m, o = cfg.in_ch, cfg.mid_ch, cfg.out_ch
        sk, r = cfg.sam_kernel, cfg.cam_reduction
        self.e1 = USAE(7, c, m, o, sam_kernel=sk)
        self.e2 = USAE(6, o, m, o, sam_kernel=sk)
        self.e3 = USAE(5, o, m, o, sam_kernel=sk)
        self.e4 = USAE(4, o, m, o, sam_kernel=sk)
        self.e5 = UCAE(o, m, o, reduction=r, bottom=False)
        self.e6 = UCAE(o, m, o, reduction=r, bottom=True)
        self.d5 = RSU4F(o * 2, m, o)
        self.d4 = RSU(4, o * 2, m, o)
        self.d3 = RSU(5, o * 2, m, o)
        self.d2 = RSU(6, o * 2, m, o)
        self.d1 = RSU(7, o * 2, m, o)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)
        self.side1 = nn.Conv1d(o, 1, 3, padding=1)
        self.side2 = nn.Conv1d(o, 1, 3, padding=1)
        self.side3 = nn.Conv1d(o, 1, 3, padding=1)
        self.side4 = nn.Conv1d(o, 1, 3, padding=1)
        self.side5 = nn.Conv1d(o, 1, 3, padding=1)
        self.side6 = nn.Conv1d(o, 1, 3, padding=1)
        self.outconv = nn.Conv1d(6, 1, kernel_size=1)

    def forward(self, x):
        e1c1, e1c2 = self.e1(x)
        e2c1, e2c2 = self.e2(self.pool(e1c1))
        e3c1, e3c2 = self.e3(self.pool(e2c1))
        e4c1, e4c2 = self.e4(self.pool(e3c1))
        e5c1, e5c2 = self.e5(self.pool(e4c1))
        e6c = self.e6(self.pool(e5c1))
        hx6up = _upsample_like(e6c, e5c2.shape[-1])
        hx5d = self.d5(torch.cat([hx6up, e5c2], dim=1))
        hx5dup = _upsample_like(hx5d, e4c2.shape[-1])
        hx4d = self.d4(torch.cat([hx5dup, e4c2], dim=1))
        hx4dup = _upsample_like(hx4d, e3c2.shape[-1])
        hx3d = self.d3(torch.cat([hx4dup, e3c2], dim=1))
        hx3dup = _upsample_like(hx3d, e2c2.shape[-1])
        hx2d = self.d2(torch.cat([hx3dup, e2c2], dim=1))
        hx2dup = _upsample_like(hx2d, e1c2.shape[-1])
        hx1d = self.d1(torch.cat([hx2dup, e1c2], dim=1))
        L = x.shape[-1]
        d1 = self.side1(hx1d)
        d2 = _upsample_like(self.side2(hx2d), L)
        d3 = _upsample_like(self.side3(hx3d), L)
        d4 = _upsample_like(self.side4(hx4d), L)
        d5 = _upsample_like(self.side5(hx5d), L)
        d6 = _upsample_like(self.side6(e6c), L)
        fuse_out = self.outconv(torch.cat([d1, d2, d3, d4, d5, d6], dim=1)).squeeze(1)
        sides = [d1.squeeze(1), d2.squeeze(1), d3.squeeze(1), d4.squeeze(1), d5.squeeze(1), d6.squeeze(1)]
        return fuse_out, sides


# ═══════════════════════ WARP ヘッド(exp204/warp_model.py 忠実移植) ═══════════════════════
class TypewellCrossAttn(nn.Module):
    def __init__(self, in_ch, tw_in=2, d=64, ctx_ch=8, heads=4):
        super().__init__()
        self.q = nn.Linear(in_ch, d)
        self.kv = nn.Linear(tw_in, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, ctx_ch)

    def forward(self, feat_bcl, tw_tokens):
        x = feat_bcl.transpose(1, 2)
        q = self.q(x)
        kv = self.kv(tw_tokens)
        ctx, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out(ctx).transpose(1, 2)


class WARP_U2Net(nn.Module):
    def __init__(self, in_ch=15, tw_T=192, ctx_ch=8, mid_ch=16, out_ch=64, use_typewell=True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = SCA_U2Net_Reg(UNetRegConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch))
        nn.init.zeros_(self.unet.outconv.bias)
        nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for s in (self.unet.side1, self.unet.side2, self.unet.side3,
                  self.unet.side4, self.unet.side5, self.unet.side6):
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl, tw_tokens):
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        inc_fuse, inc_sides = self.unet(x)
        d_fuse = torch.cumsum(inc_fuse, dim=1)                 # ★アンカー起点 cumsum 積分
        d_sides = [torch.cumsum(s, dim=1) for s in inc_sides]
        return d_fuse, d_sides


def masked_rmse(pred, tgt, mask, eps=1e-8):
    valid = mask.float(); n = valid.sum()
    if n < 1:
        return torch.zeros((), device=pred.device, requires_grad=True)
    return torch.sqrt((((pred - tgt) ** 2) * valid).sum() / n + eps)


def warp_ds_loss(d_fuse, d_sides, target_delta, mask):
    total = masked_rmse(d_fuse, target_delta, mask)
    for s in d_sides:
        total = total + masked_rmse(s, target_delta, mask)
    return total


# ═══════════════════════ 特徴ビルダー(exp204/build_gr_features.py 忠実移植) ═══════════════════════
def _roll(s, w, fn):
    return getattr(s.rolling(w, center=True, min_periods=1), fn)().to_numpy(np.float32)


def build_one(wid, train_dir):
    """train_dir/{wid}__horizontal_well.csv + __typewell.csv → 純GR15ch+typewell tokens+target。"""
    hw_p = os.path.join(train_dir, f"{wid}__horizontal_well.csv")
    tw_p = os.path.join(train_dir, f"{wid}__typewell.csv")
    if not (os.path.exists(hw_p) and os.path.exists(tw_p)):
        return None
    hw = pd.read_csv(hw_p)
    tw = pd.read_csv(tw_p).sort_values("TVT")
    if "TVT" not in hw.columns or hw["TVT"].isna().all():
        return None
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 10:
        return None
    lk = kn.iloc[-1]
    last_tvt = float(lk["TVT_input"]); last_Z = float(lk["Z"]); last_MD = float(lk["MD"])
    nh = len(ev); ev_start = ev.index[0]
    tw_tvt = tw["TVT"].to_numpy(np.float64)
    tw_gr = tw["GR"].fillna(tw["GR"].mean()).to_numpy(np.float64)
    if len(tw_tvt) < 3:
        return None
    gr_full = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr)))
    gr_s = pd.Series(gr_full.values)

    def ev_slice(a):
        return np.asarray(a, np.float32)[ev_start:ev_start + nh]
    hgr = ev_slice(gr_full.values)
    gr_d1 = ev_slice(gr_s.diff().fillna(0.).values)
    gr_d2 = ev_slice(gr_s.diff().diff().fillna(0.).values)
    gr_env = ev_slice(_roll(gr_s, 21, "max"))
    gr_sm5 = ev_slice(_roll(gr_s, 5, "mean"))
    gr_sm15 = ev_slice(_roll(gr_s, 15, "mean"))
    gr_lstd = ev_slice(_roll(gr_s, 15, "std"))
    z_ev = ev["Z"].to_numpy(np.float32)
    z_rel = (z_ev - np.float32(last_Z))
    mdd = hw["MD"].diff().replace(0, np.nan)
    dzdmd = ev_slice((hw["Z"].diff() / mdd).values)
    dxdmd = ev_slice((hw["X"].diff() / mdd).values)
    dydmd = ev_slice((hw["Y"].diff() / mdd).values)
    md_since = (ev["MD"].to_numpy(np.float32) - np.float32(last_MD))
    frac = (np.arange(nh) / max(nh - 1, 1)).astype(np.float32)
    dxy = np.sqrt((ev["X"].values - float(lk["X"])) ** 2 + (ev["Y"].values - float(lk["Y"])) ** 2).astype(np.float32)
    _dx = ev_slice(hw["X"].diff().values); _dy = ev_slice(hw["Y"].diff().values)
    azimuth = np.arctan2(_dy, _dx).astype(np.float32)
    feat = np.column_stack([hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd,
                            z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth]).astype(np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    tgrid = np.linspace(tw_tvt[0], tw_tvt[-1], TW_T)
    tw_gr_rs = np.interp(tgrid, tw_tvt, tw_gr).astype(np.float32)
    tw_tvt_rel = (tgrid - last_tvt).astype(np.float32)
    tw_tokens = np.column_stack([tw_gr_rs, tw_tvt_rel]).astype(np.float32)
    true_tvt = ev["TVT"].to_numpy(np.float32)
    return dict(wid=wid, features=feat, tw_tokens=tw_tokens, target_tvt=true_tvt,
                last_tvt=last_tvt, n_eval=nh)


def build_features(wid_fold, train_dir, n_jobs=4):
    """wid_fold(dict wid->fold) の全井を build。fold を付与して返す。"""
    wids = list(wid_fold.keys())
    t0 = time.time()
    try:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(build_one)(w, train_dir) for w in wids)
    except Exception:
        results = [build_one(w, train_dir) for w in wids]
    out = []
    for w, r in zip(wids, results):
        if r is not None:
            r["fold"] = int(wid_fold[w]); out.append(r)
    n_eval = sum(d["n_eval"] for d in out)
    sse = sum(float(np.sum((d["target_tvt"] - d["last_tvt"]) ** 2)) for d in out)
    flat = float(np.sqrt(sse / n_eval))
    print(f"[build] {len(out)}/{len(wids)} wells | eval pts={n_eval:,} | in_ch={out[0]['features'].shape[1]} "
          f"| flat persistence={flat:.4f} (want 15.9099) | {time.time()-t0:.0f}s", flush=True)
    return out, flat


# ═══════════════════════ 学習(exp204 train_warp + exp207 EMA 忠実移植) ═══════════════════════
def compute_norm(wells):
    Fa = np.concatenate([w["features"] for w in wells], 0)
    TW = np.concatenate([w["tw_tokens"] for w in wells], 0)
    return dict(fmean=Fa.mean(0).astype(np.float32), fstd=np.maximum(Fa.std(0), 1e-6).astype(np.float32),
                tmean=TW.mean(0).astype(np.float32), tstd=np.maximum(TW.std(0), 1e-6).astype(np.float32))


class WARPDataset(Dataset):
    def __init__(self, wells, norm, L_max=2560, train=True):
        self.wells = wells; self.norm = norm; self.L_max = L_max; self.train = train

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        w = self.wells[i]
        feat = (w["features"] - self.norm["fmean"]) / self.norm["fstd"]
        tw = (w["tw_tokens"] - self.norm["tmean"]) / self.norm["tstd"]
        true = w["target_tvt"]; last = w["last_tvt"]; nh = len(true)
        if self.train and nh > self.L_max:
            s = np.random.randint(0, nh - self.L_max + 1); e = s + self.L_max
        else:
            s, e = 0, nh
        anchor = last if s == 0 else float(true[s - 1])
        tgt_delta = (true[s:e] - anchor).astype(np.float32)
        return (torch.from_numpy(feat[s:e].astype(np.float32)),
                torch.from_numpy(tw.astype(np.float32)),
                torch.from_numpy(tgt_delta))


def collate(batch):
    Ls = [b[0].shape[0] for b in batch]; Lmax = max(Ls); C = batch[0][0].shape[1]
    B = len(batch)
    feat = torch.zeros(B, Lmax, C); tgt = torch.zeros(B, Lmax); mask = torch.zeros(B, Lmax)
    tw = torch.stack([b[1] for b in batch])
    for j, (f, _, t) in enumerate(batch):
        L = f.shape[0]; feat[j, :L] = f; tgt[j, :L] = t; mask[j, :L] = 1.0
    return feat, tw, tgt, mask


@torch.no_grad()
def predict_well(model, w, norm, device):
    feat = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)
    tw = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
    x = torch.from_numpy(feat.T).unsqueeze(0).to(device)
    twt = torch.from_numpy(tw).unsqueeze(0).to(device)
    d_fuse, _ = model(x, twt)
    return d_fuse[0].cpu().numpy() + w["last_tvt"]


def pooled_rmse(wells, preds):
    sse = sum(float(np.sum((w["target_tvt"] - preds[w["wid"]]) ** 2)) for w in wells)
    n = sum(w["n_eval"] for w in wells)
    return float(np.sqrt(sse / n))


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)

    def swap_in(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def swap_out(self, model):
        model.load_state_dict(self._backup); self._backup = None


def train_fold(fold, wells, cfg, verbose=True):
    """exp207 train_ema.train_fold 相当。raw/EMA 両 best を保持し OOF を返す。"""
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    _sr = int(cfg.get("seed_root", 49)); torch.manual_seed(_sr + fold * 1000); np.random.seed(_sr + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=cfg["lmax"], train=True), batch_size=cfg["batch"],
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0,
                    pin_memory=(DEVICE.type == "cuda"))
    model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                       use_typewell=cfg.get("use_typewell", True)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-6)
    ema = EMA(model, cfg["decay"])
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None
    for ep in range(cfg["epochs"]):
        model.train(); t0 = time.time(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE)
            tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad()
            d_fuse, d_sides = model(feat, tw)
            loss = warp_ds_loss(d_fuse, d_sides, tgt, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model); ls += loss.item(); nb += 1
        sch.step()
        model.eval()
        vr_raw = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        ema.swap_in(model); model.eval()
        vr = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        ema.swap_out(model)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}; patience = 0
        else:
            patience += 1
        if verbose and (ep == 0 or (ep + 1) % 10 == 0):
            print(f"  fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} val_raw={vr_raw:.4f} "
                  f"bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= cfg["patience"]:
            print(f"  fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat, dict(ema=best_state, raw=best_raw_state, norm=norm)


DEFAULT_CFG = dict(epochs=100, batch=8, lmax=2560, lr=1e-3, patience=100, decay=0.999, use_typewell=True, seed_root=49)


def run_cv(wells, cfg=None, save_dir=None):
    """5-fold honest OOF → pooled 773 CV(raw/ema)。save_dir 指定で fold 重み bundle を保存。"""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    print(f"[run_cv] device={DEVICE} | {len(wells)} wells | epochs={cfg['epochs']} batch={cfg['batch']} "
          f"lmax={cfg['lmax']} decay={cfg['decay']} typewell={cfg['use_typewell']}", flush=True)
    t0 = time.time()
    oof_e, oof_r, info, bundles = {}, {}, {}, {}
    for f in range(5):
        oe, orw, best, best_raw, flat, states = train_fold(f, wells, cfg)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        bundles[f] = states
        print(f"[fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
              f"({(time.time()-t0)/60:.1f}min cum)", flush=True)
    wid_order = [w["wid"] for w in wells]
    true = np.concatenate([{w["wid"]: w for w in wells}[wd]["target_tvt"] for wd in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})

    def _cv(oof):
        pred = np.concatenate([oof[wd] for wd in wid_order])
        return float(np.sqrt(np.mean((pred - true) ** 2)))
    cv_raw, cv_ema = _cv(oof_r), _cv(oof_e)
    print(f"\n{'='*64}\n[run_cv] 773 honest CV | flat={flat_all:.4f} (15.9099 で集計健全性OK)")
    print(f"  raw OOF = {cv_raw:.4f}   (exp207 raw=11.3089, CUDA は RNG stream 差で ~±0.1)")
    print(f"  ema OOF = {cv_ema:.4f}   (exp207 ema=11.4567)\n{'='*64}", flush=True)
    result = dict(cv_raw=cv_raw, cv_ema=cv_ema, flat=flat_all, info=info, device=str(DEVICE),
                  cfg=cfg, time_min=(time.time() - t0) / 60)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        json.dump(result, open(os.path.join(save_dir, "cv_result.json"), "w"), indent=2)
        np.savez_compressed(os.path.join(save_dir, "oof.npz"),
                            wid=np.array(wid_order),
                            pred_raw=np.concatenate([oof_r[wd] for wd in wid_order]),
                            pred_ema=np.concatenate([oof_e[wd] for wd in wid_order]), true=true)
        torch.save({f: {"ema": b["ema"], "raw": b["raw"], "norm": b["norm"]} for f, b in bundles.items()},
                   os.path.join(save_dir, "warp_folds_bundle.pt"))
        print(f"[run_cv] saved cv_result.json / oof.npz / warp_folds_bundle.pt → {save_dir}", flush=True)
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  multi-seed deep ensemble driver(exp229 idea5)
#  seed_root ごとに 5-fold honest OOF(raw-best)を出し、井ごとに seed 平均する。
#  fold0 プローブ(EXP/exp229/idea5)で seed間残差 ρ=0.768≪0.95 = 脱相関実在を確認済。
# ═══════════════════════════════════════════════════════════════════════════
def run_multiseed(wells, seed_roots=(49, 1049, 2049), cfg=None, save_dir=None, max_hours=8.5):
    """各 seed_root で 5-fold 学習 → 井ごと raw OOF を seed 平均。
    time-guard: 経過 + 直近1seed分の推定が max_hours を超えたら残り seed を打ち切り(9h制限保護)。"""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    wid_order = [w["wid"] for w in wells]
    by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[wd]["target_tvt"] for wd in wid_order])
    n = np.array([by[wd]["n_eval"] for wd in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"[run_multiseed] device={DEVICE} | {len(wells)} wells | seed_roots={list(seed_roots)} | "
          f"epochs={cfg['epochs']} patience={cfg['patience']} | flat={flat_all:.4f} (15.9099で健全性)", flush=True)

    def _cv(pred):
        return float(np.sqrt(np.mean((pred - true) ** 2)))

    per_seed = {}       # sr -> concatenated raw OOF (wid_order)
    bundles = {}        # sr -> {fold: states}
    t0 = time.time(); per_seed_sec = None
    for si, sr in enumerate(seed_roots):
        if per_seed_sec is not None:
            elapsed_h = (time.time() - t0) / 3600
            if elapsed_h + per_seed_sec / 3600 > max_hours:
                print(f"⚠ time-guard: elapsed {elapsed_h:.2f}h + 次seed推定 {per_seed_sec/3600:.2f}h > {max_hours}h "
                      f"→ 残り seed {list(seed_roots)[si:]} を打ち切り(done={list(per_seed)})", flush=True)
                break
        c = {**cfg, "seed_root": int(sr)}
        s0 = time.time(); oof_r = {}; seed_bundles = {}
        print(f"\n===== seed_root={sr} ({si+1}/{len(seed_roots)}) =====", flush=True)
        for f in range(5):
            oe, orw, best, best_raw, flat, states = train_fold(f, wells, c)
            oof_r.update(orw); seed_bundles[f] = states
            print(f"  [seed{sr} fold{f}] bestRAW={best_raw:.4f} flat={flat:.4f} "
                  f"({(time.time()-t0)/60:.1f}min cum)", flush=True)
        per_seed[int(sr)] = np.concatenate([oof_r[wd] for wd in wid_order])
        bundles[int(sr)] = seed_bundles
        per_seed_sec = time.time() - s0
        print(f"[seed{sr}] 5-fold raw CV = {_cv(per_seed[int(sr)]):.4f}  ({per_seed_sec/60:.1f}min)", flush=True)

    done_seeds = list(per_seed)
    stack = np.stack([per_seed[sr] for sr in done_seeds], 0)         # (S, N)
    ens = stack.mean(0)
    cvs = {int(sr): _cv(per_seed[sr]) for sr in done_seeds}
    # 累積アンサンブル CV(S=1,2,3,...)
    cum_cv = [_cv(stack[:k + 1].mean(0)) for k in range(len(done_seeds))]
    # seed 間 pairwise 残差相関
    resid = stack - true[None, :]
    pair_rho = {}
    for i in range(len(done_seeds)):
        for j in range(i + 1, len(done_seeds)):
            pair_rho[f"{done_seeds[i]}-{done_seeds[j]}"] = float(np.corrcoef(resid[i], resid[j])[0, 1])
    mean_rho = float(np.mean(list(pair_rho.values()))) if pair_rho else float("nan")
    cv_ens = _cv(ens)

    print(f"\n{'='*66}\n[run_multiseed] 773 honest CV  (raw-best, seed 平均)")
    for sr in done_seeds:
        print(f"  seed{sr:<5} = {cvs[sr]:.4f}")
    print(f"  S={len(done_seeds)} ensemble = {cv_ens:.4f}   (単seed平均 {np.mean(list(cvs.values())):.4f})")
    print(f"  累積 ens CV(S=1..) = {[round(c,4) for c in cum_cv]}")
    print(f"  seed間残差 ρ = {mean_rho:.4f}  {pair_rho}")
    print(f"  baseline: exp207 raw=11.3089 / flat={flat_all:.4f}\n{'='*66}", flush=True)

    result = dict(seed_roots=done_seeds, cv_per_seed=cvs, cv_ensemble=cv_ens,
                  cv_single_mean=float(np.mean(list(cvs.values()))), cum_ens_cv=cum_cv,
                  pair_rho=pair_rho, mean_rho=mean_rho, flat=flat_all, device=str(DEVICE),
                  cfg=cfg, time_min=(time.time() - t0) / 60)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        json.dump(result, open(os.path.join(save_dir, "multiseed_result.json"), "w"), indent=2)
        np.savez_compressed(os.path.join(save_dir, "oof_multiseed.npz"),
                            wid=np.array(wid_order), n=n, true=true,
                            seed_roots=np.array(done_seeds),
                            per_seed=stack,            # (S, N) 各seed raw OOF
                            ensemble=ens)              # (N,) seed平均 raw OOF(=アームOOF)
        torch.save({int(sr): {f: {"raw": b["raw"], "norm": b["norm"]} for f, b in bundles[int(sr)].items()}
                    for sr in done_seeds},
                   os.path.join(save_dir, "warp_multiseed_bundle.pt"))
        print(f"[run_multiseed] saved multiseed_result.json / oof_multiseed.npz / warp_multiseed_bundle.pt → {save_dir}",
              flush=True)
    return result
