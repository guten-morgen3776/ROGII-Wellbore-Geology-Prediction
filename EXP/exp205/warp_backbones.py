"""
exp205 — WARP 枠組み(純GR + typewell cross-attn + dTVT 増分→cumsum 積分アンカー)で
バックボーンを U2Net 以外の writeup 記載アーキに差し替える。

共通インターフェース:
  backbone(x: B,C,L) -> (inc_fuse: B,L, inc_sides: list[B,L])   # 増分(cumsum は loss/推論側)
  WARP_Net(feat: B,C,L, tw: B,T,2) -> (inc_fuse, inc_sides)      # cross-attn 前置 + backbone

バックボーン(全て per-position 増分 dTVT を出力):
  u2net       … exp140 SCA_U2Net(exp204 と同一, deep supervision 6 sides)
  tcn         … dilated residual 1D-CNN (writeup: point-wise TCN)
  gru         … bidirectional GRU sequential filter (writeup: GRU filter)
  transformer … self-attn encoder + sinusoidal PE (writeup: Transformer)。O(L^2) → 推論は窓分割。

persistence 事前: 最終ヘッドを微小初期化 → 初期増分≈0 → 初期予測≈flat。
"""
import sys, math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

_EXP204 = Path(__file__).resolve().parent.parent / "exp204"
sys.path.insert(0, str(_EXP204))
from warp_model import TypewellCrossAttn  # noqa: E402
sys.path.insert(0, str(_EXP204.parent / "exp140" / "src"))
from model import SCA_U2Net_Reg, UNetRegConfig  # noqa: E402


def _small_init(conv_or_lin):
    if conv_or_lin.bias is not None:
        nn.init.zeros_(conv_or_lin.bias)
    nn.init.normal_(conv_or_lin.weight, std=1e-4)


# ---------------- U2Net ----------------
class U2NetBackbone(nn.Module):
    needs_chunk = False
    def __init__(self, in_ch, mid_ch=16, out_ch=64):
        super().__init__()
        self.net = SCA_U2Net_Reg(UNetRegConfig(in_ch=in_ch, mid_ch=mid_ch, out_ch=out_ch))
        _small_init(self.net.outconv)
        for s in (self.net.side1, self.net.side2, self.net.side3,
                  self.net.side4, self.net.side5, self.net.side6):
            _small_init(s)

    def forward(self, x):
        fuse, sides = self.net(x)
        return fuse, sides


# ---------------- TCN ----------------
class _TCNBlock(nn.Module):
    def __init__(self, ch, k, dil):
        super().__init__()
        pad = dil * (k - 1) // 2  # 非causal same padding(全 eval を見る)
        self.c1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.b2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = F.relu(self.b2(self.c2(h)))
        return x + h


class TCNBackbone(nn.Module):
    needs_chunk = False
    def __init__(self, in_ch, hid=64, levels=8, k=3):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, hid, 1)
        self.blocks = nn.ModuleList([_TCNBlock(hid, k, 2 ** i) for i in range(levels)])
        self.head = nn.Conv1d(hid, 1, 1)
        _small_init(self.head)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(1), []


# ---------------- GRU ----------------
class GRUBackbone(nn.Module):
    needs_chunk = False
    def __init__(self, in_ch, hid=96, layers=2):
        super().__init__()
        self.gru = nn.GRU(in_ch, hid, layers, batch_first=True, bidirectional=True, dropout=0.0)
        self.head = nn.Linear(hid * 2, 1)
        _small_init(self.head)

    def forward(self, x):
        h, _ = self.gru(x.transpose(1, 2))       # (B,L,2*hid)
        return self.head(h).squeeze(-1), []


# ---------------- Transformer ----------------
def _sinusoidal_pe(L, d, device):
    pe = torch.zeros(L, d, device=device)
    pos = torch.arange(0, L, device=device).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)                         # (1,L,d)


class TransformerBackbone(nn.Module):
    needs_chunk = True
    def __init__(self, in_ch, d=96, layers=4, heads=4, ff=256):
        super().__init__()
        self.proj = nn.Linear(in_ch, d)
        enc = nn.TransformerEncoderLayer(d, heads, ff, batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 1)
        self.d = d
        _small_init(self.head)

    def forward(self, x):
        h = self.proj(x.transpose(1, 2))          # (B,L,d)
        h = h + _sinusoidal_pe(h.shape[1], self.d, h.device)
        h = self.enc(h)
        return self.head(h).squeeze(-1), []


BACKBONES = {"u2net": U2NetBackbone, "tcn": TCNBackbone, "gru": GRUBackbone,
             "transformer": TransformerBackbone}


class WARP_Net(nn.Module):
    def __init__(self, backbone="tcn", in_ch=15, ctx_ch=8, use_typewell=True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.backbone = BACKBONES[backbone](u_in)
        self.needs_chunk = self.backbone.needs_chunk

    def forward(self, feat_bcl, tw_tokens):
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        return self.backbone(x)                    # 増分 (fuse, sides)


def warp_ds_loss(inc_fuse, inc_sides, target_delta, mask, eps=1e-8):
    """増分を cumsum 積分してから deep-supervision masked RMSE。"""
    def mrmse(pred, tgt, m):
        valid = m.float(); n = valid.sum()
        if n < 1:
            return torch.zeros((), device=pred.device, requires_grad=True)
        return torch.sqrt((((pred - tgt) ** 2) * valid).sum() / n + eps)
    total = mrmse(torch.cumsum(inc_fuse, 1), target_delta, mask)
    for s in inc_sides:
        total = total + mrmse(torch.cumsum(s, 1), target_delta, mask)
    return total
