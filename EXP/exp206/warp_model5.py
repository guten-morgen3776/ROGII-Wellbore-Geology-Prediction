"""
exp206 — 5段 SCA-U2Net(exp147 model5.py, 最深pool e6 削除)を exp204 の WARP 枠組みに載せる。

exp204 の WARP_U2Net(6段)と完全同一の周辺(typewell cross-attn + cumsum-in-forward 積分ヘッド +
persistence 微小初期化)で、backbone だけ 5段 SCA_U2Net_Reg_5 に差替。
→ exp204(6段 CV 13.16)と同一枠組み・同一 fold で 5 vs 6 段の clean A/B。
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "exp204"))
sys.path.insert(0, str(_HERE.parent / "exp147"))
from warp_model import TypewellCrossAttn, warp_ds_loss  # noqa: E402  (積分済み delta 用 loss を流用)
from model5 import SCA_U2Net_Reg_5  # noqa: E402
sys.path.insert(0, str(_HERE.parent / "exp137"))
from u2net_core import UNetRegConfig  # noqa: E402


class WARP_U2Net5(nn.Module):
    def __init__(self, in_ch: int = 15, tw_T: int = 192, ctx_ch: int = 8,
                 mid_ch: int = 16, out_ch: int = 64, use_typewell: bool = True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = SCA_U2Net_Reg_5(UNetRegConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch))
        # persistence 事前: 最終 conv + 5 sides を微小初期化 → 初期増分≈0
        nn.init.zeros_(self.unet.outconv.bias); nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for s in (self.unet.side1, self.unet.side2, self.unet.side3, self.unet.side4, self.unet.side5):
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl, tw_tokens):
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        inc_fuse, inc_sides = self.unet(x)                 # 増分 dTVT
        d_fuse = torch.cumsum(inc_fuse, dim=1)             # アンカー起点 cumsum 積分
        d_sides = [torch.cumsum(s, dim=1) for s in inc_sides]
        return d_fuse, d_sides
