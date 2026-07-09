"""
exp214 — WARP のアーキ寄与を分離するための「積分なし(direct-delta)」変種。

WARP(exp204)は per-step 増分を出し cumsum で積分(=連続性/持続性の強い構造事前)。本変種は
**同一 backbone・同一 init・同一 loss(delta に対する deep-sup RMSE)** のまま cumsum だけ外し、
delta を直接回帰する(= exp140 full-U2Net と同じ direct-delta パラメータ化)。

  cumsum あり (WARP)      : sequence 文脈 + 積分連続性
  cumsum なし (この変種)   : sequence 文脈のみ
  point-wise HGB         : どちらも無し

の3段で「WARP のそこそこ精度」を (シーケンス文脈 / 積分連続性) に帰属分解する。
インターフェイスは WARP_U2Net と同一(forward → (d_fuse,(sides))、predict_well の +last_tvt で TVT)。
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp204"))
from warp_model import TypewellCrossAttn  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp140" / "src"))
from model import SCA_U2Net_Reg, UNetRegConfig  # noqa: E402


class WARP_U2Net_Direct(nn.Module):
    """WARP と同一だが cumsum 積分を行わず delta を直接出力(sequence文脈のみ・積分連続性なし)。"""
    def __init__(self, in_ch: int = 15, tw_T: int = 192, ctx_ch: int = 8,
                 mid_ch: int = 16, out_ch: int = 64, use_typewell: bool = True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = SCA_U2Net_Reg(UNetRegConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch))
        # WARP と同一の persistence 事前(初期 delta≈0)
        nn.init.zeros_(self.unet.outconv.bias)
        nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for s in (self.unet.side1, self.unet.side2, self.unet.side3,
                  self.unet.side4, self.unet.side5, self.unet.side6):
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl: torch.Tensor, tw_tokens: torch.Tensor):
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        d_fuse, d_sides = self.unet(x)     # ★cumsum せず delta を直接出力
        return d_fuse, d_sides
