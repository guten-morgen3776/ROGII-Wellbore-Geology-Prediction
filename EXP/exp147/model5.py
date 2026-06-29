"""
exp147 — SCA-U2Net with the DEEPEST pool stage removed (6 encoder stages -> 5).

Motivation (user): exp146 showed the 512-ft theoretical RF is over-provisioned and the ~130-ft reach
is produced by the conv-DEPTH (the pooling stack), not CAM. The deepest stage e6 (bottleneck at
length 16) builds the coarsest / longest-reach features = the "idle" outer RF (exp146). Removing it
deletes specifically those parameters -> a targeted capacity cut to reduce overfitting, KEEPING the
full 512-ft input window (so this is the "remove a pool", NOT the "shrink the window", lever).

Surgery vs exp137/exp144 SCA_U2Net_Reg (the ONLY changes):
  - DROP encoder e6 (UCAE bottleneck at len 16) and decoder d5 (RSU4F).
  - e5 becomes the new bottleneck: UCAE(..., bottom=True) at len 32 (was bottom=False feeding e6).
  - 6 side outputs -> 5 (side6 from e6 removed); outconv Conv1d(6->1) -> Conv1d(5->1).
  - Decoder d4..d1, all encoders e1..e4, SAM/CAM, deep-supervision loss: IDENTICAL.
Net effect: one fewer 2x downsampling -> theoretical RF ~halves; ~17% fewer params. Building blocks
(USAE/UCAE/RSU/RSU4F/_upsample_like) are imported unchanged from u2net_core so nothing else differs.
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp137"))
from u2net_core import USAE, UCAE, RSU, _upsample_like, UNetRegConfig  # noqa: E402


class SCA_U2Net_Reg_5(nn.Module):
    """5-stage SCA-U2Net-Reg (deepest pool stage removed). Same I/O contract as SCA_U2Net_Reg:
    input x [B, in_ch, L] -> (fuse [B, L], sides: list of 5 [B, L])."""

    def __init__(self, cfg: UNetRegConfig = None):
        super().__init__()
        cfg = cfg or UNetRegConfig()
        c, m, o = cfg.in_ch, cfg.mid_ch, cfg.out_ch
        sk, r = cfg.sam_kernel, cfg.cam_reduction

        self.e1 = USAE(7, c, m, o, sam_kernel=sk)
        self.e2 = USAE(6, o, m, o, sam_kernel=sk)
        self.e3 = USAE(5, o, m, o, sam_kernel=sk)
        self.e4 = USAE(4, o, m, o, sam_kernel=sk)
        self.e5 = UCAE(o, m, o, reduction=r, bottom=True)   # NEW bottleneck (was bottom=False -> e6)

        self.d4 = RSU(4, o * 2, m, o)
        self.d3 = RSU(5, o * 2, m, o)
        self.d2 = RSU(6, o * 2, m, o)
        self.d1 = RSU(7, o * 2, m, o)

        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)

        self.side1 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side2 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side3 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side4 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side5 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.outconv = nn.Conv1d(5, 1, kernel_size=1)

    def forward(self, x: torch.Tensor):
        e1c1, e1c2 = self.e1(x)
        e2c1, e2c2 = self.e2(self.pool(e1c1))
        e3c1, e3c2 = self.e3(self.pool(e2c1))
        e4c1, e4c2 = self.e4(self.pool(e3c1))
        e5c = self.e5(self.pool(e4c1))            # bottleneck at length L/16 (was L/32 with e6)

        hx5up = _upsample_like(e5c, e4c2.shape[-1])
        hx4d = self.d4(torch.cat([hx5up, e4c2], dim=1))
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
        d5 = _upsample_like(self.side5(e5c), L)

        fuse = self.outconv(torch.cat([d1, d2, d3, d4, d5], dim=1))
        fuse_out = fuse.squeeze(1)
        sides = [d1.squeeze(1), d2.squeeze(1), d3.squeeze(1), d4.squeeze(1), d5.squeeze(1)]
        return fuse_out, sides
