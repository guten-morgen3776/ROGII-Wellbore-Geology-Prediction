"""
exp220 armC(channel probe)配線 — WARP + bilinear入力ストリーム。decode/loss は WARP と bit 同一。

「学習した bilinear TCN×typewell マッチ・チャネルは WARP と脱相関して情報を足すか?」を測る。
WARP の cumsum 点ヘッド + warp_ds_loss を**完全に据え置き**、入力を 15ch→19ch にするだけ。
  --no-bilinear → 純 WARP(exp207 CV 11.309 を再現するはず = 対照の健全性チェック)
  --no-gate     → gate なし(既定)。--gate で bilinear ch に soft gate。

判定は fold0 の rho(arm, warp)/rho(arm, pf)(exp012鉄則: 絶対RMSEでの采否はしない)。
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp204"))
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: E402  (loss を bit 同一で再輸出)
from bilinear_match import BilinearMatch  # noqa: E402


class WARP_SEGN(nn.Module):
    def __init__(self, in_ch: int = 15, tw_T: int = 192, use_bilinear: bool = True,
                 use_gate: bool = False, gr_idx: int = 0, bm_d: int = 32, use_typewell: bool = True):
        super().__init__()
        self.use_bilinear = use_bilinear
        self.use_gate = use_gate and use_bilinear
        self.bilinear = BilinearMatch(gr_idx=gr_idx, d=bm_d) if use_bilinear else None
        extra = 4 if use_bilinear else 0
        # soft gate: bilinear 4ch を [0,1] で連続 trust 調整(SEGN の学習 soft gate の最小形)
        if self.use_gate:
            self.gate = nn.Sequential(nn.Conv1d(extra, 8, 1), nn.GELU(), nn.Conv1d(8, extra, 1), nn.Sigmoid())
        self.warp = WARP_U2Net(in_ch=in_ch + extra, tw_T=tw_T, use_typewell=use_typewell)

    def forward(self, feat_bcl: torch.Tensor, tw_tokens: torch.Tensor):
        """(B,C,L),(B,T,2) -> WARP と同一の (d_fuse, d_sides)(cumsum 積分済み delta)。"""
        if self.use_bilinear:
            bm = self.bilinear(feat_bcl, tw_tokens)            # (B,4,L)
            if self.use_gate:
                bm = bm * self.gate(bm)
            x = torch.cat([feat_bcl, bm], dim=1)               # (B, C+4, L)
        else:
            x = feat_bcl
        return self.warp(x, tw_tokens)


# warp_ds_loss をそのまま使う(bit 同一) — 明示再輸出
segn_ds_loss = warp_ds_loss


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    B, C, L, T = 2, 15, 300, 192
    feat = torch.randn(B, C, L, device=dev); tw = torch.randn(B, T, 2, device=dev)
    tgt = torch.randn(B, L, device=dev); mask = torch.ones(B, L, device=dev)
    for ub, ug in [(True, False), (True, True), (False, False)]:
        m = WARP_SEGN(in_ch=C, tw_T=T, use_bilinear=ub, use_gate=ug).to(dev)
        df, ds = m(feat, tw)
        loss = segn_ds_loss(df, ds, tgt, mask)
        tag = f"bilinear={ub} gate={ug}"
        print(f"[smoke] {tag:26s} d_fuse {tuple(df.shape)} loss={loss.item():.4f} "
              f"params={sum(p.numel() for p in m.parameters()):,}")
        assert df.shape == (B, L)
    print(f"[smoke] OK — armC forward/loss on {dev}")
