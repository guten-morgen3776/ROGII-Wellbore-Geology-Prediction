"""
exp220 armC 部品 — SEGN の「bilinear TCN×typewell マッチ・ストリーム」。

SEGN の唯一の新規レバー候補(investigation 参照): 水平 GR を TCN で符号化し、自 typewell GR と
**学習 bilinear 相互作用**で soft マッチ → 各水平深度に「GR がどの typewell TVT に対応するか」の
推定 offset(matched_delta)と確信度(confidence/margin/entropy)を出す。これを WARP の入力に
追加チャネルとして与える(WARP の decode/loss は bit 同一に保つ = 純 channel probe)。

leak-free: 参照は**その井の自 typewell(tw_tokens)のみ**。cross-well 特徴は一切使わない。
MPS 安全: Conv1d ベースの TCN のみ(exp205 の GRU 病的低速を回避)。

出力: (B, 4, L) = [matched_delta, confidence, margin, entropy]。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _TCN(nn.Module):
    """小さな dilated 非因果残差 TCN(exp205 _TCNBlock の精神, Conv のみ=MPS安全)。"""
    def __init__(self, in_ch: int, d: int, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, d, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d, d, 3, padding=dl, dilation=dl), nn.GELU(),
                nn.Conv1d(d, d, 3, padding=dl, dilation=dl),
            ) for dl in dilations
        ])

    def forward(self, x):                       # (B, in_ch, L) -> (B, d, L)
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return h


class BilinearMatch(nn.Module):
    """水平GR TCN符号 q ×(学習 Wb)× typewell符号 k の soft マッチ。"""
    def __init__(self, gr_idx: int = 0, d: int = 32, tw_in: int = 2):
        super().__init__()
        self.gr_idx = gr_idx
        self.gr_enc = _TCN(1, d)
        self.tw_enc = nn.Sequential(nn.Linear(tw_in, d), nn.GELU(), nn.Linear(d, d))
        # bilinear: 近-恒等初期化(内積マッチから開始, 学習で歪める)
        self.Wb = nn.Parameter(torch.eye(d) + 0.01 * torch.randn(d, d))
        self.d = d

    def forward(self, feat_bcl: torch.Tensor, tw_tokens: torch.Tensor) -> torch.Tensor:
        """feat_bcl:(B,C,L) ; tw_tokens:(B,T,2)[gr_rs, tvt_rel] -> (B,4,L)。"""
        gr = feat_bcl[:, self.gr_idx:self.gr_idx + 1, :]        # (B,1,L) 水平GRチャネル
        q = self.gr_enc(gr)                                     # (B,d,L)
        k = self.tw_enc(tw_tokens)                              # (B,T,d)
        tw_rel = tw_tokens[:, :, 1]                             # (B,T) typewell TVT(相対)
        qb = torch.einsum("bdl,de->bel", q, self.Wb)           # (B,d,L)
        scores = torch.einsum("bel,bte->blt", qb, k) / (self.d ** 0.5)  # (B,L,T)
        p = F.softmax(scores, dim=2)                           # typewell 位置上の soft マッチ
        matched = (p * tw_rel[:, None, :]).sum(2)              # (B,L) マッチ先 typewell TVT(相対)
        conf = p.max(2).values                                # (B,L) 最大マッチ確信
        top2 = p.topk(2, dim=2).values                        # (B,L,2)
        margin = top2[..., 0] - top2[..., 1]                  # (B,L) 一意性(自己相似で小)
        ent = -(p * (p + 1e-9).log()).sum(2)                  # (B,L) 曖昧さ
        return torch.stack([matched, conf, margin, ent], dim=1)  # (B,4,L)


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    B, C, L, T = 2, 15, 300, 192
    bm = BilinearMatch(gr_idx=0, d=32).to(dev)
    feat = torch.randn(B, C, L, device=dev)
    tw = torch.randn(B, T, 2, device=dev)
    out = bm(feat, tw)
    print(f"[smoke] BilinearMatch out {tuple(out.shape)} (expect (2,4,300)) "
          f"params={sum(p.numel() for p in bm.parameters()):,}  device={dev}")
    assert out.shape == (B, 4, L)
    print("[smoke] OK — matched/conf/margin/entropy finite:", bool(torch.isfinite(out).all()))
