"""exp260 モデル: 2層 bidirectional GRU (writeup §3.3 の骨格)。

入力 (B, L, C) → Linear proj → biGRU×2 → head → (B, L) の `TVT - anchor` デルタ。

★head は小さい初期化にする(exp205 warp_backbones._small_init と同じ思想)。
  出力≈0 = flat persistence から学習が始まる。この事前分布は飾りではなく効く。
"""
import torch
import torch.nn as nn


def _small_init(m, gain=1e-3):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class GRUArm(nn.Module):
    def __init__(self, in_ch, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.head.apply(_small_init)

    def forward(self, x):
        """x: (B, L, C) → (B, L) delta。"""
        h = self.proj(x)
        h, _ = self.gru(h)
        return self.head(h).squeeze(-1)


def masked_loss(pred, tgt, mask, kind="mse", beta=10.0):
    d = pred - tgt
    if kind == "huber":
        a = d.abs()
        per = torch.where(a <= beta, 0.5 * d * d, beta * (a - 0.5 * beta)) / beta
    else:
        per = d * d
    return (per * mask).sum() / mask.sum().clamp_min(1.0)
