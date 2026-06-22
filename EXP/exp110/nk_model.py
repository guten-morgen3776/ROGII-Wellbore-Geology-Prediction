"""
exp110 Neural Kriging — モデル (nk_model)

流儀2 MLP (設計 §4): 入力 K_feat*3 → 2隠れ層×50 ReLU → 出力 1 (正規化残差 r̃)。
mode="shared" (既定): 6地層を1ネットで pool (地層識別なし, SR_f 正規化で共通化; exp106 平行性)。
mode="per_form"     : 地層別 6ネット。
流儀3 (DeepSets) は K スイープでソート不安定が出た時の逃げ道で、ここでは未実装 (§5.3)。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from nk_common import FORMS


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=50, depth=2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class NKModel(nn.Module):
    def __init__(self, k_feat, mode="shared", hidden=50, depth=2):
        super().__init__()
        self.mode = mode
        in_dim = k_feat * 3
        if mode == "shared":
            self.net = MLP(in_dim, hidden, depth)
        elif mode == "per_form":
            self.nets = nn.ModuleDict({c: MLP(in_dim, hidden, depth) for c in FORMS})
        else:
            raise ValueError(mode)

    def forward(self, feats, c):
        """feats: (B, k_feat*3) → r̃ (B,). c は per_form 時のみ使用。"""
        if self.mode == "shared":
            return self.net(feats)
        return self.nets[c](feats)
