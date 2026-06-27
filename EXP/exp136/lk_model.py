"""
exp136 — Learnable Kriging (attention over a large neighbor pool)

exp110/111 の「最近傍8点を平坦化した MLP」は (a) 点が最寄り1井の軌跡に潰れ ~1D で 2D 構造が無い
(b) 置換に脆い、という欠陥があった。本モデルは UK と同じく「幾何 → 重み → 値の加重和」を、
**最近傍 M≈2000点(self井除外, ≈十数井に広がる)**上で **置換不変な multi-head attention** として学習する
= 学習可能クリギング。softmax が遠点を自動で~0 重みにするので、多数点を入れても害がない(UKの線形ソルブと違う)。

入力(モデルへ):
  geom : (B, M, 3) = [Δx̃, Δỹ, dist̃]   各近傍の正規化相対座標 + 距離
  val  : (B, M)    = r̃                  各近傍の正規化残差(=値/ラベル)
出力:
  r̃_pred : (B,)    クエリ点の正規化残差
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LearnableKriging(nn.Module):
    def __init__(self, hidden=64, heads=4, value_transform=True, depth=2):
        super().__init__()
        self.heads = int(heads)
        self.value_transform = bool(value_transform)

        # 距離カーネル(幾何 → 各ヘッドの logit)。softmax で UK の λ に対応する重みになる。
        a_layers = []
        d = 3
        for _ in range(depth):
            a_layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        a_layers += [nn.Linear(d, self.heads)]
        self.a_mlp = nn.Sequential(*a_layers)

        # 値変換(幾何 + r̃ → 各ヘッドの値)。identity 寄りにも学習できる。
        if self.value_transform:
            v_layers = []
            d = 4
            for _ in range(depth):
                v_layers += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            v_layers += [nn.Linear(d, self.heads)]
            self.v_mlp = nn.Sequential(*v_layers)

        # ヘッド統合
        self.out = nn.Linear(self.heads, 1)

    def attn_weights(self, geom, mask=None):
        """幾何のみから attention 重み (B,M,heads) を計算。地層非依存なので 1 well で 1 回。"""
        logit = self.a_mlp(geom)                       # (B,M,heads)
        if mask is not None:
            logit = logit.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return torch.softmax(logit, dim=1)

    def predict(self, attn, geom, val):
        """precomputed attn を地層別 val に適用 → r̃_pred (B,)。"""
        if self.value_transform:
            v = self.v_mlp(torch.cat([geom, val.unsqueeze(-1)], dim=-1))   # (B,M,heads)
        else:
            v = val.unsqueeze(-1).expand(-1, -1, self.heads)               # (B,M,heads)
        agg = (attn * v).sum(dim=1)                    # (B,heads)
        return self.out(agg).squeeze(-1)               # (B,)

    def forward(self, geom, val, mask=None):
        return self.predict(self.attn_weights(geom, mask), geom, val)
