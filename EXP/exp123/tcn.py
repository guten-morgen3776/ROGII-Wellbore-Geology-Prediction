#!/usr/bin/env python
"""exp089 — 大受容野 1D-TCN(非因果・dilated)+ velocity 積分ヘッド。

設計(可視化 EXP/exp089 の知見を反映):
- 信号は『点ごと』でなく『MD積分』に宿る(生 ΔGR↔ΔTVT≈0, exp088 はモメンタムで向きcorr0.43)
  → dilation を 1..128 と積み**受容野 ~1000 grid-step(stride4 で ~4000ft)**。
- GR は評価ゾーンで両側とも既知 → **非因果(centered)畳み込み**(因果マスクなし)。
- 出力 = per-step velocity v[k]。PS から cumsum して TVT を復元(モメンタム=連続性を構造に内蔵)。
- ヘッドは小さく初期化 → 初期状態 v≈0 = **persistence から学習開始**(良い帰納バイアス)。
"""
from __future__ import annotations
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch, dilation, kernel=3, p=0.0):
        super().__init__()
        pad = dilation * (kernel - 1) // 2          # 'same'・centered(非因果)
        self.c1 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = self.drop(self.act(self.n1(self.c1(x))))
        h = self.drop(self.act(self.n2(self.c2(h))))
        return x + h


class DilatedTCN(nn.Module):
    def __init__(self, in_ch, hidden=64, n_blocks=8, kernel=3, dropout=0.0, head_init=1e-3):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, hidden, 1)
        dils = [2 ** i for i in range(n_blocks)]      # 1,2,4,...,128
        self.blocks = nn.ModuleList(
            [ResBlock(hidden, d, kernel, dropout) for d in dils])
        self.head = nn.Conv1d(hidden, 1, 1)
        # head_init 小=初期 velocity≈0=persistence 開始(既定)。大きくすると初期から振幅を持つ
        # (shrink/init が振幅の cap かを切り分ける確認用, exp089 shrink_sweep)。
        nn.init.normal_(self.head.weight, std=head_init)
        nn.init.zeros_(self.head.bias)
        self.receptive_field = 1 + 2 * (kernel - 1) * (sum(dils))

    def forward(self, x):
        """x: (B, C, L) -> velocity (B, L)。"""
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(1)                # (B, L) per-step velocity(相対TVT/40 単位)


def integrate(vel, ps_idx, valid_mask, scale=1.0):
    """velocity を PS から cumsum して相対 TVT 軌道(B,L)に。

    vel       : (B, L) per-step velocity(生 net 出力)
    ps_idx    : (B,) 各サンプルの PS 粗インデックス
    valid_mask: (B, L) パディング/無効列を 0 に(cumsum 前にゼロ化)
    scale     : per-step velocity の物理スケール(stride 依存)。長系列 cumsum の
                勾配増幅を抑えるため net 出力を O(1) に保ち、ここで実スケールへ戻す。
    返り値    : tvt_rel_pred (B, L) = Σ_{m=ps+1..k} v[m]   (k<=ps では負側・採点は future のみ)
    """
    v = vel * valid_mask * scale
    csum = torch.cumsum(v, dim=1)                     # (B, L)
    base = csum.gather(1, ps_idx.view(-1, 1))         # (B,1) = cumsum at ps
    return csum - base                                 # 相対(PS=0)
