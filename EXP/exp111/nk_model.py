"""
exp111 Neural Kriging + Gaussian Fourier Features (nk_model)

exp110 の流儀2 MLP に **Gaussian Fourier Features (Tancik 2020, NeurIPS)** を前置し、
浅いネットの spectral bias を緩和して距離構造/高周波関係を陽な RBF カーネル特徴として学習させる。

入力レイアウト (exp110 と同一, nk_data UNCHANGED):
  feats = (B, k_feat*3)  =  近傍ごとに [Δx̃, Δỹ, r̃] を距離昇順に連結
          = [Δx̃_1, Δỹ_1, r̃_1, Δx̃_2, Δỹ_2, r̃_2, ...]
  各近傍の 3 チャネル: (Δx̃,Δỹ)=正規化相対座標(SX,SY≈587/490ft で std~1)、r̃=正規化残差(=値/ラベルチャネル)。

FF の適用範囲 (ff_scope, E3 ablation):
  "coords" (既定/正解): 各近傍の (Δx̃,Δỹ) 2 座標だけに FF を掛け、r̃ はそのまま通す。
                        → FF は「空間位置」を高周波基底に持ち上げ、r̃(値)は線形のまま。
  "all"    (wrong)    : (Δx̃,Δỹ,r̃) 3 チャネル全部に FF。r̃(値)も周期化=情報破壊の対照。
  "raw"    (= exp110) : FF 無し。E0 ベースライン。

FF 写像 (per 2D coord, Gaussian B):
  γ(v) = [cos(2π B v), sin(2π B v)],  B ∈ R^{n_freq×2},  B_ij ~ N(0, σ²)
  出力次元 = 2*n_freq per 2D-coord。k_feat 近傍ぶん連結 + (FF外の)r̃ を結合して MLP へ。
  B は既定 fixed(非学習, Tancik 流)。learnable=True で勾配学習(E5)。
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from nk_common import FORMS


class FourierFeature(nn.Module):
    """Gaussian Fourier Features: 2D 座標 v -> [cos(2π B v), sin(2π B v)] (Tancik 2020)。

    in_dim  : 写像する入力次元 (coords-only なら 2、all なら 3)。
    n_freq  : 周波数(行)数 m。出力次元 = 2*n_freq。
    sigma   : ガウス帯域 σ(Tancik の主ハイパラ)。大きいほど高周波。
    learnable: True で B を学習可能パラメータに(E5)。False は buffer 固定。
    """

    def __init__(self, in_dim, n_freq=8, sigma=1.0, learnable=False, seed=0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_freq = int(n_freq)
        self.out_dim = 2 * self.n_freq
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(self.n_freq, self.in_dim, generator=g) * float(sigma)
        if learnable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)

    def forward(self, v):
        # v: (..., in_dim) -> proj: (..., n_freq)
        proj = 2.0 * math.pi * (v @ self.B.t())
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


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


class FFEncoder(nn.Module):
    """flat 入力 (B, k_feat*3) -> FF 展開 -> (B, ff_out_dim) を MLP に渡すまでを担う。

    ff_scope:
      "raw"    : 恒等(FF 無し)。out_dim = k_feat*3。
      "coords" : 各近傍の (Δx̃,Δỹ) を FF(in_dim=2) で展開、r̃ はそのまま結合。
                 out_dim = k_feat*(2*n_freq + 1)。
      "all"    : 各近傍の (Δx̃,Δỹ,r̃) を FF(in_dim=3) で展開。
                 out_dim = k_feat*(2*n_freq)。
    """

    def __init__(self, k_feat, ff_scope="coords", n_freq=8, sigma=1.0,
                 learnable=False, seed=0):
        super().__init__()
        self.k_feat = int(k_feat)
        self.ff_scope = ff_scope
        if ff_scope == "raw":
            self.ff = None
            self.out_dim = self.k_feat * 3
        elif ff_scope == "coords":
            self.ff = FourierFeature(2, n_freq, sigma, learnable, seed)
            self.out_dim = self.k_feat * (self.ff.out_dim + 1)  # +1 = r̃ をそのまま
        elif ff_scope == "all":
            self.ff = FourierFeature(3, n_freq, sigma, learnable, seed)
            self.out_dim = self.k_feat * self.ff.out_dim
        else:
            raise ValueError(ff_scope)

    def forward(self, feats):
        # feats: (B, k_feat*3) -> (B, k_feat, 3)
        B = feats.shape[0]
        t = feats.view(B, self.k_feat, 3)
        if self.ff_scope == "raw":
            return feats
        if self.ff_scope == "coords":
            coords = t[..., :2]                       # (B, k, 2)
            r = t[..., 2:3]                           # (B, k, 1) 値チャネルはそのまま
            enc = self.ff(coords)                     # (B, k, 2*n_freq)
            out = torch.cat([enc, r], dim=-1)         # (B, k, 2*n_freq+1)
            return out.reshape(B, -1)
        # all
        enc = self.ff(t)                              # (B, k, 2*n_freq)
        return enc.reshape(B, -1)


class NKModel(nn.Module):
    def __init__(self, k_feat, mode="shared", hidden=50, depth=2,
                 ff_scope="raw", n_freq=8, sigma=1.0, learnable=False):
        super().__init__()
        self.mode = mode
        self.ff_scope = ff_scope
        if mode == "shared":
            self.enc = FFEncoder(k_feat, ff_scope, n_freq, sigma, learnable, seed=0)
            self.net = MLP(self.enc.out_dim, hidden, depth)
        elif mode == "per_form":
            # 地層別 6 ネット。FF B は地層間で別 seed(独立基底)にして縮退回避。
            self.encs = nn.ModuleDict({
                c: FFEncoder(k_feat, ff_scope, n_freq, sigma, learnable, seed=i)
                for i, c in enumerate(FORMS)})
            out_dim = self.encs[FORMS[0]].out_dim
            self.nets = nn.ModuleDict({c: MLP(out_dim, hidden, depth) for c in FORMS})
        else:
            raise ValueError(mode)

    def forward(self, feats, c):
        """feats: (B, k_feat*3) -> r̃ (B,)。c は per_form 時のみ使用。"""
        if self.mode == "shared":
            return self.net(self.enc(feats))
        return self.nets[c](self.encs[c](feats))
