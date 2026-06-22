# 空間座標補間NNへの Fourier Feature 適用提案

## タスク整理

```
目的  : 既知の (座標, ラベル) から未知座標のラベルを推定（空間補間）
入力  : K近傍の相対座標 (K_feat × 3)  ← 距離昇順
出力  : 正規化残差 r̃
規模  : 小モデル・局所少量データ
```

---

## 現状アーキテクチャ

```
入力   : (K_feat * 3)
隠れ   : Linear(K_feat*3, 50) → ReLU → Linear(50, 50) → ReLU
出力   : Linear(50, 1)
最適化 : Adam
```

### 問題点：Spectral Bias

ReLU-MLP は学習過程で低周波成分を先に・強く学習し、高周波成分を学びにくい性質（Spectral Bias）がある。
座標をそのまま入力すると `dx=0.01` と `dx=0.02` を「少し違う数値」としか扱えず、
**「空間的に近い」という構造が最初から存在しない。**

---

## 提案：Gaussian Fourier Feature MLP

### 他手法との比較

| 手法 | 問題点 |
|------|--------|
| Neural Process | 近傍K個をまとめて入力する設計と構造が重複、過剰 |
| GNN | 近傍グラフの明示的構築が必要、少量データでは旨みが少ない |
| SIREN | 全層をsin活性化に置換する必要あり、小規模では過学習リスク増 |
| Deep Kernel Learning | 実装コストが高い、少量データならGP単体で十分なことが多い |

### Gaussian FF が適している理由

- 入力が低次元（3D座標）← Tancik 2020 の対象ドメインそのもの
- 局所的な近傍距離構造をカーネルとして**陽に**与えられる
- アーキテクチャの変更は**入力層の前だけ**、隠れ層はそのまま
- σ 一つで帯域幅を制御でき、過学習しにくい

---

## 変更後アーキテクチャ

```
入力   : (K_feat * 3)
           ↓
[追加] FourierFeature(in_dim=3, n_freq, σ)
           ↓
       (K_feat * 2*n_freq)
           ↓
隠れ   : Linear(K_feat*2*n_freq, 50) → ReLU → Linear(50, 50) → ReLU
出力   : Linear(50, 1)
```

**変更箇所は入力層の前のみ。隠れ層・出力層はそのまま。**

---

## 実装

### FourierFeature モジュール

```python
import torch
import torch.nn as nn
import math

class FourierFeature(nn.Module):
    def __init__(self, in_dim: int, n_freq: int, sigma: float = 1.0):
        super().__init__()
        # 周波数行列 B をランダムサンプリング（固定）
        # register_buffer = 学習しないがモデルの一部として保存
        B = torch.randn(n_freq, in_dim) * sigma
        self.register_buffer('B', B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_dim)
        proj = 2 * math.pi * x @ self.B.T        # (batch, n_freq)
        return torch.cat([torch.sin(proj),
                          torch.cos(proj)], dim=-1)  # (batch, 2*n_freq)
```

### モデル全体

```python
class SpatialNN(nn.Module):
    def __init__(self, K_feat: int, n_freq: int = 8, sigma: float = 1.0):
        super().__init__()
        self.K = K_feat
        self.ff = FourierFeature(in_dim=3, n_freq=n_freq, sigma=sigma)

        in_dim = K_feat * 2 * n_freq

        self.net = nn.Sequential(
            nn.Linear(in_dim, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, K_feat*3)
        coords = x.view(-1, self.K, 3)          # (batch, K, 3)
        feats  = self.ff(coords)                # (batch, K, 2*n_freq)
        feats  = feats.view(feats.size(0), -1)  # (batch, K * 2*n_freq)
        return self.net(feats)
```

---

## 内部動作の詳細

### ① 周波数行列 B の役割

```
B の shape: (n_freq, 3)
B の各行 bᵢ は「3D空間内のランダムな方向と周波数」を表す

  b₁ = [ 0.3, -1.2,  0.8]  ← この方向に σ の強さで振動
  b₂ = [ 2.1,  0.1, -0.5]
  ...

σ が大きい → B の値が大きい → 高周波方向が多くサンプルされる
```

### ② 射影の意味

```
x  = (dx, dy, dz)   ← ある近傍点の相対座標
bᵢ = (b₁, b₂, b₃)

内積: bᵢ · x = b₁·dx + b₂·dy + b₃·dz
           = 「x を bᵢ 方向に射影したスカラー値」
           = その方向の距離成分
```

### ③ RBF カーネルとの等価性（Tancik 2020 の核心）

```
2点 x と x' に対して：
  γ(x)ᵀγ(x') の期待値
  = E_b[ cos(bᵢ·(x - x')) ]
  = exp(-2π²σ² ‖x - x'‖²)   ← RBF カーネル

つまり Fourier Feature = 距離が近い点ほど類似した表現を持つ
という帰納バイアスを手で与える操作
```

---

## ハイパーパラメータ

### σ（帯域幅）

```
σ 小（0.1〜1） → 低周波のみ → 広域のなめらかな変化
σ 大（5〜20）  → 高周波も  → 細かい局所変化

目安: σ ≈ 1 / d_typical
      近傍距離が ~0.1 スケールなら σ = 5〜10 から試す
```

| σ | 挙動 | 適したケース |
|---|------|-------------|
| 0.1〜1 | 滑らか | 広域トレンドが主 |
| 1〜5 | バランス | 中程度の変動 |
| 5〜20 | 高周波対応 | 局所的な急変あり |

### n_freq（サンプル数）

過学習を避けるため小さめから始める。

| n_freq | 入力次元（K_feat=10の場合） | 推奨 |
|--------|--------------------------|------|
| 4 | 80 | 保守的スタート |
| 8 | 160 | 標準 |
| 16 | 320 | 表現力重視 |

### B の固定について

B を固定ランダムにするのは、ランダムサンプリングだけで理論的に十分（Bochner's theorem）であり、学習可能にすると過学習リスクが上がるため。基本は固定で良い。

---

## 理論的背景：Tancik et al. 2020

**"Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains"**  
NeurIPS 2020 / arXiv:2006.10739

- NTK（Neural Tangent Kernel）理論を使って、標準 MLP が高周波成分の学習に**理論的にも実験的にも失敗する**ことを証明
- Fourier Feature を適用することで、実効 NTK を**帯域幅チューナブルな定常カーネル（RBF）に変換**できることを示した
- 著者は NeRF チームと重複（Mildenhall, Barron 等）。NeRF の位置エンコードの理論的裏付けとして同時期に発表

---

## 変更前後の比較

| | 変更前 | 変更後 |
|---|---|---|
| 距離構造 | 暗黙的（学習任せ） | **RBFカーネルとして陽に埋め込み** |
| 高周波対応 | 苦手（Spectral Bias） | σ で制御可能 |
| 実装変更 | ― | 入力層の前のみ |
| パラメータ増加 | ― | B は固定、学習パラメータなし |
| 過学習リスク | 現状維持 | n_freq を小さくすれば同等以下 |
