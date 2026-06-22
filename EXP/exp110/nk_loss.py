"""
exp110 Neural Kriging — 損失 (nk_loss)

正規化残差空間で L = L1 + λ·L2 (§6.2)。
  L1 = mean((r̃_pred − r̃_true)^2)
  L2 = mean_pairs( (0.5(r̃_pred_i − r̃_pred_j)^2 − γ̃_target(h_ij))^2 ),  h ≤ cutoff, 上限 max_pairs
微分可能 (digitize 不使用, h は固定座標から定数 → r̃_pred のみ勾配)。
γ̃_target = γ/SR^2 (nk_variogram), r̃ も /SR なので土俵一致。1地層分を計算し、学習側で6地層合計。
"""
from __future__ import annotations

import torch

from nk_variogram import gamma_target_torch, pair_cutoff


def form_losses(r_pred, r_true, XY, g, SR, max_pairs=400_000):
    """1地層分。戻り: (L1, L2) を **テンソルで** 返す (caller が λ・スケールを掛けて合成)。
    L1 と L2 はスケールが大きく異なる (グローバル平面残差の総分散 ≫ 局所 sill) ため、
    合成は nk_train 側で同オーダー正規化してから λ を掛ける (§6.3)。r_pred,r_true:(B,), XY:(B,2)。"""
    L1 = torch.mean((r_pred - r_true) ** 2)

    B = r_pred.shape[0]
    if B < 2:
        return L1, torch.zeros((), device=r_pred.device)

    # index 生成は CPU で行い device へ移す (MPS の triu_indices/randperm 不安定回避)
    pair = torch.triu_indices(B, B, offset=1)
    iu = pair[0].to(r_pred.device); ju = pair[1].to(r_pred.device)
    dx = XY[iu, 0] - XY[ju, 0]
    dy = XY[iu, 1] - XY[ju, 1]
    h = torch.sqrt(dx * dx + dy * dy + 1e-12)

    mask = h <= pair_cutoff(g)
    iu, ju, h = iu[mask], ju[mask], h[mask]
    if iu.numel() == 0:
        return L1, torch.zeros((), device=r_pred.device)
    if iu.numel() > max_pairs:
        sel = torch.randperm(iu.numel())[:max_pairs].to(r_pred.device)
        iu, ju, h = iu[sel], ju[sel], h[sel]

    sv = 0.5 * (r_pred[iu] - r_pred[ju]) ** 2
    tgt = gamma_target_torch(h, g, SR)
    L2 = torch.mean((sv - tgt) ** 2)
    return L1, L2
