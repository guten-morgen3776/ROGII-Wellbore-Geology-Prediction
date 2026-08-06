#!/usr/bin/env python3
"""exp292 — TabM(BatchEnsemble 型 MLP)の最小実装.

Gorishniy et al., "TabM: Advancing Tabular Deep Learning with Parameter-Efficient
Ensembling"(ICLR 2025)。1つの backbone を共有し、member ごとの rank-1 アダプタ
(r, s, b)だけを持たせて k 個の予測を出し平均する。

  member i の実効重み  W_i = W ⊙ (r_i s_i^T)
  forward             y_i = ((x ⊙ r_i) W) ⊙ s_i + b_i

多様性は **r の ±1 ランダム初期化**から来る(全 member が同じバッチを見る)。
逐次ループが無く全て matmul なので MPS で健全に動く
([exp205](../exp205/README.md) の「MPS で RNN が病的」は該当しない)。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BELinear(nn.Module):
    """BatchEnsemble 線形層。x: (k, B, d_in) -> (k, B, d_out)."""

    def __init__(self, d_in: int, d_out: int, k: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(d_in, d_out))
        nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
        # ★±1 のランダム符号が member 間の多様性の源
        self.r = nn.Parameter(torch.randint(0, 2, (k, d_in)).float() * 2 - 1)
        self.s = nn.Parameter(torch.randint(0, 2, (k, d_out)).float() * 2 - 1)
        self.b = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x):
        return torch.matmul(x * self.r[:, None, :], self.W) * self.s[:, None, :] + self.b[:, None, :]


class TabM(nn.Module):
    def __init__(self, d_in: int, k: int = 32, width: int = 512, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        self.k = k
        dims = [d_in] + [width] * depth
        self.blocks = nn.ModuleList([BELinear(dims[i], dims[i + 1], k) for i in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.head = BELinear(width, 1, k)

    def forward(self, x):                       # x: (B, d_in)
        h = x.unsqueeze(0).expand(self.k, -1, -1)
        for blk in self.blocks:
            h = self.drop(torch.relu(blk(h)))
        return self.head(h).squeeze(-1)         # (k, B) = member 別の予測


def fit_model(Xtr, ytr, *, k=32, width=512, depth=3, dropout=0.1,
              epochs=15, batch=1024, lr=2e-3, wd=1e-4, seed=42, device=None,
              Xes=None, yes=None, patience=None, verbose=False):
    """学習だけして (model, device, mu, sd, info) を返す.

    予測を複数チャンクに分けたい場合(本番の val fold は ~750k 行)はこちらを使う。
    """
    m, dev, mu, sd, info = _fit(Xtr, ytr, k=k, width=width, depth=depth, dropout=dropout,
                                epochs=epochs, batch=batch, lr=lr, wd=wd, seed=seed,
                                device=device, Xes=Xes, yes=yes, patience=patience, verbose=verbose)
    return m, dev, mu, sd, info


def fit_predict(Xtr, ytr, Xva, *, batch=1024, **kw):
    """学習して Xva の予測(member 平均)を返す薄いラッパ."""
    m, dev, mu, sd, info = _fit(Xtr, ytr, batch=batch, **kw)
    return predict(m, Xva, dev, max(batch, 4096)) * sd + mu, info


def _fit(Xtr, ytr, *, k=32, width=512, depth=3, dropout=0.1,
         epochs=15, batch=1024, lr=2e-3, wd=1e-4, seed=42, device=None,
         Xes=None, yes=None, patience=None, verbose=False):
    """TabM を学習する.

    patience を与えると (Xes, yes) で early stopping する。probe / 本番では
    **epochs 固定 = early stopping 無し**にする(§5B-3 / §14: epoch は非レバー)。
    """
    dev = device or pick_device()
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    mu, sd = float(ytr.mean()), float(ytr.std())
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor((ytr - mu) / sd, dtype=torch.float32)

    model = TabM(Xtr.shape[1], k=k, width=width, depth=depth, dropout=dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    nstep = max(1, len(Xt) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nstep)

    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for s in range(0, nstep * batch, batch):
            idx = perm[s:s + batch]
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            pred = model(xb)                                  # (k, B)
            loss = ((pred - yb[None, :]) ** 2).mean()          # member ごとに MSE
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        tr_loss = tot / (nstep * batch)
        hist.append(tr_loss)
        if patience is not None and Xes is not None:
            v = predict(model, Xes, dev, batch) * sd + mu
            vr = float(np.sqrt(np.mean((v - yes) ** 2)))
            if verbose:
                print(f"      ep{ep:02d} train={tr_loss:.4f} es_rmse={vr:.4f}", flush=True)
            if vr < best - 1e-4:
                best, bad = vr, 0
                best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        elif verbose:
            print(f"      ep{ep:02d} train={tr_loss:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dev, mu, sd, {"hist": hist, "best_es": None if best == np.inf else best,
                                "epochs_run": len(hist)}


@torch.no_grad()
def predict(model, Xva, dev, batch=4096) -> np.ndarray:
    model.eval()
    Xv = torch.as_tensor(Xva, dtype=torch.float32)
    out = np.empty(len(Xv), np.float64)
    for s in range(0, len(Xv), batch):
        p = model(Xv[s:s + batch].to(dev))       # (k, B)
        out[s:s + batch] = p.mean(0).float().cpu().numpy()
    return out
