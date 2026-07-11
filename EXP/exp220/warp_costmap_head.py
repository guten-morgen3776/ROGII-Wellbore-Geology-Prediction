"""
exp220 armR(readout probe)— SEGN の「学習 cost-map + 事後平均デコード」trunk。

WARP と同じ backbone/ruler を使い、**出力ヘッドだけ**を分布化する:
  dist_head: Conv1d(64, K) → 各深度 L で K 個の絶対 offset ビン上の logits
  p = softmax(logits/τ)              (候補 TVT-offset 上の事後分布 = SEGN の p_t(z))
  pred = Σ_k p_k · center_k          (事後平均デコード = SEGN の mean readout; cumsum なし)
ビン center = ±half_width ft を K 等分(既定 K=161, ±80ft@1ft; 深部27–35ft + 断層step カバー)。
初期化: dist_head を微小 → 初期 p≈一様 → 初期 pred≈0(=persistence 事前)。

損失: soft-binned CE(target offset を Gaussian で soft ビン化)+ 小 aux RMSE-on-mean(λ 報告)。
  ※ λ を上げ過ぎると mean=MMSE=WARP の人工的 rho~1 を作る(collapse判定を汚す)ので小さく保ち報告。

KEY QUESTION の armR 側: この分布ヘッドは点回帰 WARP に崩壊するか(rho(armR,warp)≈1)、
PF の固定Gaussianを学習し直すだけか(rho(armR,pf)≈1)、あるいは別種の脱相関信号か。
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP140 = Path(__file__).resolve().parent.parent / "exp140" / "src"
EXP204 = Path(__file__).resolve().parent.parent / "exp204"
sys.path.insert(0, str(EXP140))
sys.path.insert(0, str(EXP204))
from model import SCA_U2Net_Reg, UNetRegConfig, RSU, RSU4F, _upsample_like  # noqa: E402
from warp_model import TypewellCrossAttn  # noqa: E402


class SCA_U2Net_Feat(SCA_U2Net_Reg):
    """SCA_U2Net_Reg と同一 backbone。最終デコーダ特徴 hx1d:(B,out_ch,L) を露出。"""
    def forward_feat(self, x: torch.Tensor) -> torch.Tensor:
        e1c1, e1c2 = self.e1(x)
        e2c1, e2c2 = self.e2(self.pool(e1c1))
        e3c1, e3c2 = self.e3(self.pool(e2c1))
        e4c1, e4c2 = self.e4(self.pool(e3c1))
        e5c1, e5c2 = self.e5(self.pool(e4c1))
        e6c = self.e6(self.pool(e5c1))
        hx6up = _upsample_like(e6c, e5c2.shape[-1])
        hx5d = self.d5(torch.cat([hx6up, e5c2], dim=1))
        hx5dup = _upsample_like(hx5d, e4c2.shape[-1])
        hx4d = self.d4(torch.cat([hx5dup, e4c2], dim=1))
        hx4dup = _upsample_like(hx4d, e3c2.shape[-1])
        hx3d = self.d3(torch.cat([hx4dup, e3c2], dim=1))
        hx3dup = _upsample_like(hx3d, e2c2.shape[-1])
        hx2d = self.d2(torch.cat([hx3dup, e2c2], dim=1))
        hx2dup = _upsample_like(hx2d, e1c2.shape[-1])
        hx1d = self.d1(torch.cat([hx2dup, e1c2], dim=1))       # (B, out_ch, L)
        return hx1d


class WARP_CostMap(nn.Module):
    def __init__(self, in_ch: int = 15, tw_T: int = 192, ctx_ch: int = 8,
                 K: int = 161, half_width: float = 80.0, out_ch: int = 64,
                 mid_ch: int = 16, use_typewell: bool = True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = SCA_U2Net_Feat(UNetRegConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch))
        self.dist_head = nn.Conv1d(out_ch, K, kernel_size=3, padding=1)
        # 微小初期化 → 初期 p≈一様 → 初期 pred≈0(persistence 事前, WARP と同精神)
        nn.init.zeros_(self.dist_head.bias)
        nn.init.normal_(self.dist_head.weight, std=1e-4)
        centers = torch.linspace(-half_width, half_width, K)   # (K,) 絶対 offset ビン
        self.register_buffer("centers", centers)
        self.bin_step = float(centers[1] - centers[0])
        self.K = K

    def forward(self, feat_bcl: torch.Tensor, tw_tokens: torch.Tensor, tau: float = 1.0):
        """(B,C,L),(B,T,2) -> (pred_offset:(B,L), logits:(B,K,L))。pred は事後平均デコード。"""
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        hx1d = self.unet.forward_feat(x)                       # (B, out_ch, L)
        logits = self.dist_head(hx1d)                         # (B, K, L)
        p = F.softmax(logits / tau, dim=1)                    # 候補offset上の事後 p_t(z)
        pred = (p * self.centers[None, :, None]).sum(1)       # (B,L) Σ p·center = mean decode
        return pred, logits

    @torch.no_grad()
    def decode_mode(self, logits: torch.Tensor) -> torch.Tensor:
        """mode(argmax)デコード(比較用; SEGN では脆い)。"""
        return self.centers[logits.argmax(1)]                 # (B,L)


def soft_bin_ce_loss(logits, target_offset, mask, centers, sigma_bins=1.5,
                     pred=None, aux_lambda=0.05):
    """soft-binned CE(target を Gaussian で soft ビン化)+ 小 aux masked-RMSE-on-mean。

    logits:(B,K,L) target_offset:(B,L) mask:(B,L) centers:(K,)。
    aux_lambda は報告用に小さく(mean=MMSE=WARP の人工 rho を避ける)。返り値 (loss, ce, aux)。
    """
    B, K, L = logits.shape
    step = float(centers[1] - centers[0])
    # target をビン座標へ → Gaussian soft ラベル
    tb = (target_offset.clamp(float(centers[0]), float(centers[-1])) - float(centers[0])) / step  # (B,L) in [0,K-1]
    kidx = torch.arange(K, device=logits.device).view(1, K, 1)                                     # (1,K,1)
    soft = torch.exp(-0.5 * ((kidx - tb.unsqueeze(1)) / sigma_bins) ** 2)                          # (B,K,L)
    soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-9)
    logp = F.log_softmax(logits, dim=1)                                                            # (B,K,L)
    ce_pt = -(soft * logp).sum(1)                                                                  # (B,L)
    m = mask.float(); n = m.sum().clamp_min(1.0)
    ce = (ce_pt * m).sum() / n
    aux = torch.zeros((), device=logits.device)
    if pred is not None and aux_lambda > 0:
        aux = torch.sqrt((((pred - target_offset) ** 2) * m).sum() / n + 1e-8)
    return ce + aux_lambda * aux, ce.detach(), aux.detach()


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    B, C, L, T, K = 2, 15, 320, 192, 161
    m = WARP_CostMap(in_ch=C, tw_T=T, K=K).to(dev)
    feat = torch.randn(B, C, L, device=dev); tw = torch.randn(B, T, 2, device=dev)
    tgt = 10.0 * torch.randn(B, L, device=dev); mask = torch.ones(B, L, device=dev)
    pred, logits = m(feat, tw)
    loss, ce, aux = soft_bin_ce_loss(logits, tgt, mask, m.centers, pred=pred, aux_lambda=0.05)
    print(f"[smoke] WARP_CostMap pred {tuple(pred.shape)} logits {tuple(logits.shape)} "
          f"(expect (2,320),(2,161,320))")
    print(f"[smoke] loss={loss.item():.4f} ce={ce.item():.4f} aux={aux.item():.4f} "
          f"init|pred|max={pred.abs().max().item():.3e} (≈0 expected) "
          f"params={sum(p.numel() for p in m.parameters()):,}  device={dev}")
    assert pred.shape == (B, L) and logits.shape == (B, K, L)
    print("[smoke] OK — armR forward/loss; mode decode:", tuple(m.decode_mode(logits).shape))
