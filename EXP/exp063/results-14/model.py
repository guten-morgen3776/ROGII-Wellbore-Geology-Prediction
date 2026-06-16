# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

# exp060/exp061: explicit-match cost-volume front-end (see COST_VOLUME_PROPOSAL.md / REVISION_PLAN.md).
from cost_volume_sdf import CostVolumeFront, column_match_ce, chain_rule_consistency

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(1, channel // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channel // reduction), channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResBlockWithSE(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        identity = x
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return F.gelu(out)

class UNetResNet(nn.Module):
    def __init__(self, in_c=21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )
        
        self.layer1 = self._make_layer(32, 64, blocks=2, stride=2)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)

    def _make_layer(self, in_c, out_c, blocks, stride):
        layers = [ResBlockWithSE(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(ResBlockWithSE(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        f0 = self.stem(x)
        f1 = self.layer1(f0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f0, f1, f2, f3, f4

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        size = x.shape[-2:]
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        x5 = self.global_pool(x)
        x5 = F.interpolate(x5, size=size, mode='bilinear', align_corners=False)
        out = torch.cat([x1, x2, x3, x4, x5], dim=1)
        return self.out_conv(out)

class UpBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_c + skip_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU()
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class GeoSteerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_type = ["inference", "loss"]
        self.D = nn.Parameter(torch.zeros(1))

        self.norm = nn.InstanceNorm2d(17)
        # exp060: backbone in-channels = 21 baseline + cost-volume channels (0 when CV_ENABLE=False).
        self.backbone = UNetResNet(in_c=Config.in_channels())

        self.aspp = ASPP(512, 256)

        self.up3 = UpBlock(256, 256, 128)
        self.up2 = UpBlock(128, 128, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = UpBlock(32, 32, 32)

        self.head = nn.Sequential(
            nn.Conv2d(34, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1)
        )

        # exp060: built LAST so it never perturbs the RNG-seeded init of the modules above ->
        # CV_ENABLE=False is byte-for-byte the exp045 baseline. None when disabled.
        self.cv_front = None
        if getattr(Config, "CV_ENABLE", False) and Config.cv_extra_channels() > 0:
            self.cv_front = CostVolumeFront(
                in_ch=1,
                dim=Config.CV_DIM,
                scales=tuple(Config.CV_SCALES),
                use_prior=getattr(Config, "CV_USE_PRIOR", False),
                hidden=getattr(Config, "CV_HIDDEN", 48),
                use_val=getattr(Config, "CV_USE_VAL", True),
                use_dgr=getattr(Config, "CV_USE_DGR", False),
            )

    def forward(self, batch):
        device = self.D.device
        t_gr = batch["t_gr"].to(device)
        h_gr = batch["h_gr"].to(device)
        t_tvt = batch["t_seg_tvt"].to(device)
        h_tvt = batch["h_seg_tvt"].to(device)
        h_hist_mask = batch["history_mask"].to(device)
        t_feat = batch["t_feat"].to(device) 
        h_feat = batch["h_feat"].to(device) 
        
        t_mask = batch["t_mask"].to(device)
        h_mask = batch["h_mask"].to(device)

        B, T = t_gr.shape
        _, H = h_gr.shape
        
        t_gr_img = t_gr.reshape(B, 1, T, 1).expand(B, 1, T, H)
        h_gr_img = h_gr.reshape(B, 1, 1, H).expand(B, 1, T, H)
        gr_diff = t_gr_img - h_gr_img
        
        t_tvt_img = t_tvt.reshape(B, 1, T, 1).expand(B, 1, T, H)
        h_tvt_img = h_tvt.reshape(B, 1, 1, H).expand(B, 1, T, H)
        
        # FIXED Scale tvt_diff by 40.0 to physically normalize history_img to [-3, 3] range
        tvt_diff = (t_tvt_img - h_tvt_img) / 40.0
        
        hist_mask_img = h_hist_mask.reshape(B, 1, 1, H).expand(B, 1, T, H)
        history_img = tvt_diff * hist_mask_img
        
        t_extra = t_feat[:, 1:, :].reshape(B, 3, T, 1).expand(B, 3, T, H)
        h_extra = h_feat[:, 1:, :].reshape(B, 11, 1, H).expand(B, 11, T, H)

        continuous_feats = torch.cat([
            t_gr_img,
            h_gr_img,
            gr_diff,
            t_extra,
            h_extra
        ], dim=1) # 17 channels
        
        continuous_feats = self.norm(continuous_feats)

        image = torch.cat([
            continuous_feats,
            history_img,
            hist_mask_img
        ], dim=1) # 19 channels total
        
        t_coords = torch.linspace(-1, 1, T, dtype=torch.float32, device=device).view(1, 1, T, 1).expand(B, 1, T, H)
        h_coords = torch.linspace(-1, 1, H, dtype=torch.float32, device=device).view(1, 1, 1, H).expand(B, 1, T, H)
        image = torch.cat([image, t_coords, h_coords], dim=1)   # 21 channels (baseline)

        # exp060: append the EXPLICIT cost volume (+ optional dead-reckoning prior). The Siamese GR
        # descriptor + cosine correlation COMPUTES the match (transferable) instead of asking the UNet
        # to learn it from 54 wells. None when CV_ENABLE=False -> image stays 21ch == exp045 baseline.
        match_logits = None
        if self.cv_front is not None:
            h_tvt_pred = batch["h_tvt_pred"].to(device) if "h_tvt_pred" in batch else None
            # §7.1: feed RAW fine horizontal GR (and dGR) to the descriptor when available; the front-end
            # pools descriptors down to W AFTER encoding. Falls back to panel-resolution when CV_FINE_HORIZ off.
            fine = getattr(Config, "CV_FINE_HORIZ", False) and "h_gr_fine" in batch
            hz_gr = batch["h_gr_fine"].to(device)[:, None, :] if fine else h_gr[:, None, :]
            tw_gr = t_gr[:, None, :]
            # ★exp061: GR change-rate (dGR) descriptor inputs (present when CV_USE_DGR)
            tw_dgr = batch["t_dgr"].to(device)[:, None, :] if "t_dgr" in batch else None
            hz_dgr = batch["h_dgr"].to(device)[:, None, :] if "h_dgr" in batch else None
            cost, match_logits = self.cv_front(
                T, H, tw_gr=tw_gr, hz_gr=hz_gr, tw_dgr=tw_dgr, hz_dgr=hz_dgr,
                t_tvt=t_tvt, h_tvt_pred=h_tvt_pred,
            )
            image = torch.cat([image, cost.to(image.dtype)], dim=1)   # 21 + cost(+prior)

        f0, f1, f2, f3, f4 = self.backbone(image)
        
        x = self.aspp(f4)
        x = self.up3(x, f3)
        x = self.up2(x, f2)
        x = self.up1(x, f1)
        x = self.up0(x, f0)
        
        x = torch.cat([x, history_img, hist_mask_img], dim=1)
        
        sdf = self.head(x)
        sdf = torch.tanh(sdf) * 3

        output = {}
        if "loss" in self.output_type and "sdf" in batch:
            target = batch["sdf"].to(device)
            mask   = t_mask[:, None, :, None] * h_mask[:, None, None, :]

            eval_mask = batch["eval_mask"].to(device) if "eval_mask" in batch else None
            sdf_loss = do_masked_hybrid_loss(sdf, target, mask, eval_mask)

            # exp045: additive per-column RANKING loss. RANK_W=0 -> never computed -> exact parity.
            if getattr(Config, "RANK_W", 0.0) > 0.0 and "matched_mask" in batch:
                rl = do_rank_loss(
                    sdf,
                    batch["matched_idx"].to(device),
                    batch["matched_mask"].to(device),
                    t_mask,
                    t_tvt,                 # t_seg_tvt (B,T), already moved to device above
                    h_tvt,                 # h_seg_tvt (B,H), already moved to device above
                    eval_mask,
                    Config,
                )
                sdf_loss = sdf_loss + Config.RANK_W * rl
                output["rank_loss"] = rl.detach()

            # exp060: column-match CE on the EXPLICIT cost volume (not the SDF shadow). This is the
            # decisive difference from exp045's rank loss (COST_VOLUME_PROPOSAL.md §4.4): there is a
            # real match here to sharpen. CV_AUX_W=0 -> never computed.
            if (self.cv_front is not None and match_logits is not None
                    and getattr(Config, "CV_AUX_W", 0.0) > 0.0 and "matched_idx" in batch):
                col_mask = batch["matched_mask"].to(device)
                if getattr(Config, "CV_AUX_FUTURE_ONLY", True) and "eval_mask" in batch:
                    col_mask = col_mask * batch["eval_mask"].to(device)   # supervise scored future cols
                aux = column_match_ce(
                    match_logits,
                    batch["matched_idx"].to(device),
                    col_mask=col_mask,
                    row_valid=t_mask,
                    sigma_rows=getattr(Config, "CV_AUX_SIGMA", 2.0),
                    neg_fill=getattr(Config, "CV_AUX_NEG_FILL", -1.0e4),
                )
                sdf_loss = sdf_loss + Config.CV_AUX_W * aux
                output["cv_aux_loss"] = aux.detach()

            # ★exp061 修正B: chain-rule (full-curve) consistency loss on the decoded (soft-argmin) trajectory.
            # Leak-free self-consistency (uses no true TVT): the trajectory's implied GR change must match the
            # observed GR change. CHAIN_W=0 -> never computed. (REVISION_PLAN.md §3)
            if (float(getattr(Config, "CHAIN_W", 0.0)) > 0.0
                    and "t_gr_chain" in batch and "h_gr_chain" in batch):
                ch = chain_rule_consistency(
                    sdf,
                    t_tvt,                                 # t_seg_tvt (B,T) ascending
                    t_mask,
                    batch["t_gr_chain"].to(device),        # standardized typewell GR curve (B,T)
                    batch["h_gr_chain"].to(device),        # standardized observed horizontal GR per col (B,W)
                    eval_mask,
                    Config,
                )
                # ★FIX① warmup: train.py sets Config.CHAIN_W_EFF each epoch (CHAIN_W ramped 0->full); fall
                # back to the static CHAIN_W when not set (eval before first epoch / smoke).
                w_eff = getattr(Config, "CHAIN_W_EFF", None)
                w_eff = Config.CHAIN_W if w_eff is None else float(w_eff)
                sdf_loss = sdf_loss + w_eff * ch
                output["chain_loss"] = ch.detach()

            output["sdf_loss"] = sdf_loss

        if "inference" in self.output_type:
            output["sdf"] = sdf

        return output

def do_masked_hybrid_loss(predict, target, mask, eval_mask=None):
    mse = F.mse_loss(predict, target, reduction="none")
    l1 = F.l1_loss(predict, target, reduction="none")
    base_loss = mse + 0.5 * l1

    # exp044: Gaussian valley weight keyed on the TRUE SDF `target` (vertical distance to
    # the real trajectory). NEVER key this on gr_diff: the GR-difference heatmap has many
    # aliased decoy valleys (exp031/036/037), so weighting by GR-match would up-weight wrong
    # layers. Defaults A=2, K=1 reproduce the original 1 + 2*exp(-target^2).
    A = Config.LOSS_SHARP_A
    K = Config.LOSS_SHARP_K
    target_weight = 1.0 + A * torch.exp(-K * torch.square(target))

    # eval-zone column weight: up-weight the scored future columns (TVT_input==NaN),
    # aligning the objective with the per-1ft pooled metric. Off by default.
    if Config.LOSS_MODE == "evalzone" and eval_mask is not None and Config.LOSS_EVAL_BETA > 0:
        col_w = 1.0 + Config.LOSS_EVAL_BETA * eval_mask[:, None, None, :]  # (B,1,1,H)
        target_weight = target_weight * col_w
    
    loss = ((base_loss * target_weight) * mask).sum() / ((mask * target_weight).sum() + 1e-8)
    return loss


def do_rank_loss(sdf_pred, matched_idx, matched_mask, t_mask,
                 t_seg_tvt, h_seg_tvt, eval_mask, cfg):
    """
    exp045 per-column RANKING loss (added on top of do_masked_hybrid_loss).

    Treats each horizontal column j as a competition over the T typewell rows i: which row's
    TVT is the match (= the per-column argmin the Viterbi decode and the metric consume). This
    optimizes that competition directly, instead of regressing the SDF field's shadow.

    Core (always on when RANK_W>0): per-column CROSS-ENTROPY with a narrow-Gaussian soft label on
      the true zero-crossing row matched_idx. softmax over rows of logits = -|sdf|/tau forces mass
      onto the true valley and (via the normalizer) actively fills in decoy valleys.
    Optional add-ons (default OFF):
      RANK_MARGIN_W>0 : top-k far-decoy hinge — true row's |sdf| must beat every far decoy by RANK_MARGIN.
      RANK_SA_W>0     : soft-argmin expected-TVT (ft) Huber calibration (GHOSTS on symmetric aliasing).

    Shapes
      sdf_pred    : (B,1,T,H) float, model output tanh*3 in [-3,3]
      matched_idx : (B,H) int64   true zero-crossing row per column
      matched_mask: (B,H) float   1 = true crossing inside crop AND column real (per-column validity)
      t_mask      : (B,T) float   1 = real typewell row (0 = edge padding)
      t_seg_tvt   : (B,T) float   typewell TVT per row (ft); used by the soft-argmin add-on
      h_seg_tvt   : (B,H) float   horizontal TVT per col (ft, teacher); used by the soft-argmin add-on
      eval_mask   : (B,H) float   1 = scored future column (optional up-weight)
    Returns: scalar fp32 tensor (UNWEIGHTED; caller multiplies by cfg.RANK_W).
    """
    B, _, T, H = sdf_pred.shape
    dev = sdf_pred.device
    NEG = float(getattr(cfg, "RANK_NEG_FILL", -1.0e4))   # finite fp16/log_softmax-safe "-inf"

    # (B,1,T,H) -> (B,T,H); force fp32 (softmax over T=256 + ft-scale TVT must not be fp16)
    s = sdf_pred[:, 0].float()                           # (B,T,H) signed sdf
    abs_s = s.abs()                                      # (B,T,H) cost = |sdf|
    tau = float(getattr(cfg, "RANK_TAU", 0.2))

    row_valid = (t_mask > 0.5).view(B, T, 1)             # (B,T,1) real typewell rows
    idx = matched_idx.long().clamp(0, T - 1)             # (B,H) safety clamp

    # ---- logits over rows i per column j ----
    if bool(getattr(cfg, "RANK_USE_SQUARE", False)):
        logits = -(s * s) / tau                          # (B,T,H) sharper valley
    else:
        logits = -abs_s / tau                            # (B,T,H) distance form
    logits = torch.where(row_valid, logits, logits.new_full((), NEG))  # mask padded rows OUT
    logp = F.log_softmax(logits, dim=1)                  # (B,T,H) fp32, stable

    # ---- (1) cross-entropy core (narrow-Gaussian soft label or one-hot) ----
    sigma = getattr(cfg, "RANK_LABEL_SIGMA", 2.0)
    if sigma is not None and float(sigma) > 0.0:
        rows = torch.arange(T, device=dev, dtype=torch.float32).view(1, T, 1)  # (1,T,1)
        center = idx.view(B, 1, H).float()                                     # (B,1,H)
        logq = -((rows - center) ** 2) / (2.0 * float(sigma) ** 2)             # (B,T,H)
        logq = torch.where(row_valid, logq, logq.new_full((), NEG))            # target never on pad rows
        q = torch.softmax(logq, dim=1)                                         # (B,T,H) normalized over valid rows
        per_col = -(q * logp).sum(dim=1)                                       # (B,H) soft CE
    else:
        per_col = -logp.gather(1, idx.view(B, 1, H)).squeeze(1)               # (B,H) one-hot CE

    # ---- (2) OPTIONAL top-k far-decoy margin hinge ----
    margin_w = float(getattr(cfg, "RANK_MARGIN_W", 0.0))
    if margin_w > 0.0:
        BIG = -NEG                                       # finite "+inf" for excluded candidate rows
        band = int(getattr(cfg, "RANK_BAND", 4))
        row_ix = torch.arange(T, device=dev).view(1, T, 1)                    # (1,T,1)
        far = (row_ix - idx.view(B, 1, H)).abs() > band                       # (B,T,H) decoy candidates
        cand = abs_s.masked_fill(~far, BIG).masked_fill(~row_valid, BIG)      # (B,T,H)
        k = min(int(getattr(cfg, "RANK_TOPK", 8)), T)
        hard, _ = cand.topk(k, dim=1, largest=False)                          # (B,k,H) smallest-|sdf| far decoys
        hard_valid = (hard < BIG * 0.5).float()                              # (B,k,H) ignore filled slots
        true_abs = abs_s.gather(1, idx.view(B, 1, H))                         # (B,1,H)
        margin = float(getattr(cfg, "RANK_MARGIN", 0.4))
        viol = F.relu(true_abs + margin - hard) * hard_valid                  # (B,k,H) hinge
        mr = viol.sum(dim=1) / (hard_valid.sum(dim=1) + 1e-6)                 # (B,H)
        per_col = per_col + margin_w * mr

    # ---- (3) OPTIONAL soft-argmin expected-TVT (ft) Huber calibration (ghost-prone; default off) ----
    sa_w = float(getattr(cfg, "RANK_SA_W", 0.0))
    if sa_w > 0.0:
        p = logp.exp()                                                        # (B,T,H)
        exp_tvt = (p * t_seg_tvt.float().unsqueeze(-1)).sum(dim=1)            # (B,H) expected decoded TVT (can ghost)
        err = exp_tvt - h_seg_tvt.float()                                     # (B,H) ft residual
        d = float(getattr(cfg, "RANK_SA_HUBER", 8.0))
        ae = err.abs()
        huber = torch.where(ae <= d, 0.5 * err * err, d * (ae - 0.5 * d))     # (B,H)
        per_col = per_col + sa_w * huber

    # ---- per-column validity + optional eval-zone up-weight; masked mean ----
    # matched_mask omits typewell-row validity; the edge-padded crop can (rarely) make argmin land on a
    # padded row (t_mask==0) that the softmax above masks out. Intersect with target-row validity so the CE
    # target is always a real row -> prevents a NEG-fill blowup under the one-hot ablation (sigma<=0).
    # No-op on real data with soft labels (verify prevalence 0/278694); finite*0 zeroes any such column.
    tgt_valid = t_mask.gather(1, idx)                                          # (B,H) is the matched row real?
    col_w = matched_mask.float() * tgt_valid                                   # (B,H)
    eb = float(getattr(cfg, "RANK_EVAL_BETA", 0.0))
    if eb > 0.0 and eval_mask is not None:
        col_w = col_w * (1.0 + eb * eval_mask.float())                        # multiply -> invalid cols stay 0
    return (per_col * col_w).sum() / (col_w.sum() + 1e-8)                     # scalar fp32 (all-invalid -> 0)
