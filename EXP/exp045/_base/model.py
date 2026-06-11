# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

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
        self.backbone = UNetResNet(in_c=21)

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
        image = torch.cat([image, t_coords, h_coords], dim=1)
        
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