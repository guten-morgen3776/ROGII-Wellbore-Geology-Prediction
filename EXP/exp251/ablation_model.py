"""
exp251 — WARP アーキの機構別 ablation モデル(4軸)。

exp140 SCA_U2Net_Reg / exp204 WARP_U2Net を **フラグ付きで再実装**(コピーではなく構造同一の
可変版)。baseline フラグ(全 default)で exp204 WARP_U2Net と**構造・パラメータ数が一致**すること
を verify_equiv.py で検算する。

4軸:
  --no-sam    : USAE(e1-e4)の SAM(位置ゲート)を恒等に
  --no-cam    : UCAE(e5/e6)の CAM(チャネルゲート)を恒等に
  --q-gr      : cross-attn の Query を GR ch(0-6)のみから
  --q-geom    : cross-attn の Query を 幾何 ch(7-14)のみから
  --flat-rsu  : RSU(e1-e4,d1-d4)の入れ子 U-Net を平坦 dilated conv 列に置換
                (外側 U2Net の pooling 階層は維持 = 「RSU 内部の階層のみ」を潰す)

RSU4F(e5/e6/d5)は元から pool 無しの dilated 列なので --flat-rsu の対象外。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---- 入力チャネル定義(build_gr_features.py と一致) ----
GR_IDX = list(range(0, 7))     # hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd
GEOM_IDX = list(range(7, 15))  # z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth


@dataclass
class AblationConfig:
    in_ch: int = 15
    mid_ch: int = 16
    out_ch: int = 64
    sam_kernel: int = 7
    cam_reduction: int = 16
    use_sam: bool = True
    use_cam: bool = True
    flat_rsu: bool = False


class REBNCONV(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


def _upsample_like(x, target_len):
    return F.interpolate(x, size=target_len, mode="linear", align_corners=False)


class RSU(nn.Module):
    """exp140 と同一(入れ子 U-Net: pool でダウンサンプル→skip 連結で復元)。"""
    def __init__(self, height, in_ch, mid_ch, out_ch):
        super().__init__()
        assert height >= 2
        self.height = height
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.enc = nn.ModuleList([REBNCONV(out_ch, mid_ch)])
        for _ in range(1, height - 1):
            self.enc.append(REBNCONV(mid_ch, mid_ch))
        self.bottleneck = REBNCONV(mid_ch, mid_ch, dilation=2)
        self.dec = nn.ModuleList([REBNCONV(mid_ch * 2, mid_ch) for _ in range(height - 2)])
        self.dec_last = REBNCONV(mid_ch * 2, out_ch)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)

    def forward(self, x):
        hxin = self.rebnconvin(x)
        enc_feats = [self.enc[0](hxin)]
        for i in range(1, self.height - 1):
            enc_feats.append(self.enc[i](self.pool(enc_feats[-1])))
        hx = self.bottleneck(enc_feats[-1])
        hx = self.dec[0](torch.cat([hx, enc_feats[-1]], dim=1))
        for i in range(1, self.height - 1):
            skip = enc_feats[self.height - 2 - i]
            hx = _upsample_like(hx, skip.shape[-1])
            hx = self.dec[i](torch.cat([hx, skip], dim=1)) if i < self.height - 2 \
                else self.dec_last(torch.cat([hx, skip], dim=1))
        return hx + hxin


class FlatRSU(nn.Module):
    """RSU の平坦版: pool/入れ子 skip を廃し、同数の conv を dilation 1,2,4,...,32 で直列。

    conv 数を RSU(height) と一致(=2*height)させ、dilation を指数増加させることで
    受容野も概ね揃える → 差分は「入れ子(マルチスケール skip)の有無」に絞られる。
    """
    def __init__(self, height, in_ch, mid_ch, out_ch):
        super().__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        n_body = 2 * height - 2          # in + body(n_body) + last = 2*height 本 = RSU と同数
        dils = [min(2 ** i, 32) for i in range(n_body)]
        body = []
        c = out_ch
        for d in dils:
            body.append(REBNCONV(c, mid_ch, dilation=d))
            c = mid_ch
        self.body = nn.Sequential(*body)
        self.last = REBNCONV(mid_ch, out_ch)

    def forward(self, x):
        hxin = self.rebnconvin(x)
        return self.last(self.body(hxin)) + hxin


class RSU4F(nn.Module):
    """exp140 と同一(pool 無し dilated 列 + 入れ子 skip)。--flat-rsu の対象外。"""
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dilation=1)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dilation=2)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dilation=4)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dilation=8)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dilation=4)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dilation=2)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dilation=1)

    def forward(self, x):
        hxin = self.rebnconvin(x)
        hx1 = self.rebnconv1(hxin)
        hx2 = self.rebnconv2(hx1)
        hx3 = self.rebnconv3(hx2)
        hx4 = self.rebnconv4(hx3)
        hx3d = self.rebnconv3d(torch.cat([hx4, hx3], dim=1))
        hx2d = self.rebnconv2d(torch.cat([hx3d, hx2], dim=1))
        hx1d = self.rebnconv1d(torch.cat([hx2d, hx1], dim=1))
        return hx1d + hxin


class SAM(nn.Module):
    """位置ゲート: ch 方向の max/avg → conv(k) → sigmoid を y1 に乗算。"""
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1):
        max_c = torch.max(y1, dim=1, keepdim=True)[0]
        avg_c = torch.mean(y1, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([max_c, avg_c], dim=1))) * y1


class CAM(nn.Module):
    """チャネルゲート: 長さ方向の max/avg → MLP → sigmoid を y1 に乗算。"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=False),
                                 nn.Linear(hidden, channels))
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1):
        max_s = torch.max(y1, dim=2)[0]
        avg_s = torch.mean(y1, dim=2)
        attn = self.mlp(max_s) + self.mlp(avg_s)
        return self.sigmoid(attn).unsqueeze(-1) * y1


class USAE(nn.Module):
    def __init__(self, height, in_ch, mid_ch, out_ch, sam_kernel=7, use_sam=True, flat_rsu=False):
        super().__init__()
        blk = FlatRSU if flat_rsu else RSU
        self.rsu = blk(height, in_ch, mid_ch, out_ch)
        self.sam = SAM(out_ch, kernel_size=sam_kernel) if use_sam else None

    def forward(self, x):
        y1 = self.rsu(x)
        return y1, (self.sam(y1) if self.sam is not None else y1)


class UCAE(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, reduction=16, bottom=False, use_cam=True):
        super().__init__()
        self.rsu = RSU4F(in_ch, mid_ch, out_ch)
        self.cam = CAM(out_ch, reduction=reduction) if use_cam else None
        self.bottom = bottom

    def forward(self, x):
        y1 = self.rsu(x)
        y2 = self.cam(y1) if self.cam is not None else y1
        return y2 if self.bottom else (y1, y2)


class AblationU2Net(nn.Module):
    """SCA_U2Net_Reg の可変版(use_sam / use_cam / flat_rsu)。default = exp140 と構造一致。"""
    def __init__(self, cfg: AblationConfig = None):
        super().__init__()
        cfg = cfg or AblationConfig()
        c, m, o = cfg.in_ch, cfg.mid_ch, cfg.out_ch
        sk, r = cfg.sam_kernel, cfg.cam_reduction
        fr = cfg.flat_rsu
        blk = FlatRSU if fr else RSU

        self.e1 = USAE(7, c, m, o, sam_kernel=sk, use_sam=cfg.use_sam, flat_rsu=fr)
        self.e2 = USAE(6, o, m, o, sam_kernel=sk, use_sam=cfg.use_sam, flat_rsu=fr)
        self.e3 = USAE(5, o, m, o, sam_kernel=sk, use_sam=cfg.use_sam, flat_rsu=fr)
        self.e4 = USAE(4, o, m, o, sam_kernel=sk, use_sam=cfg.use_sam, flat_rsu=fr)
        self.e5 = UCAE(o, m, o, reduction=r, bottom=False, use_cam=cfg.use_cam)
        self.e6 = UCAE(o, m, o, reduction=r, bottom=True, use_cam=cfg.use_cam)

        self.d5 = RSU4F(o * 2, m, o)
        self.d4 = blk(4, o * 2, m, o)
        self.d3 = blk(5, o * 2, m, o)
        self.d2 = blk(6, o * 2, m, o)
        self.d1 = blk(7, o * 2, m, o)

        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)
        for i in range(1, 7):
            setattr(self, f"side{i}", nn.Conv1d(o, 1, kernel_size=3, padding=1))
        self.outconv = nn.Conv1d(6, 1, kernel_size=1)

    def forward(self, x):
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
        hx1d = self.d1(torch.cat([hx2dup, e1c2], dim=1))

        L = x.shape[-1]
        d1 = self.side1(hx1d)
        d2 = _upsample_like(self.side2(hx2d), L)
        d3 = _upsample_like(self.side3(hx3d), L)
        d4 = _upsample_like(self.side4(hx4d), L)
        d5 = _upsample_like(self.side5(hx5d), L)
        d6 = _upsample_like(self.side6(e6c), L)
        fuse = self.outconv(torch.cat([d1, d2, d3, d4, d5, d6], dim=1)).squeeze(1)
        sides = [d.squeeze(1) for d in (d1, d2, d3, d4, d5, d6)]
        return fuse, sides


class TypewellCrossAttn(nn.Module):
    """Query 元チャネルを q_idx で制限可能(None=全15ch=baseline)。"""
    def __init__(self, in_ch, tw_in=2, d=64, ctx_ch=8, heads=4, q_idx=None):
        super().__init__()
        self.q_idx = q_idx
        q_in = in_ch if q_idx is None else len(q_idx)
        self.q = nn.Linear(q_in, d)
        self.kv = nn.Linear(tw_in, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, ctx_ch)

    def forward(self, feat_bcl, tw_tokens):
        x = feat_bcl.transpose(1, 2)                      # (B,L,C)
        xq = x if self.q_idx is None else x[..., self.q_idx]
        q = self.q(xq)
        kv = self.kv(tw_tokens)
        ctx, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out(ctx).transpose(1, 2)              # (B,ctx_ch,L)


class AblationWARP(nn.Module):
    """exp204 WARP_U2Net の可変版。default フラグ = exp204 と構造一致。"""
    def __init__(self, in_ch=15, tw_T=192, ctx_ch=8, mid_ch=16, out_ch=64,
                 use_typewell=True, q_mode="all", use_sam=True, use_cam=True, flat_rsu=False):
        super().__init__()
        self.use_typewell = use_typewell
        q_idx = {"all": None, "gr": GR_IDX, "geom": GEOM_IDX}[q_mode]
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch, q_idx=q_idx) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = AblationU2Net(AblationConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch,
                                                 use_sam=use_sam, use_cam=use_cam, flat_rsu=flat_rsu))
        # persistence 事前(exp204 と同一): 初期増分 ≈ 0
        nn.init.zeros_(self.unet.outconv.bias)
        nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for i in range(1, 7):
            s = getattr(self.unet, f"side{i}")
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl, tw_tokens):
        if self.use_typewell:
            x = torch.cat([feat_bcl, self.xattn(feat_bcl, tw_tokens)], dim=1)
        else:
            x = feat_bcl
        inc_fuse, inc_sides = self.unet(x)
        return torch.cumsum(inc_fuse, dim=1), [torch.cumsum(s, dim=1) for s in inc_sides]


ARMS = {
    "base":    dict(),
    "no_sam":  dict(use_sam=False),
    "no_cam":  dict(use_cam=False),
    "q_gr":    dict(q_mode="gr"),
    "q_geom":  dict(q_mode="geom"),
    "flat_rsu": dict(flat_rsu=True),
}
