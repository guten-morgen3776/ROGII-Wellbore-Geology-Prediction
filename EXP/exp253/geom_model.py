"""
exp253 — GeomGate / GeomFiLM: SAM の content-blind な空間ゲートを **幾何 conditioned** な
ゲート/変調に置き換える([GeomGate_FiLM_proposal.md](GeomGate_FiLM_proposal.md) の実装)。

exp251 [ablation_model.py](../exp251/ablation_model.py) を土台に拡張。default フラグ = exp204
`WARP_U2Net` と**構造・state_dict が一致**(verify_geom.py で検算)。

## アーム

| arm | 内容 | 判定したいこと |
|---|---|---|
| `gate_e1` | e1 の SAM → **GeomGate**(sigmoid 乗算)。e2-e4 は SAM のまま | 提案 §5 の初手 |
| `film_e1` | e1 の SAM → **GeomFiLM**(scale+shift, `1+γ` 恒等初期化) | Gate vs FiLM(提案 §2.2) |
| `film_e6` | **e6 ボトルネックに GeomFiLM を追加**(SAM は全段そのまま) | ★配置=迂回可能性(提案 §4.2) |

## 設計の根拠

- **条件入力 = base の生の幾何 8ch(index 7-14)**。提案 §4.1 に従い sin/cos・曲率(exp252 で
  悪化/WASH)は混ぜない。★提案の散文は7ch(azimuth 除く)を挙げるがコード片は `geom_ch=8`。
  azimuth は **base 15ch の一員**であり「失敗した派生特徴」ではない(失敗したのは sin/cos 化)ので
  **8ch を採用**(= 幾何ブロックそのまま)。
- **幾何ピラミッドは AvgPool1d**(提案 §3)。maxpool は dxdmd 等の**符号付き量を壊す**。
  ★ただし本 Phase 1 では e1(L0 解像度・pool 不要)と e6(5回 pool)しか使わない。
- **FiLM の恒等初期化**: conv を weight=0/bias=0 → γ=0, β=0 → `y1*(1+0)+0 = y1` = **厳密に恒等**。
- ⚠**Gate は恒等初期化できない**: `sigmoid(conv(geom))` で conv≈0 なら gate=0.5 → 初期に信号半減。
  ただし **SAM も同じ性質**(sigmoid(conv))なので base との比較は公平。

## ★迂回可能性(提案 §4.2 / exp251 の解剖)

- SAM/e5-CAM は **skip 経路のみ**をゲートし、トランク(次段 pool 入力)は**ゲート前** `e*c1` が流れる
  → decoder の conv が学習で代替でき **迂回可能**。exp251 で SAM は非レバー(5-fold Δ−0.075)。
- **e6 だけが唯一経路**(`e6c` は post-CAM がそのまま全下流へ)→ 迂回不能。
  exp251 の `no_cam +1.126` はほぼ e6 由来と読める。
  → `film_e6` は**迂回不能な位置での幾何 conditioning** を測る。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field

# base 15ch の内訳(build_gr_features.py と一致)
GR_IDX = list(range(0, 7))     # hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd
GEOM_IDX = list(range(7, 15))  # z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth
N_GEOM = len(GEOM_IDX)


@dataclass
class GeomConfig:
    in_ch: int = 15
    mid_ch: int = 16
    out_ch: int = 64
    sam_kernel: int = 7
    cam_reduction: int = 16
    geom_ch: int = N_GEOM
    e1_mode: str = "sam"       # "sam"(base) | "gate"(GeomGate) | "film"(GeomFiLM)
    e6_mode: str = "none"      # "none"(base) | "film"(GeomFiLM) | "gate"(GeomGate, 恒等初期化)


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


class RSU4F(nn.Module):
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
    """base の content-blind 位置ゲート: ch方向 max/avg → conv(k) → sigmoid を乗算。"""
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1, geom=None):
        max_c = torch.max(y1, dim=1, keepdim=True)[0]
        avg_c = torch.mean(y1, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([max_c, avg_c], dim=1))) * y1


class GeomGate(nn.Module):
    """提案 §2.1: 幾何 conditioned な乗算ゲート。SAM の max/avg を幾何 8ch に置き換えた形。

    ⚠ 既定では恒等初期化不可(conv≈0 → sigmoid=0.5 → 信号半減)。SAM と同性質なので base とは公平。

    ★`identity_init=True`: weight=0 / bias=+4 → sigmoid(4)=0.982 ≒ 恒等から開始。
      **`film_e6` との clean な A/B に必須**。e6 は既に CAM で sigmoid ゲート済み(`e6c` は post-CAM)
      なので、既定の Gate を足すと**二重ゲート**で初期にボトルネック出力が半減し、film_e6 が持つ
      「厳密な恒等写像から開始」という性質が壊れて比較が不公平になる。
      identity_init にすれば film_e6 との差分は **β(加法シフト)の有無だけ**になる。
    """
    IDENT_BIAS = 4.0    # sigmoid(4.0) = 0.9820

    def __init__(self, channels, geom_ch=N_GEOM, kernel_size=7, identity_init=False):
        super().__init__()
        self.conv = nn.Conv1d(geom_ch, channels, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()
        if identity_init:
            nn.init.zeros_(self.conv.weight)
            nn.init.constant_(self.conv.bias, self.IDENT_BIAS)

    def forward(self, y1, geom):
        return self.sigmoid(self.conv(geom)) * y1


class GeomFiLM(nn.Module):
    """提案 §2.2: 幾何 conditioned な scale+shift。conv を 0 初期化 → 厳密な恒等写像から開始。"""
    def __init__(self, channels, geom_ch=N_GEOM, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(geom_ch, channels * 2, kernel_size, padding=kernel_size // 2)
        nn.init.zeros_(self.conv.weight); nn.init.zeros_(self.conv.bias)   # γ=0, β=0 ⇒ 恒等

    def forward(self, y1, geom):
        gamma, beta = self.conv(geom).chunk(2, dim=1)
        return y1 * (1.0 + gamma) + beta


def _make_mod(mode, channels, geom_ch, sam_kernel):
    return {"sam": lambda: SAM(channels, kernel_size=sam_kernel),
            "gate": lambda: GeomGate(channels, geom_ch, kernel_size=sam_kernel),
            "film": lambda: GeomFiLM(channels, geom_ch, kernel_size=sam_kernel)}[mode]()


class USAE(nn.Module):
    """RSU + 位置変調(SAM / GeomGate / GeomFiLM)。★変調は skip(y2)にのみ効く=base と同じ構造。"""
    def __init__(self, height, in_ch, mid_ch, out_ch, sam_kernel=7, mode="sam", geom_ch=N_GEOM):
        super().__init__()
        self.rsu = RSU(height, in_ch, mid_ch, out_ch)
        self.mode = mode
        self.sam = _make_mod(mode, out_ch, geom_ch, sam_kernel)

    def forward(self, x, geom=None):
        y1 = self.rsu(x)
        return y1, self.sam(y1, geom)


class CAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=False),
                                 nn.Linear(hidden, channels))
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1):
        max_s = torch.max(y1, dim=2)[0]
        avg_s = torch.mean(y1, dim=2)
        return self.sigmoid(self.mlp(max_s) + self.mlp(avg_s)).unsqueeze(-1) * y1


class UCAE(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, reduction=16, bottom=False):
        super().__init__()
        self.rsu = RSU4F(in_ch, mid_ch, out_ch)
        self.cam = CAM(out_ch, reduction=reduction)
        self.bottom = bottom

    def forward(self, x):
        y1 = self.rsu(x)
        y2 = self.cam(y1)
        return y2 if self.bottom else (y1, y2)


class GeomU2Net(nn.Module):
    """SCA_U2Net_Reg の幾何 conditioned 版。default(e1_mode='sam', e6_film=False)= exp140 と一致。"""
    def __init__(self, cfg: GeomConfig = None):
        super().__init__()
        cfg = cfg or GeomConfig()
        self.cfg = cfg
        c, m, o = cfg.in_ch, cfg.mid_ch, cfg.out_ch
        sk, r, g = cfg.sam_kernel, cfg.cam_reduction, cfg.geom_ch

        self.e1 = USAE(7, c, m, o, sam_kernel=sk, mode=cfg.e1_mode, geom_ch=g)
        self.e2 = USAE(6, o, m, o, sam_kernel=sk, mode="sam", geom_ch=g)
        self.e3 = USAE(5, o, m, o, sam_kernel=sk, mode="sam", geom_ch=g)
        self.e4 = USAE(4, o, m, o, sam_kernel=sk, mode="sam", geom_ch=g)
        self.e5 = UCAE(o, m, o, reduction=r, bottom=False)
        self.e6 = UCAE(o, m, o, reduction=r, bottom=True)
        # ★e6 は唯一経路(post-CAM がそのまま全下流へ)= 迂回不能な位置での幾何 conditioning
        #   gate は identity_init=True(bias=+4)で恒等から開始 → film との差分が β の有無だけになる
        self.e6_film = {"none": lambda: None,
                        "film": lambda: GeomFiLM(o, g, kernel_size=sk),
                        "gate": lambda: GeomGate(o, g, kernel_size=sk, identity_init=True),
                        }[cfg.e6_mode]()

        self.d5 = RSU4F(o * 2, m, o)
        self.d4 = RSU(4, o * 2, m, o)
        self.d3 = RSU(5, o * 2, m, o)
        self.d2 = RSU(6, o * 2, m, o)
        self.d1 = RSU(7, o * 2, m, o)

        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)
        # ★幾何ピラミッドは AvgPool(提案 §3: maxpool は符号付き量を壊す)
        self.geom_pool = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        for i in range(1, 7):
            setattr(self, f"side{i}", nn.Conv1d(o, 1, kernel_size=3, padding=1))
        self.outconv = nn.Conv1d(6, 1, kernel_size=1)

    def forward(self, x, geom):
        # geom: (B, geom_ch, L0) = 正規化済み入力から抜いた生の幾何ch
        e1c1, e1c2 = self.e1(x, geom)
        e2c1, e2c2 = self.e2(self.pool(e1c1))
        e3c1, e3c2 = self.e3(self.pool(e2c1))
        e4c1, e4c2 = self.e4(self.pool(e3c1))
        e5c1, e5c2 = self.e5(self.pool(e4c1))
        e6c = self.e6(self.pool(e5c1))

        if self.e6_film is not None:
            # 幾何を e6 と同じ解像度まで AvgPool で 5回落とす(pool 回数は上の pool 呼び出しと同数)
            g = geom
            for _ in range(5):
                g = self.geom_pool(g)
            if g.shape[-1] != e6c.shape[-1]:      # ceil_mode の端数ズレを吸収
                g = _upsample_like(g, e6c.shape[-1])
            e6c = self.e6_film(e6c, g)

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
        return fuse, [d.squeeze(1) for d in (d1, d2, d3, d4, d5, d6)]


class TypewellCrossAttn(nn.Module):
    def __init__(self, in_ch, tw_in=2, d=64, ctx_ch=8, heads=4):
        super().__init__()
        self.q = nn.Linear(in_ch, d)
        self.kv = nn.Linear(tw_in, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, ctx_ch)

    def forward(self, feat_bcl, tw_tokens):
        x = feat_bcl.transpose(1, 2)
        q = self.q(x)
        # ★kv は必ず **1回だけ**呼び、同じテンソルを K/V に渡す(exp204 と同一)。
        #   2回呼ぶと forward の値は同じでも backward で勾配が2経路に分かれ、合算順の違いで
        #   xattn.kv の勾配が ~1e-7 ずれる → 1epoch(75batch)で増幅し loss が 147.696→141.258 に化けた。
        #   base 再現ゲートで検出。この学習は 1e-7 の摂動が数%に育つほど鋭敏([[exp186]] と同型)。
        kv = self.kv(tw_tokens)
        ctx, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out(ctx).transpose(1, 2)


class GeomWARP(nn.Module):
    """exp204 WARP_U2Net の幾何 conditioned 版。default = exp204/exp207 と構造一致。"""
    def __init__(self, in_ch=15, tw_T=192, ctx_ch=8, mid_ch=16, out_ch=64,
                 use_typewell=True, e1_mode="sam", e6_mode="none"):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, ctx_ch=ctx_ch) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = GeomU2Net(GeomConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch,
                                         geom_ch=N_GEOM, e1_mode=e1_mode, e6_mode=e6_mode))
        nn.init.zeros_(self.unet.outconv.bias)
        nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for i in range(1, 7):
            s = getattr(self.unet, f"side{i}")
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl, tw_tokens):
        # ★条件入力は **正規化済みの生の幾何 8ch**(cross-attn の ctx を足す前に抜く)
        geom = feat_bcl[:, GEOM_IDX, :]
        if self.use_typewell:
            x = torch.cat([feat_bcl, self.xattn(feat_bcl, tw_tokens)], dim=1)
        else:
            x = feat_bcl
        inc_fuse, inc_sides = self.unet(x, geom)
        return torch.cumsum(inc_fuse, dim=1), [torch.cumsum(s, dim=1) for s in inc_sides]


ARMS = {
    "base":    dict(),                                  # exp204/207 と一致(再現ゲート用)
    # --- Phase 1 ---
    "gate_e1": dict(e1_mode="gate"),                    # 提案 §5 の初手
    "film_e1": dict(e1_mode="film"),                    # Gate vs FiLM
    "film_e6": dict(e6_mode="film"),                    # ★迂回不能な位置(提案 §4.2)。Phase1 最良 −0.256
    # --- Phase 2(ユーザ提案「gate_e6 の方がいいのでは?」) ---
    # ★e1 の「gate(−0.114)> film(+0.176)」は **gate が良い**のではなく **film が悪い**だった
    #   (no_sam=変調無し が −0.075 で gate_e1 と実質同じ = gate の優位は存在しない)。
    #   → e1 で有害・e6 で有効なのは FiLM 固有の β(加法シフト)の可能性。
    #   gate_e6 は **β を外した film_e6** に相当し、この仮説を直接検証する
    #   (identity_init で恒等から開始 → 差分は β の有無だけ)。
    "gate_e6": dict(e6_mode="gate"),
}
