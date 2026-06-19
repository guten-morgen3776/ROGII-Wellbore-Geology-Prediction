"""
exp077 — 最小CNN-SDF 特徴量試行錯誤ハーネス(概算RMSE 高速算出)
============================================================

目的
----
CNN-SDF の「入力チャネル(=特徴量)」を足し引きして、概算の honest-ish CV RMSE を
**数分** で得るための最小ハーネス。小モデル(数万パラメータの小型UNet)+ 井サブセット +
少epoch で回し、「この特徴量は効くのか?」の **方向性** を素早く見る。

CNN-SDF の最小骨格(exp042 デモ相当)だけを残してある:
  入力: 2D GRパネル(型井GRを横展開 × 水平GRを縦展開) + history
  ターゲット: SDF[i,j] = (h_tvt[j] - t_tvt[i]) / 40, clip(-3,3)  に masked-MSE
  デコード: 各水平列 j で argmin_i |SDF[i,j]| (既定は PS点アンカー付き貪欲Viterbi)
  評価: 評価ゾーン(TVT_input=NaN)の per-1ft RMSE をプール集計

★CV鉄則(exp012 の実害, CLAUDE.md): **サブセットRMSEは楽観化する。**
  採否・優劣の最終判断は必ず 773フル(Kaggle)で。本スクリプトは飽くまで方向性確認用。
  → 同じ held-out 集合で **persistence も併測** し、Δ(model - persistence) で相対比較する。
     persistence pooled が ~15.6-15.9 に出れば集計ハーネスは健全(773フルなら 15.9099)。

特徴量(チャネル)の試し方
--------------------------
下の FEATURE_REGISTRY に名前→(ctx)->（T,H)配列 の関数を足すだけ。
実行時に --features で使うチャネル名を列挙する。例:

  # 最小(exp042デモ相当, 3ch)
  python quick_rmse.py --features t_gr h_gr history

  # 明示GR差ヒートマップ + dGR + 幾何Zを追加して比較
  python quick_rmse.py --features t_gr h_gr history gr_diff t_dgr h_dgr h_z

使い方
------
  PY=EXP/exp042/.venv/bin/python
  $PY EXP/exp077/quick_rmse.py --n-wells 150 --epochs 6 --features t_gr h_gr history
  $PY EXP/exp077/quick_rmse.py --smoke                      # 動作確認(極小)
  $PY EXP/exp077/quick_rmse.py --list-features              # 使えるチャネル一覧
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# パス解決 (ローカル / Kaggle 両対応)
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()
if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    GROUPS_CSV = next(iter(Path("/kaggle/input").rglob("typewell_groups.csv")), None)
    OUT_DIR = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[2]
    INPUT = ROOT / "input"
    GROUPS_CSV = ROOT / "EDA" / "typewell_groups.csv"
    OUT_DIR = Path(__file__).resolve().parent


# =============================================================================
# パネル幾何(固定サイズ)。exp042 デモ準拠。
# =============================================================================
T_GRID_STEP = 0.5      # 型井を 0.5ft 刻みの TVT グリッドにリサンプル
T_H = 128              # 型井: PS-TVT から手前
T_F = 128              # 型井: PS-TVT から先   -> T = 256
T = T_H + T_F
H_S = 12               # 水平: 1列あたり何 ft をブロック平均するか
H_H = 64               # 水平: PS 手前(history)列数
H_F = 704              # 水平: PS 先(future, 評価対象)列数  -> H = 768
H = H_H + H_F
SDF_SCALE = 40.0       # SDF 正規化(/40ft), tanh*3 で ±120ft 飽和
SAVGOL_WIN = 51        # 水平GR 平滑窓(奇数)


# =============================================================================
# 1 well を読み込み、特徴量ビルダーに渡す ctx(生の中間量)を作る
#   - 型井: TVT で昇順 -> 0.5ft グリッドに interp -> PS-TVT 中心に ±(T_H,T_F) クロップ
#   - 水平: GR を平滑 -> PS で前後分割 -> H_S ft ごとブロック平均で列に
#   leak-free: history は既知 TVT_input のみ、型井クロップ中心も既知 last_known を使う。
#              SDF ターゲットの h_tvt(真値)は学習(train well)の loss だけに使い、
#              評価(held-out)では決して loss/historyに混ぜない。
# =============================================================================
def _crop_1d(arr, center, hist, fut, fill=0.0):
    """center を基準に [-hist, +fut) を切り出し、足りない端は fill でパディング。mask も返す。"""
    n = len(arr)
    i0, i1 = center - hist, center + fut
    lo, hi = max(i0, 0), min(i1, n)
    pad_l, pad_r = max(0, -i0), max(0, i1 - n)
    seg = np.pad(arr[lo:hi].astype(float), (pad_l, pad_r), constant_values=fill)
    mask = np.pad(np.ones(hi - lo), (pad_l, pad_r))
    return seg, mask


def _block_mean(x, n_cols, block):
    """先頭から block 個ずつ平均して n_cols 列に。足りなければ端値パディング、余れば切り捨て。"""
    need = n_cols * block
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)), mode="edge") if len(x) else np.zeros(need)
    x = x[:need]
    cols = x.reshape(n_cols, block).mean(axis=1)
    return cols


def load_ctx(case: str, split_dir: Path):
    """1 well -> 特徴量ビルダー共通の ctx dict。失敗時は None。"""
    t = pd.read_csv(split_dir / f"{case}__typewell.csv")
    h = pd.read_csv(split_dir / f"{case}__horizontal_well.csv")

    # --- 型井: TVT 昇順 -> 0.5ft グリッド -> PS 中心クロップ ---
    t = t.dropna(subset=["TVT", "GR"]).sort_values("TVT")
    if len(t) < 4:
        return None
    t_tvt_raw, t_gr_raw = t["TVT"].to_numpy(), t["GR"].to_numpy()
    grid = np.arange(t_tvt_raw.min(), t_tvt_raw.max(), T_GRID_STEP)
    if len(grid) < 4:
        return None
    t_gr_grid = np.interp(grid, t_tvt_raw, t_gr_raw)

    # --- 水平: GR 平滑, PS 分割 ---
    tvt_in = h["TVT_input"].to_numpy()
    tvt_true = h["TVT"].to_numpy()
    known_mask = ~np.isnan(tvt_in)
    if known_mask.sum() < 2 or known_mask.all():
        return None
    ps = int(np.flatnonzero(known_mask)[-1])           # 最後の既知行 = PS点
    last_known_tvt = float(tvt_in[ps])

    gr = pd.Series(h["GR"].to_numpy()).interpolate().bfill().ffill().to_numpy()
    if len(gr) > SAVGOL_WIN:
        gr = savgol_filter(gr, SAVGOL_WIN, 2)
    z = h["Z"].to_numpy(); x = h["X"].to_numpy(); y = h["Y"].to_numpy()
    md = h["MD"].to_numpy()

    # 型井クロップ: last_known に最も近いグリッド点を中心に
    center = int(np.abs(grid - last_known_tvt).argmin())
    t_gr_c, t_mask = _crop_1d(t_gr_grid, center + 1, T_H, T_F)
    t_tvt_c, _ = _crop_1d(grid, center + 1, T_H, T_F, fill=last_known_tvt)

    # 水平 history(PS手前)側: 後ろ H_H 列ぶんの既知を使う
    k_gr, k_z = gr[: ps + 1], z[: ps + 1]
    k_tvt = tvt_in[: ps + 1]
    k_gr_cols = _block_mean(k_gr[::-1], H_H, H_S)[::-1]      # PS に近い側を末尾列に
    k_tvt_cols = _block_mean(k_tvt[::-1], H_H, H_S)[::-1]
    k_z_cols = _block_mean(k_z[::-1], H_H, H_S)[::-1]

    # 水平 future(PS先 = 評価対象)側
    f_gr, f_z, f_x, f_y, f_md = gr[ps + 1:], z[ps + 1:], x[ps + 1:], y[ps + 1:], md[ps + 1:]
    f_tvt_true = tvt_true[ps + 1:]
    n_future = len(f_gr)
    f_gr_cols = _block_mean(f_gr, H_F, H_S)
    f_z_cols = _block_mean(f_z, H_F, H_S)
    f_x_cols = _block_mean(f_x, H_F, H_S)
    f_y_cols = _block_mean(f_y, H_F, H_S)
    f_md_cols = _block_mean(f_md, H_F, H_S)
    # future 列の真TVT(train の SDF ターゲット用)。NaN は last_known で埋める。
    f_tvt_cols = _block_mean(np.nan_to_num(f_tvt_true, nan=last_known_tvt), H_F, H_S)

    h_gr = np.concatenate([k_gr_cols, f_gr_cols])
    h_tvt = np.concatenate([k_tvt_cols, f_tvt_cols])
    h_z = np.concatenate([k_z_cols, f_z_cols])           # history側Z + future側Z
    # 列マスク: 実データのある列だけ 1(future は実 future 行が尽きたら 0)
    n_f_valid = int(min(H_F, np.ceil(n_future / H_S)))
    h_mask = np.zeros(H); h_mask[:H_H] = 1.0; h_mask[H_H:H_H + n_f_valid] = 1.0

    # SDF ターゲット(train の loss 用): (h_tvt - t_tvt)/40
    sdf = np.clip((h_tvt[None, :] - t_tvt_c[:, None]) / SDF_SCALE, -3, 3).astype(np.float32)

    # history チャネル(PS手前のみ): 既知 TVT に最も近い型井行を 1 に
    history = np.zeros((T, H), dtype=np.float32)
    for c in range(H_H):
        if h_mask[c] == 0:
            continue
        r = int(np.abs(t_tvt_c - h_tvt[c]).argmin())
        if t_mask[r]:
            history[max(0, r - 2): r + 3, c] = 1.0

    # 評価用: 各 future 1ft 行 -> どの future 列か(行position // H_S)
    eval_rows = np.flatnonzero(np.isnan(tvt_in))     # 評価ゾーン = TVT_input NaN
    eval_true = tvt_true[eval_rows]                  # 真TVT(scoring専用)
    eval_pos = eval_rows - (ps + 1)                  # future segment 内の位置
    eval_col = eval_pos // H_S                        # 対応する future 列 index

    return dict(
        case=case, t_gr=t_gr_c, t_tvt=t_tvt_c, t_mask=t_mask,
        h_gr=h_gr, h_z=h_z, h_mask=h_mask,
        f_x=np.concatenate([np.zeros(H_H), f_x_cols]),
        f_y=np.concatenate([np.zeros(H_H), f_y_cols]),
        f_md=np.concatenate([np.zeros(H_H), f_md_cols]),
        history_curve=history, center_row=int(np.abs(t_tvt_c - last_known_tvt).argmin()),
        sdf=sdf, last_known_tvt=last_known_tvt,
        eval_true=eval_true.astype(np.float32), eval_col=eval_col.astype(np.int64),
    )


# =============================================================================
# 特徴量レジストリ:  name -> (ctx) -> (T,H) float32
#   ここに関数を足すだけで新しいチャネルを試せる。返り値は (T,H)。
#   スケールは build_panel 側で各チャネルごとに valid 領域で標準化するので、
#   生の物理量をそのまま返してよい(GRなら ~100, dGRなら ~0 等で気にしなくてよい)。
# =============================================================================
def _bcast_t(v):  # 型井軸(T,) を横展開
    return np.repeat(np.asarray(v, np.float32)[:, None], H, axis=1)


def _bcast_h(v):  # 水平軸(H,) を縦展開
    return np.repeat(np.asarray(v, np.float32)[None, :], T, axis=0)


FEATURE_REGISTRY = {
    # --- 最小骨格(exp042 デモ相当) ---
    "t_gr":     lambda c: _bcast_t(c["t_gr"]),                                   # 型井GR(横縞)
    "h_gr":     lambda c: _bcast_h(c["h_gr"]),                                   # 水平GR(縦縞)
    "history":  lambda c: c["history_curve"].astype(np.float32),                # 既知トラジェクトリ
    # --- 明示的な相関/差分 ---
    "gr_diff":  lambda c: ((c["h_gr"][None, :] - c["t_gr"][:, None]) / SDF_SCALE).astype(np.float32),
    # --- 変化率(dGR) ---
    "t_dgr":    lambda c: _bcast_t(np.gradient(c["t_gr"])),
    "h_dgr":    lambda c: _bcast_h(np.gradient(c["h_gr"])),
    # --- マルチスケール GR(平滑) ---
    "t_gr_s":   lambda c: _bcast_t(savgol_filter(c["t_gr"], 11, 2) if len(c["t_gr"]) > 11 else c["t_gr"]),
    "h_gr_s":   lambda c: _bcast_h(savgol_filter(c["h_gr"], 11, 2) if len(c["h_gr"]) > 11 else c["h_gr"]),
    # --- 井内幾何(水平軸) ---
    "h_z":      lambda c: _bcast_h(c["h_z"]),                                    # 深度Z
    "h_dz":     lambda c: _bcast_h(np.gradient(c["h_z"])),                       # dZ ~ dip 的
    "h_md":     lambda c: _bcast_h(c["f_md"]),                                   # 測長MD
    # --- 座標(CoordConv) ---
    "coord_t":  lambda c: _bcast_t(np.linspace(-1, 1, T)),
    "coord_h":  lambda c: _bcast_h(np.linspace(-1, 1, H)),
}


def build_panel(ctx, feature_names):
    """ctx と特徴量名リストから (C,T,H) 入力テンソル(標準化済)を作る。"""
    chans = []
    valid2d = (ctx["t_mask"][:, None] * ctx["h_mask"][None, :]).astype(bool)
    for name in feature_names:
        if name not in FEATURE_REGISTRY:
            raise KeyError(f"未知の特徴量 '{name}'. --list-features で確認")
        ch = np.asarray(FEATURE_REGISTRY[name](ctx), np.float32)
        assert ch.shape == (T, H), f"{name}: shape {ch.shape} != {(T, H)}"
        # valid 領域で標準化(history のような疎チャネルは標準化しない)
        if name != "history":
            v = ch[valid2d]
            mu, sd = float(v.mean()), float(v.std()) + 1e-6
            ch = (ch - mu) / sd
        ch = ch * valid2d  # 無効領域は 0
        chans.append(ch)
    return np.stack(chans, 0).astype(np.float32)


# =============================================================================
# 小モデル: 3レベルの小型UNet (~数万パラメータ)
# =============================================================================
class SmallSDFNet(nn.Module):
    def __init__(self, in_ch, w=16):
        super().__init__()

        def cbr(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))

        self.e1 = cbr(in_ch, w)
        self.e2 = cbr(w, 2 * w)
        self.e3 = cbr(2 * w, 4 * w)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d2 = cbr(4 * w + 2 * w, 2 * w)
        self.d1 = cbr(2 * w + w, w)
        self.head = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        u2 = self.d2(torch.cat([self.up(x3), x2], 1))
        u1 = self.d1(torch.cat([self.up(u2), x1], 1))
        return torch.tanh(self.head(u1)) * 3.0


def masked_mse(pred, target, mask):
    se = F.mse_loss(pred, target, reduction="none")
    return (se * mask).sum() / mask.sum().clamp(min=1.0)


# =============================================================================
# デコード: SDF 場 -> 各 future 列の予測TVT
# =============================================================================
def decode(sdf, ctx, mode="anchored", trans_pen=0.1):
    """sdf: (T,H) numpy. future 列(H_H..H)の予測TVT(長さ H_F)を返す。"""
    cost = np.abs(sdf)                                   # |SDF| を谷コストに
    tvalid = ctx["t_mask"].astype(bool)
    t_tvt = ctx["t_tvt"]
    big = 1e9
    cost = np.where(tvalid[:, None], cost, big)
    fcost = cost[:, H_H:]                                 # future 列のみ (T, H_F)
    if mode == "argmin":
        rows = fcost.argmin(0)
        return t_tvt[rows]
    # anchored 貪欲Viterbi: PS層から開始、縦移動に trans_pen ペナルティ
    rows_idx = np.arange(T)
    prev = ctx["center_row"]
    out = np.empty(H_F, np.int64)
    for c in range(H_F):
        total = fcost[:, c] + trans_pen * np.abs(rows_idx - prev)
        i = int(total.argmin())
        out[c] = i
        prev = i
    return t_tvt[out]


def eval_well(sdf, ctx, mode="anchored"):
    """held-out 1 well の (per-1ft pred, true, persistence) を返す。"""
    fut_tvt = decode(sdf, ctx, mode=mode)                 # (H_F,) 列ごと予測TVT
    cols = ctx["eval_col"]
    inside = (cols >= 0) & (cols < H_F)                   # 窓外/PS前内部NaN は除外
    pred = np.full(len(cols), ctx["last_known_tvt"], np.float32)  # それ以外は persistence fallback
    pred[inside] = fut_tvt[cols[inside]]
    pers = np.full(len(cols), ctx["last_known_tvt"], np.float32)
    return pred, ctx["eval_true"], pers


# =============================================================================
# データセット
# =============================================================================
class PanelDS(torch.utils.data.Dataset):
    def __init__(self, ctxs, feature_names):
        self.ctxs, self.fn = ctxs, feature_names

    def __len__(self):
        return len(self.ctxs)

    def __getitem__(self, i):
        c = self.ctxs[i]
        x = build_panel(c, self.fn)
        return (torch.from_numpy(x), torch.from_numpy(c["sdf"]),
                torch.from_numpy(c["t_mask"].astype(np.float32)),
                torch.from_numpy(c["h_mask"].astype(np.float32)))


def collate(batch):
    xs, sdfs, tms, hms = zip(*batch)
    return (torch.stack(xs), torch.stack(sdfs), torch.stack(tms), torch.stack(hms))


# =============================================================================
# メイン
# =============================================================================
def pooled_rmse(preds, trues):
    p, t = np.concatenate(preds), np.concatenate(trues)
    ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    ap = argparse.ArgumentParser(description="exp077 最小CNN-SDF 特徴量試行ハーネス")
    ap.add_argument("--features", nargs="+", default=["t_gr", "h_gr", "history"],
                    help="使う入力チャネル名(--list-features で一覧)")
    ap.add_argument("--n-wells", type=int, default=150, help="使う井数(サブセット, full=773)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=16, help="小モデル幅")
    ap.add_argument("--val-frac", type=float, default=0.25, help="held-out 群の割合(group単位)")
    ap.add_argument("--decode", choices=["anchored", "argmin"], default="anchored")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--list-features", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="極小設定で配管確認")
    ap.add_argument("--fig", action="store_true", help="held-out 予測図を PNG 出力")
    args = ap.parse_args()

    if args.list_features:
        print("使える特徴量チャネル:")
        for k in FEATURE_REGISTRY:
            print(f"  - {k}")
        return

    if args.smoke:
        args.n_wells, args.epochs = 12, 1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device or ("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    # --- 井 + leak-free 群 ---
    split_dir = INPUT / "train"
    cases = sorted(p.name.split("__")[0] for p in split_dir.glob("*__horizontal_well.csv"))
    if GROUPS_CSV and Path(GROUPS_CSV).exists():
        g = pd.read_csv(GROUPS_CSV)
        case2grp = dict(zip(g["case"], g["typewell_group"]))
        leak_free = True
    else:
        print("[WARN] typewell_groups.csv 不在 -> well単位split(型井リークの恐れ・概算がさらに楽観化)")
        case2grp = {c: i for i, c in enumerate(cases)}
        leak_free = False

    rng = np.random.RandomState(args.seed)
    cases = list(rng.permutation(cases))[: args.n_wells]

    # 群単位で train / val 分割
    grps = sorted({case2grp.get(c, c) for c in cases})
    rng.shuffle(grps)
    n_val_g = max(1, int(len(grps) * args.val_frac))
    val_grps = set(grps[:n_val_g])
    train_cases = [c for c in cases if case2grp.get(c, c) not in val_grps]
    val_cases = [c for c in cases if case2grp.get(c, c) in val_grps]

    print(f"device={dev}  features={args.features}")
    print(f"wells={len(cases)} (train {len(train_cases)} / val {len(val_cases)}), "
          f"groups={len(grps)} (val {len(val_grps)}), leak_free={leak_free}")

    # --- 読み込み(ctx) ---
    t0 = time.time()
    train_ctx = [c for c in (load_ctx(w, split_dir) for w in train_cases) if c]
    val_ctx = [c for c in (load_ctx(w, split_dir) for w in val_cases) if c]
    print(f"loaded ctx: train {len(train_ctx)} / val {len(val_ctx)}  ({time.time()-t0:.1f}s)")
    if not train_ctx or not val_ctx:
        print("[ERR] ctx が空。井数を増やすか smoke で確認。")
        return

    # --- val の persistence アンカー(集計ハーネス健全性チェック) ---
    pers_p = [eval_well(c["sdf"] * 0, c, mode=args.decode)[2] for c in val_ctx]
    pers_t = [c["eval_true"] for c in val_ctx]
    pers_rmse = pooled_rmse(pers_p, pers_t)

    # --- モデル ---
    net = SmallSDFNet(len(args.features), w=args.width).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    dl = torch.utils.data.DataLoader(PanelDS(train_ctx, args.features),
                                     batch_size=args.batch, shuffle=True, collate_fn=collate)
    print(f"model params={n_par/1e3:.0f}K")

    # --- 学習 ---
    for ep in range(args.epochs):
        net.train()
        tot, nb = 0.0, 0
        for x, sdf, tm, hm in dl:
            x, sdf = x.to(dev), sdf.to(dev)[:, None]
            mask = (tm[:, :, None] * hm[:, None, :]).to(dev)[:, None]
            pred = net(x)
            loss = masked_mse(pred, sdf, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        # --- val 概算 RMSE ---
        net.eval()
        vp, vt = [], []
        with torch.no_grad():
            for c in val_ctx:
                x = torch.from_numpy(build_panel(c, args.features))[None].to(dev)
                sdf = net(x)[0, 0].cpu().numpy()
                p, t, _ = eval_well(sdf, c, mode=args.decode)
                vp.append(p); vt.append(t)
        v_rmse = pooled_rmse(vp, vt)
        print(f"ep{ep+1}/{args.epochs}  train_sdf_loss={tot/nb:.4f}  "
              f"val_pooled_RMSE={v_rmse:.3f}  (pers {pers_rmse:.3f}, Δ={v_rmse-pers_rmse:+.3f})")

    print("\n===== 概算 CV 結果(held-out, サブセット) =====")
    print(f"  features        : {args.features}")
    print(f"  model RMSE      : {v_rmse:.3f} ft")
    print(f"  persistence RMSE: {pers_rmse:.3f} ft  (Δ model-pers = {v_rmse-pers_rmse:+.3f})")
    print("  ※ サブセット概算。採否は 773フル(Kaggle)で。Δが負(=persistence改善)かを相対比較に使う。")

    # 結果を json 追記(特徴量比較ログ)
    log = OUT_DIR / "feature_sweep_log.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps(dict(features=args.features, n_wells=len(cases),
                                epochs=args.epochs, val_rmse=round(v_rmse, 3),
                                pers_rmse=round(pers_rmse, 3),
                                delta=round(v_rmse - pers_rmse, 3),
                                leak_free=leak_free, params_k=round(n_par / 1e3))) + "\n")
    print(f"  -> {log} に追記")

    if args.fig:
        make_fig(net, val_ctx, args, dev)


def make_fig(net, val_ctx, args, dev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    net.eval()
    n = min(6, len(val_ctx))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    with torch.no_grad():
        for k in range(n):
            c = val_ctx[k]
            x = torch.from_numpy(build_panel(c, args.features))[None].to(dev)
            sdf = net(x)[0, 0].cpu().numpy()
            fut = decode(sdf, c, mode=args.decode)
            ax = axes[k // 3][k % 3]
            cols = c["eval_col"]; inside = cols < H_F
            pred = np.full(len(cols), c["last_known_tvt"]); pred[inside] = fut[cols[inside]]
            ax.plot(c["eval_true"], label="true TVT", lw=1)
            ax.plot(pred, label="pred", lw=1)
            ax.axhline(c["last_known_tvt"], ls="--", c="gray", lw=0.8, label="persistence")
            r = np.sqrt(np.nanmean((pred - c["eval_true"]) ** 2))
            ax.set_title(f"{c['case']}  RMSE={r:.1f}"); ax.set_xlabel("eval 1ft行"); ax.set_ylabel("TVT")
            if k == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"exp077 概算 held-out 予測  features={args.features}")
    fig.tight_layout()
    out = OUT_DIR / "fig_val_preds.png"
    fig.savefig(out, dpi=110)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
