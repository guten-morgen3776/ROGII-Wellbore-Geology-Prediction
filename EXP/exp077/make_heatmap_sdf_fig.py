"""
exp077 — GR差ヒートマップ と SDF場 の関係図
============================================

fig_argmin.png と同じ6坑井(seed=0, n_wells=150, val_frac=0.25 の held-out 先頭6本)について、
CNN-SDF の核(入力↔ターゲット↔予測 の関係)を可視化する。各坑井で3パネル:

  [1] GR差ヒートマップ  heatmap[i,j] = (h_gr[j] - t_gr[i]) / 40   ← モデルへの入力(の素)
        白(≈0) = 「水平位置 j の GR」と「型井深度 i の GR」が一致する候補。
        ★1列に複数の白い谷(縞)= GR の非識別性(エイリアス)。「どの谷が本物か」は GR だけでは決まらない。
  [2] ターゲット SDF    sdf[i,j] = (h_tvt[j] - t_tvt[i]) / 40, clip(±3)  ← 学習が目指す理想
        符号付き(青→赤)で 1列にゼロ交差が1本だけ = 真の軌道(緑線)。これが「学びたい関係」。
  [3] 予測 SDF (学習済 小モデル)                                  ← 実際にモデルが出すもの
        held-out では谷が滲み/多峰になり、argmin(橙破線)が彷徨う = fig_argmin.png が 38ft の理由。

緑線 = 真の軌道(ターゲットSDFのゼロ交差 = 各列 argmin_i|sdf_target|)。3パネル全てに重ねて関係を示す。

実行:  EXP/exp042/.venv/bin/python EXP/exp077/make_heatmap_sdf_fig.py
出力:  EXP/exp077/fig_heatmap_sdf.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_rmse as qr  # 同ディレクトリの本体から部品を再利用

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass


# fig_argmin.png と同一条件
SEED = 0
N_WELLS = 150
VAL_FRAC = 0.25
EPOCHS = 6
FEATURES = ["t_gr", "h_gr", "history"]
N_SHOW = 6


def reproduce_split():
    """quick_rmse.main と同一ロジックで train/val を再現。"""
    split_dir = qr.INPUT / "train"
    cases = sorted(p.name.split("__")[0] for p in split_dir.glob("*__horizontal_well.csv"))
    if qr.GROUPS_CSV and Path(qr.GROUPS_CSV).exists():
        g = pd.read_csv(qr.GROUPS_CSV)
        case2grp = dict(zip(g["case"], g["typewell_group"]))
    else:
        case2grp = {c: i for i, c in enumerate(cases)}
    rng = np.random.RandomState(SEED)
    cases = list(rng.permutation(cases))[:N_WELLS]
    grps = sorted({case2grp.get(c, c) for c in cases})
    rng.shuffle(grps)
    n_val_g = max(1, int(len(grps) * VAL_FRAC))
    val_grps = set(grps[:n_val_g])
    train_cases = [c for c in cases if case2grp.get(c, c) not in val_grps]
    val_cases = [c for c in cases if case2grp.get(c, c) in val_grps]
    return split_dir, train_cases, val_cases


def train_model(train_ctx, dev):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = qr.SmallSDFNet(len(FEATURES), w=16).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    dl = torch.utils.data.DataLoader(qr.PanelDS(train_ctx, FEATURES),
                                     batch_size=4, shuffle=True, collate_fn=qr.collate)
    for _ in range(EPOCHS):
        net.train()
        for x, sdf, tm, hm in dl:
            x, sdf = x.to(dev), sdf.to(dev)[:, None]
            mask = (tm[:, :, None] * hm[:, None, :]).to(dev)[:, None]
            loss = qr.masked_mse(net(x), sdf, mask)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def true_traj(ctx):
    """ターゲットSDFのゼロ交差(各列 argmin_i|sdf|, 有効型井行のみ) = 真の軌道行 index。"""
    sdf = ctx["sdf"]
    tvalid = ctx["t_mask"].astype(bool)
    cost = np.where(tvalid[:, None], np.abs(sdf), 1e9)
    rows = cost.argmin(0).astype(float)
    rows[ctx["h_mask"] == 0] = np.nan
    return rows


def pred_argmin_path(pred_sdf, ctx):
    tvalid = ctx["t_mask"].astype(bool)
    cost = np.where(tvalid[:, None], np.abs(pred_sdf), 1e9)
    rows = cost.argmin(0).astype(float)
    rows[ctx["h_mask"] == 0] = np.nan
    return rows


def panel(ax, img, ctx, title, cmap, vmin, vmax):
    """無効(パディング)領域を NaN にして imshow。"""
    valid = (ctx["t_mask"][:, None] * ctx["h_mask"][None, :]).astype(bool)
    m = np.where(valid, img, np.nan)
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", origin="upper")
    ax.axvline(qr.H_H, color="k", lw=0.6, ls=":")   # PS列(history|future 境界)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("水平列 j (PS手前=左)", fontsize=7)
    ax.set_ylabel("型井行 i (浅い→深い)", fontsize=7)
    ax.tick_params(labelsize=6)
    return im


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    split_dir, train_cases, val_cases = reproduce_split()

    train_ctx = [c for c in (qr.load_ctx(w, split_dir) for w in train_cases) if c]
    val_ctx = [c for c in (qr.load_ctx(w, split_dir) for w in val_cases) if c][:N_SHOW]
    print(f"device={dev}  val wells: {[c['case'] for c in val_ctx]}")

    net = train_model(train_ctx, dev)

    fig, axes = plt.subplots(N_SHOW, 3, figsize=(13.5, 3.0 * N_SHOW), constrained_layout=True)
    im_hm = im_sdf = None
    for r, ctx in enumerate(val_ctx):
        # [1] GR差ヒートマップ(入力の素)
        heatmap = (ctx["h_gr"][None, :] - ctx["t_gr"][:, None]) / qr.SDF_SCALE
        # [2] ターゲット SDF
        tgt = ctx["sdf"]
        # [3] 予測 SDF
        with torch.no_grad():
            x = torch.from_numpy(qr.build_panel(ctx, FEATURES))[None].to(dev)
            pred = net(x)[0, 0].cpu().numpy()

        traj = true_traj(ctx)
        ppath = pred_argmin_path(pred, ctx)
        cols = np.arange(qr.H)

        im_hm = panel(axes[r][0], heatmap, ctx, f"{ctx['case']}  [1] GR差ヒートマップ (入力)",
                      cmap="RdBu", vmin=-2, vmax=2)
        axes[r][0].plot(cols, traj, color="lime", lw=1.0)

        im_sdf = panel(axes[r][1], tgt, ctx, "[2] ターゲットSDF (理想・ゼロ交差=真軌道)",
                       cmap="seismic", vmin=-3, vmax=3)
        axes[r][1].plot(cols, traj, color="lime", lw=1.0, label="真軌道(SDF=0)")

        panel(axes[r][2], pred, ctx, "[3] 予測SDF (学習済小モデル)",
              cmap="seismic", vmin=-3, vmax=3)
        axes[r][2].plot(cols, traj, color="lime", lw=1.0, label="真軌道")
        axes[r][2].plot(cols, ppath, color="orange", lw=0.9, ls="--", label="予測argmin")
        if r == 0:
            axes[r][2].legend(fontsize=6, loc="upper right")

    # カラーバー(代表): constrained_layout が間隔を調整するので列幅は揃う
    fig.colorbar(im_hm, ax=axes[:, 0].ravel().tolist(), shrink=0.6, location="right",
                 label="(GR_h - GR_t)/40")
    fig.colorbar(im_sdf, ax=axes[:, 1:].ravel().tolist(), shrink=0.6, location="right",
                 label="SDF = (TVT_h - TVT_t)/40 [clip±3]")

    fig.suptitle(
        "exp077  GR差ヒートマップ ↔ SDF場 の関係(held-out 6坑井, fig_argmin.png と同一)\n"
        "入力[1]は1列に複数の白い谷=GRエイリアス → 理想[2]は1列にゼロ交差1本(緑=真軌道) → "
        "予測[3]はheld-outで谷が滲み argmin(橙)が彷徨う",
        fontsize=11)
    out = Path(__file__).resolve().parent / "fig_heatmap_sdf.png"
    fig.savefig(out, dpi=115)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
