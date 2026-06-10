"""
exp042 — CNN-SDF 解説図の生成

EXPLAINER.md 用の図を out/ に PNG 出力する。1 well を読み込み、モデル推論まで
回して、以下を可視化:

  fig1_pipeline      : 1D GR(型井・水平) -> 2D 画像 3ch への展開
  fig2_gr_heatmap    : GR 差ヒートマップ(= GR の使われ方)+ 正解トラジェクトリ
  fig3_sdf_vs_gr     : 入力手がかり(GRヒートマップ) vs 学習ターゲット(SDF)
  fig4_inference     : 予測 SDF からトラジェクトリ復元(画像空間 & TVT[ft]空間)
  fig5_column_slice  : 1列の |SDF| プロファイルと argmin(層位推定の原理)

使い方: .venv/bin/python make_figures.py [sample_id]
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  日本語フォント

import cnn_sdf_core as C
from cnn_sdf_core import H_H
from run_inference import recover_trajectory_tvt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

SEISMIC = "seismic"


def masked(arr, tmask, hmask):
    """マスク外を nan にして表示用に。"""
    m = (tmask[:, None] * hmask[None, :]) > 0.5
    out = arr.copy().astype(float)
    out[~m] = np.nan
    return out


def compute(sample_id, device="cpu"):
    net, _ = C.load_net(device=device)
    s = C.load_one_sample(sample_id, 0, 48)
    batch = {
        "t_gr": torch.from_numpy(s["t_gr"][None]).float(),
        "h_gr": torch.from_numpy(s["h_gr"][None]).float(),
        "history": torch.from_numpy(s["history"][None, None]).float(),
        "sdf": torch.from_numpy(s["sdf"][None, None]).float(),
        "h_mask": torch.from_numpy(s["h_mask"][None]).float(),
        "t_mask": torch.from_numpy(s["t_mask"][None]).float(),
    }
    with torch.no_grad():
        out = net(batch)
    s["sdf_pred"] = out["sdf"][0, 0].float().numpy()
    s["sdf_loss"] = float(out["sdf_loss"])
    _, s["pred_tvt"] = recover_trajectory_tvt(s["sdf_pred"], s["_t_seg_tvt"], s["t_mask"])
    return s


# ---------------------------------------------------------------------
def fig1_pipeline(s):
    t_gr, h_gr = s["t_gr"], s["h_gr"]
    T, H = len(t_gr), len(h_gr)
    t_img = np.broadcast_to(t_gr[:, None], (T, H))   # 型井GR を横展開(ch1)
    h_img = np.broadcast_to(h_gr[None, :], (T, H))   # 水平GR を縦展開(ch2)
    hist = s["history"]

    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.4], hspace=0.35, wspace=0.3)

    # 1D 型井 GR(縦に深度)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t_gr, np.arange(T), color="tab:purple", lw=1)
    ax.invert_yaxis()
    ax.set_title("① 型井 GR(1D, 深度方向 T=256)")
    ax.set_xlabel("GR"); ax.set_ylabel("型井深度 index i")

    # 1D 水平 GR(横に位置)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(np.arange(H), h_gr, color="tab:green", lw=1)
    ax.axvline(H_H, color="k", ls="--", lw=1, label="PS")
    ax.set_title("② 水平坑井 GR(1D, 位置方向 H=768)")
    ax.set_xlabel("水平位置 index j"); ax.set_ylabel("GR"); ax.legend(loc="upper right")

    txt = fig.add_subplot(gs[0, 2]); txt.axis("off")
    txt.text(0.0, 0.5,
             "1D の 2 本のログを\n2D 画像 (T×H)=(256×768) に展開:\n\n"
             "・ch1 = 型井GR を横方向に複製\n   → 縦縞(列ごとに一定)\n"
             "・ch2 = 水平GR を縦方向に複製\n   → 横縞(行ごとに一定)\n"
             "・ch3 = history(既知トラジェクトリ)\n\n"
             "セル (i,j) は「型井深度 i ×\n水平位置 j」の組み合わせを表す",
             fontsize=11, va="center")

    for col, (img, name, cmap) in enumerate([
        (t_img, "ch1: 型井GR 横展開", "viridis"),
        (h_img, "ch2: 水平GR 縦展開", "viridis"),
        (hist, "ch3: history(既知軌跡)", "gray"),
    ]):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(img, aspect="auto", cmap=cmap)
        ax.set_title(name)
        ax.set_xlabel("水平位置 j (768)")
        if col == 0:
            ax.set_ylabel("型井深度 i (256)")
        if col == 2:
            ax.axvline(H_H, color="r", ls="--", lw=1)

    fig.suptitle(f"Fig1: 1D GR ログ → 2D 入力画像(3ch)への展開  [well {s['id'][0]}]",
                 fontsize=13)
    p = os.path.join(OUT, "fig1_pipeline.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------------
def fig2_gr_heatmap(s):
    heat = masked(s["heatmap"], s["t_mask"], s["h_mask"])
    label = s["label"]
    T, H = heat.shape

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5),
                             gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    im = ax.imshow(heat, aspect="auto", cmap=SEISMIC, vmin=-1.2, vmax=1.2)
    # 正解トラジェクトリ overlay
    ys, xs = np.where(label > 0.5)
    ax.scatter(xs, ys, s=2, color="lime", label="正解トラジェクトリ")
    ax.axvline(H_H, color="k", ls="--", lw=1, label="PS")
    ax.set_title("GR 差ヒートマップ  (h_gr[j] − t_gr[i]) / 40\n"
                 "白っぽい(≈0)= 水平GRと型井GRが一致する深度")
    ax.set_xlabel("水平位置 j"); ax.set_ylabel("型井深度 i")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.025, label="正規化 GR 差")

    # 1列の GR 差プロファイル
    jcol = H_H + (H - H_H) // 2
    ax2 = axes[1]
    prof = s["heatmap"][:, jcol]
    valid = s["t_mask"] > 0.5
    ax2.plot(np.where(valid, prof, np.nan), np.arange(T), color="tab:red")
    ax2.axvline(0, color="k", lw=0.8)
    # GTのこの列の層位
    gt_i = s["target"][jcol]
    ax2.axhline(gt_i, color="lime", ls="--", label=f"正解層位 i={gt_i}")
    ax2.invert_yaxis()
    ax2.set_title(f"列 j={jcol} の GR 差プロファイル")
    ax2.set_xlabel("GR 差 / 40"); ax2.set_ylabel("型井深度 i")
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle(f"Fig2: GR の使われ方 — 型井 vs 水平の GR 相関パネル  [well {s['id'][0]}]",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "fig2_gr_heatmap.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------------
def fig3_sdf_vs_gr(s):
    heat = masked(s["heatmap"], s["t_mask"], s["h_mask"])
    sdf_t = masked(s["sdf"], s["t_mask"], s["h_mask"])
    label = s["label"]
    ys, xs = np.where(label > 0.5)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    ax = axes[0]
    im = ax.imshow(heat, aspect="auto", cmap=SEISMIC, vmin=-1.2, vmax=1.2)
    ax.scatter(xs, ys, s=2, color="lime")
    ax.axvline(H_H, color="k", ls="--", lw=1)
    ax.set_title("入力の手がかり: GR 差ヒートマップ\n(曖昧・ノイズあり, 似た縞が複数)")
    ax.set_xlabel("水平位置 j"); ax.set_ylabel("型井深度 i")
    fig.colorbar(im, ax=ax, fraction=0.025)

    ax = axes[1]
    im = ax.imshow(sdf_t, aspect="auto", cmap=SEISMIC, vmin=-3, vmax=3)
    # SDF=0 等高線
    ax.contour(np.nan_to_num(sdf_t, nan=99), levels=[0], colors="k", linewidths=1.2)
    ax.scatter(xs, ys, s=2, color="lime")
    ax.axvline(H_H, color="k", ls="--", lw=1)
    ax.set_title("学習ターゲット: SDF (h_tvt[j] − t_tvt[i]) / 40\n"
                 "黒線=ゼロ等高線=求めたいトラジェクトリ")
    ax.set_xlabel("水平位置 j"); ax.set_ylabel("型井深度 i")
    fig.colorbar(im, ax=ax, fraction=0.025, label="符号付き距離(TVT/40)")

    fig.suptitle("Fig3: 入力(GR相関) → 出力(SDF) — CNN はこの写像を学習する",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "fig3_sdf_vs_gr.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------------
def fig4_inference(s):
    sdf_p = masked(s["sdf_pred"], s["t_mask"], s["h_mask"])
    label = s["label"]
    ys, xs = np.where(label > 0.5)
    T, H = s["sdf_pred"].shape

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    im = ax.imshow(sdf_p, aspect="auto", cmap=SEISMIC, vmin=-3, vmax=3)
    # 予測トラジェクトリ = argmin|SDF| per column
    valid = s["t_mask"] > 0.5
    big = np.where(valid[:, None], np.abs(s["sdf_pred"]), np.inf)
    ypred = big.argmin(0)
    col = np.arange(H)
    sel = s["h_mask"] > 0.5
    ax.plot(col[sel], ypred[sel], color="white", lw=1.5, label="予測(argmin|SDF|)")
    ax.scatter(xs, ys, s=2, color="lime", label="正解")
    ax.axvline(H_H, color="k", ls="--", lw=1, label="PS")
    ax.set_title(f"予測 SDF 場  (sdf_loss={s['sdf_loss']:.3f})")
    ax.set_xlabel("水平位置 j"); ax.set_ylabel("型井深度 i")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025)

    # TVT[ft] 空間で予測 vs 正解
    ax2 = axes[1]
    gt_tvt = s["_h_seg_tvt"]
    pred_tvt = s["pred_tvt"]
    sel = s["h_mask"] > 0.5
    ax2.plot(col[sel], gt_tvt[sel], color="lime", lw=1.5, label="正解 TVT")
    ax2.plot(col[sel], pred_tvt[sel], color="tab:red", lw=1.2, ls="--", label="予測 TVT")
    ax2.axvline(H_H, color="k", ls="--", lw=1, label="PS")
    ax2.axvspan(H_H, H, color="orange", alpha=0.08)
    # eval-zone RMSE(H_H は history にヒント混入のため除外し col>H_H で採点)
    ev = (s["h_mask"] > 0.5) & (col > H_H)
    rmse = float(np.sqrt(np.mean((pred_tvt[ev] - gt_tvt[ev]) ** 2)))
    ax2.set_title(f"TVT[ft] 空間: 予測 vs 正解\n評価ゾーン RMSE = {rmse:.2f} ft")
    ax2.set_xlabel("水平位置 j"); ax2.set_ylabel("TVT (ft)")
    ax2.invert_yaxis()
    ax2.legend(loc="best", fontsize=9)

    fig.suptitle(f"Fig4: 推論 — SDF 場 → argmin で層位復元 → TVT 予測  [well {s['id'][0]}]",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "fig4_inference.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------------
def fig5_column_slice(s):
    T, H = s["sdf_pred"].shape
    jcol = H_H + (H - H_H) // 2
    valid = s["t_mask"] > 0.5
    sdf_col = np.where(valid, s["sdf_pred"][:, jcol], np.nan)
    abs_col = np.abs(sdf_col)
    big = np.where(valid, np.abs(s["sdf_pred"][:, jcol]), np.inf)
    ipred = int(big.argmin())
    igt = int(s["target"][jcol])
    idx = np.arange(T)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(sdf_col, idx, color="tab:blue")
    ax.axvline(0, color="k", lw=0.8)
    ax.axhline(ipred, color="tab:red", ls="--", label=f"予測層位 argmin|SDF| i={ipred}")
    ax.axhline(igt, color="lime", ls="--", label=f"正解層位 i={igt}")
    ax.invert_yaxis()
    ax.set_title(f"列 j={jcol}: 符号付き SDF プロファイル\n正→負に変わるゼロ交差が層位")
    ax.set_xlabel("予測 SDF(符号付き)"); ax.set_ylabel("型井深度 i")
    ax.legend(loc="upper right", fontsize=9)

    ax2 = axes[1]
    ax2.plot(abs_col, idx, color="tab:orange")
    ax2.axhline(ipred, color="tab:red", ls="--", label=f"argmin |SDF| → i={ipred}")
    ax2.scatter([abs_col[ipred]], [ipred], color="tab:red", zorder=5)
    ax2.invert_yaxis()
    ax2.set_title("|SDF| プロファイル\nargmin がその列の予測層位")
    ax2.set_xlabel("|予測 SDF|"); ax2.set_ylabel("型井深度 i")
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle(f"Fig5: 層位復元の原理 — 各列で argmin|SDF| を取る  [well {s['id'][0]}]",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(OUT, "fig5_column_slice.png")
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("saved", p)


def main():
    sample_id = sys.argv[1] if len(sys.argv) > 1 else "fcfcc902"
    print("computing for", sample_id)
    s = compute(sample_id)
    fig1_pipeline(s)
    fig2_gr_heatmap(s)
    fig3_sdf_vs_gr(s)
    fig4_inference(s)
    fig5_column_slice(s)
    print("done.")


if __name__ == "__main__":
    main()
