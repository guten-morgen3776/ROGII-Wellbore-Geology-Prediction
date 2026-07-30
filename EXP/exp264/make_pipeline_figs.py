"""exp264 / 付録 — wody_wody CNN-SDF の解説用パイプライン図を生成する。

出力(解説書 wody_wody/rogii-japanese.md に埋め込む):
  wody_wody/fig_pipeline_overview.png … 概念図(データ→画像化→UNet→2ヘッド→復号)
  wody_wody/fig_pipeline_real.png     … 実データ1井が実際に流れる様子
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
OUT = REPO / "wody_wody"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
sys.path.insert(0, str(EXP_DIR / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break

C_DATA = "#3E6FB0"
C_IMG = "#2E8B6B"
C_MODEL = "#D2801E"
C_OUT = "#B0413E"
C_AUG = "#7A5AA8"


# ══════════════════════════════════════════════════════════════════════════
# 図1: 概念図
# ══════════════════════════════════════════════════════════════════════════
def box(ax, x, y, w, h, title, lines, color, fs_t=12.5, fs_b=10.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color, ec=color, alpha=0.13, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc="none", ec=color, lw=2.0))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top",
            fontsize=fs_t, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h - 0.115, "\n".join(lines), ha="center", va="top",
            fontsize=fs_b, color="#222", linespacing=1.55)


def arrow(ax, x0, y0, x1, y1, color="#555", lw=2.2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=18, lw=lw, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))


def fig_overview():
    fig, ax = plt.subplots(figsize=(19, 10.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.975, "wody_wody CNN-SDF (GeoSteerNet) — 処理パイプライン",
            ha="center", fontsize=19, fontweight="bold")
    ax.text(0.5, 0.938,
            "「GR のマッチング」を “(T×H) 画像上の経路探索” に変換して UNet で解く",
            ha="center", fontsize=12.5, color="#444")

    Y, H = 0.545, 0.335
    box(ax, 0.012, Y, 0.155, H, "① 入力データ",
        ["", "【Typewell(垂直参照井)】", "TVT, GR", "",
         "【水平井】", "MD, X, Y, Z, GR", "TVT_input(PS まで既知)"], C_DATA)

    box(ax, 0.187, Y, 0.20, H, "② 画像化(整列)",
        ["", "縦 T=272行 : typewell を", "  TVT 0.5ft 刻みに再サンプル",
         "  ★PS の TVT を行127に固定", "", "横 H=520列 : 水平井を 24点 bin",
         "  履歴93列 + 未来427列", "", "GR アフィン較正:", "  既知区間で typewell スケールへ"], C_IMG)

    box(ax, 0.407, Y, 0.175, H, "③ 12ch 画像",
        ["", "t_gr / h_gr (行・列に展開)", "gr_diff = t_gr − h_gr",
         "dz, dx, dy, dmd (PS 相対)", "sin/cos dip, sin/cos dir",
         "学習 GR 相関 (1D CNN の", "  cosine 類似度)", "", "→ (12, 272, 520)"], C_IMG)

    box(ax, 0.602, Y, 0.15, H, "④ モデル",
        ["", "UNetResNet (4段, SE付)", "      ↓", "ASPP (dilation 1/4/8/12)",
         "      ↓", "デコーダ 4段 (skip 結合)", "", "約 16.4M params",
         "5 fold で学習"], C_MODEL)

    box(ax, 0.772, Y, 0.216, H, "⑤ 出力 2ヘッド (272×520)",
        ["", "ch0: SDF", "  = clip((h_tvt − t_tvt)/40)",
         "  ★ゼロ交差 = その列の真の TVT", "",
         "ch1: 経路セグメンテーション", "  GT 経路を太さ3で描いた線"], C_OUT)

    for x0, x1 in ((0.167, 0.187), (0.387, 0.407), (0.582, 0.602), (0.752, 0.772)):
        arrow(ax, x0, Y + H / 2, x1, Y + H / 2)

    # 復号
    Y2, H2 = 0.135, 0.30
    box(ax, 0.30, Y2, 0.30, H2, "⑥ 復号 : SDF場 → 1本の TVT 経路",
        ["",
         "argmin : 列ごとに |SDF| 最小の行  (773CV 8.083)",
         "         列同士は独立",
         "",
         "Viterbi : cost = |SDF| − seg_prob + 0.10·|Δ行|",
         "         PS点を始点に固定し DP  (773CV 8.195)",
         "", "→ 行index を TVT[ft] に変換 → 1ft 解像度へ線形補間"], C_OUT, fs_b=10.8)

    box(ax, 0.635, Y2, 0.20, H2, "⑦ 提出",
        ["", "評価ゾーン(TVT_input が NaN)", "の行だけ書き出す", "",
         "id = {well}_{行index}", "tvt = 予測 TVT", "",
         "5 fold の SDF/seg を平均して", "から復号 (推論 約2分)"], C_OUT)

    arrow(ax, 0.88, Y, 0.88, Y2 + H2 + 0.005)
    ax.text(0.888, (Y + Y2 + H2) / 2 + 0.01, "5 fold 平均", fontsize=10, color="#555")
    arrow(ax, 0.635, Y2 + H2 / 2, 0.60, Y2 + H2 / 2, style="<|-")

    # 学習時のみの拡張
    box(ax, 0.012, 0.135, 0.265, H2, "★ 学習時のみのデータ拡張",
        ["",
         "GRNoise (主力) : 未来区間の GR を",
         "  「自井の理想GR + 他井のGR残差」に",
         "  差し替えた合成井を ×4 本追加",
         "     → CV 10.29 → 8.0",
         "",
         "PFE : 疑似 PS を履歴側へ移動 (p=0.75)",
         "H-flip 0.5 / savgol 窓ランダム / bin offset"], C_AUG, fs_b=10.4)

    arrow(ax, 0.175, 0.437, 0.255, Y - 0.005, color=C_AUG, ls="--", lw=2.0)
    ax.text(0.018, 0.462, "↑ 学習時だけ ②③ に作用(推論では一切使わない)", fontsize=10, color=C_AUG)

    ax.text(0.5, 0.055,
            "CV 分割: 井の(X,Y)を k-means(5) → StratifiedGroupKFold(層=地理クラスタ, group=typewell の GR ハッシュ)"
            "  ／  評価ゾーン = TVT_input が NaN の行",
            ha="center", fontsize=11, color="#333",
            bbox=dict(boxstyle="round,pad=0.5", fc="#F2F2F2", ec="#BBB"))

    plt.tight_layout()
    p = OUT / "fig_pipeline_overview.png"
    plt.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close()
    print("wrote", p)


# ══════════════════════════════════════════════════════════════════════════
# 図2: 実データ1井
# ══════════════════════════════════════════════════════════════════════════
def pick_well() -> tuple[str, int]:
    pw = pd.read_csv(EXP_DIR / "oof_per_well.csv")
    import json
    fold_of = json.loads((EXP_DIR / "folds.json").read_text())["fold_of"]
    cand = pw[(pw.rmse_argmin > 2.0) & (pw.rmse_argmin < 5.0)].copy()
    # 評価ゾーンで TVT がよく動く井(=図として面白い)を選ぶ
    rng = []
    for wid in cand.well_id:
        df = pd.read_csv(REPO / "input/train" / f"{wid}__horizontal_well.csv",
                         usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        rng.append(np.ptp(df["TVT"].values[m]))
    cand["tvt_range"] = rng
    w = cand.sort_values("tvt_range", ascending=False).iloc[0]
    return str(w.well_id), int(fold_of[str(w.well_id)])


def fig_real():
    from config.cnn_sdf_config import Config
    from src.dataset import WellboreSDFDataset, build_input_image, get_input_channel_names
    from src.model import GeoSteerNet
    sys.path.insert(0, str(EXP_DIR))
    from run_oof import decode_to_original

    wid, fold = pick_well()
    print(f"well={wid} fold={fold}")
    wf = REPO / "input/train" / f"{wid}__horizontal_well.csv"
    df = pd.read_csv(wf)
    sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
    batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in sample.items()}

    dev = "cpu"
    model = GeoSteerNet().to(dev)
    model.output_type = ["inference"]
    model.load_state_dict(torch.load(
        REPO / f"wody_wody/kaggle_infer_v3.1/weights/fold_{fold}_best.pth",
        map_location=dev, weights_only=True))
    model.eval()
    with torch.no_grad():
        out = model(batch)
        img, _ = build_input_image(batch, dev)
        # 学習 GR 相関は forward の中で足される 12ch 目なので、同じ手順で再現する
        corr = model.correlation(
            batch["t_feat"][:, 0:1], batch["h_gr_prebin"][:, None],
            batch["t_mask"], batch["h_mask"],
            h_lengths=batch["h_prebin_len"], h_split_ps=batch["h_prebin_ps"],
            h_offsets=batch["h_prebin_offset"], h_use_mean=batch["h_prebin_use_mean"],
            h_flipped=batch["h_prebin_flipped"],
        )[0].numpy()
    sdf = out["sdf"][0, 0].numpy()
    seg = out["seg"][0, 0].numpy()
    names = get_input_channel_names()
    ch = {n: img[0, i].numpy() for i, n in enumerate(names)}
    assert img.shape[1] == len(names), (img.shape, len(names))

    o_len = len(df)
    pred = decode_to_original(sample, sdf, seg, o_len, "argmin")
    tvt = df["TVT"].values
    m = df["TVT_input"].isna().values
    rmse = float(np.sqrt(np.mean((pred[m] - tvt[m]) ** 2)))

    t_gr = sample["t_feat"][0].numpy()
    h_gr = sample["h_feat"][0].numpy()
    h_mask = sample["h_mask"].numpy()
    H_H, T_H, H_S = Config.H_H, Config.T_H, int(sample["h_s"])
    h_ps = int(sample["h_ps"])
    md = df["MD"].values
    gt_row = sample["matched_idx"].numpy()
    pred_row = np.argmin(np.abs(sdf), axis=0)

    # 列 index → 元 index → MD [ft]  (map_h_to_original と同じ bin 中心)
    k = np.arange(len(h_gr), dtype=float)
    orig_idx = np.where(k < H_H,
                        h_ps - (H_H - 1 - k) * H_S - (H_S - 1) / 2.0,
                        h_ps + 1.0 + (k - H_H) * H_S + (H_S - 1) / 2.0)
    # ★MD は 1ft 等間隔なので線形写像にする(np.interp だと井の終端で飽和し
    #   imshow の extent(線形前提)と食い違う)
    step_md = float(np.median(np.diff(md)))
    col_md = md[0] + orig_idx * step_md
    valid = np.flatnonzero(h_mask > 0)
    c0, c1 = int(valid[0]), int(valid[-1])          # padding 列を捨てる
    xl, xr = col_md[c0], col_md[c1]
    ext = [col_md[0], col_md[-1], (0 - (T_H - 1)) * 0.5, (sdf.shape[0] - 1 - (T_H - 1)) * 0.5]
    ps_md = md[int(np.flatnonzero(~m)[-1])]
    ps_tvt = float(df["TVT_input"].dropna().iloc[-1])

    def to_ft(rows):                                 # 行 index → PS からの TVT オフセット [ft]
        return (np.asarray(rows) - (T_H - 1)) * 0.5

    fig = plt.figure(figsize=(19.5, 15.4))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[1, 15],
                  height_ratios=[1.0, 1.9, 1.9, 1.9, 1.5], hspace=0.30, wspace=0.025)
    fig.suptitle(f"実データ 1 井が実際にパイプラインを流れる様子   well={wid} "
                 f"(fold {fold} の OOF, argmin 復号 RMSE={rmse:.2f} ft)",
                 fontsize=17, fontweight="bold", y=0.982)

    def deco(a, first=False):
        a.axvline(ps_md, color="lime", lw=2.2, label="PS(既知/評価ゾーンの境)" if first else None)
        a.set_xlim(xl, xr)

    # ── 縦軸入力: typewell GR ────────────────────────────────────────────
    ax_t = fig.add_subplot(gs[1, 0])   # gr_diff 行と y 軸を厳密に揃える
    ax_t.plot(t_gr, to_ft(np.arange(len(t_gr))), color=C_DATA, lw=0.9)
    ax_t.set_ylim(ext[2], ext[3]); ax_t.invert_xaxis()
    ax_t.axhline(0, color="orange", lw=1.8)
    ax_t.text(ax_t.get_xlim()[0], 1.5, " PS の TVT", fontsize=9, color="darkorange")
    ax_t.set_ylabel("縦軸 T : PS からの TVT オフセット [ft]\n(1行=0.5ft, 全272行)", fontsize=10.5)
    ax_t.set_xlabel("typewell GR", fontsize=10)
    ax_t.set_title("① 縦軸入力: typewell GR\n(右の各図と y 軸が共通)", fontsize=10.5, fontweight="bold", color=C_DATA)
    ax_t.tick_params(labelsize=8); ax_t.grid(alpha=0.3)

    # ── 横軸入力: 水平井 GR ─────────────────────────────────────────────
    ax_h = fig.add_subplot(gs[0, 1])
    ax_h.plot(col_md, h_gr, color=C_DATA, lw=1.0)
    deco(ax_h, True)
    ax_h.set_title("① 横軸入力: 水平井 GR(アフィン較正して typewell スケールに載せ、24点=24ft ごとに bin) "
                   "— これを上の typewell GR と突き合わせるのが問題の本質",
                   fontsize=12.5, fontweight="bold", color=C_DATA)
    ax_h.set_ylabel("h_gr", fontsize=10); ax_h.legend(loc="upper right", fontsize=9)
    ax_h.grid(alpha=0.3); ax_h.tick_params(labelbottom=False, labelsize=9)

    # ── gr_diff ────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 1])
    g = ch["gr_diff"]
    v = np.nanpercentile(np.abs(g), 99)
    ax1.imshow(g, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
               interpolation="nearest", extent=ext)
    deco(ax1)
    ax1.plot(col_md, to_ft(gt_row), color="k", lw=1.4, ls="--", label="真の TVT 経路")
    ax1.set_title("③ 入力チャネルの例: gr_diff = t_gr − h_gr   "
                  "白い筋 = GR が一致する行。だが 1 列に何本も出る(偽の谷)ので一意に決まらない",
                  fontsize=12.5, fontweight="bold", color=C_IMG)
    ax1.legend(loc="upper right", fontsize=9); ax1.tick_params(labelbottom=False, labelsize=9)

    # ── 学習 GR 相関 ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[2, 1])
    ax2.imshow(corr, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
               interpolation="nearest", extent=ext)
    deco(ax2)
    ax2.plot(col_md, to_ft(gt_row), color="k", lw=1.4, ls="--", label="真の TVT 経路")
    ax2.set_title("③ 学習 GR 相関チャネル: 1D dilated CNN の記述子どうしの cosine 類似度   "
                  "点ではなく“局所波形”で照合するので gr_diff の偽の谷を抑えられる",
                  fontsize=12.5, fontweight="bold", color=C_IMG)
    ax2.legend(loc="upper right", fontsize=9); ax2.tick_params(labelbottom=False, labelsize=9)

    # ── 予測 SDF + 経路 ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[3, 1])
    im = ax3.imshow(sdf, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-2, vmax=2,
                    interpolation="nearest", extent=ext)
    deco(ax3)
    ax3.plot(col_md, to_ft(gt_row), color="k", lw=1.7, ls="--", label="真の TVT 経路")
    ax3.plot(col_md[H_H:], to_ft(pred_row[H_H:]), color="lime", lw=2.0, label="argmin 復号(予測)")
    ax3.set_title("⑤⑥ モデル出力の SDF 場 と そこから取り出した経路   "
                  "青→赤 が切り替わる“ゼロ交差”がモデルの答え(白い帯)",
                  fontsize=12.5, fontweight="bold", color=C_OUT)
    ax3.legend(loc="upper right", fontsize=9); ax3.tick_params(labelbottom=False, labelsize=9)
    cax = fig.add_axes([0.925, 0.30, 0.008, 0.13])
    plt.colorbar(im, cax=cax).set_label("SDF = clip((h_tvt − t_tvt)/40)", fontsize=9)

    # ── 最終出力 ───────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[4, 1])
    ax4.plot(md[~m], tvt[~m] - ps_tvt, color=C_DATA, lw=2.4, alpha=0.65, label="既知 TVT_input")
    ax4.plot(md[m], tvt[m] - ps_tvt, color="k", lw=1.8, ls="--", label="真の TVT")
    ax4.plot(md[m], pred[m] - ps_tvt, color=C_OUT, lw=1.8, label="予測 TVT(提出する部分)")
    deco(ax4)
    ax4.set_ylim(ext[2], ext[3])
    ax4.set_xlabel("横軸 H : MD [ft]   (1列 = 24 ft, 全520列 = 履歴93 + 未来427)", fontsize=12)
    ax4.set_ylabel("PS からの\nTVT オフセット [ft]", fontsize=10)
    ax4.set_title("⑦ 行 index を TVT に戻し 1ft 解像度へ線形補間した最終予測 "
                  f"(この井の評価ゾーン RMSE = {rmse:.2f} ft)",
                  fontsize=12.5, fontweight="bold", color=C_OUT)
    ax4.legend(loc="upper right", fontsize=9, ncol=3); ax4.grid(alpha=0.3); ax4.tick_params(labelsize=9)

    for r in (0, 2, 3, 4):
        fig.add_subplot(gs[r, 0]).axis("off")

    plt.savefig(OUT / "fig_pipeline_real.png", dpi=125, bbox_inches="tight", facecolor="white")
    plt.close()
    print("wrote", OUT / "fig_pipeline_real.png", f"(well {wid}, RMSE {rmse:.2f})")
    return wid, rmse


if __name__ == "__main__":
    fig_overview()
    fig_real()
