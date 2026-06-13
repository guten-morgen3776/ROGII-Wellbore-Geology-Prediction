"""Generate explainer figures for the exp049 v1b bi-encoder model & inputs."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp049_v1b_cv as M
REPO = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
M.DATA_DIR = f"{REPO}/input"
OUT = HERE


# ════════════════════════════════════════════════════════════════════════
def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#3a6ea5", fs=9, lw=1.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, color=tc)


def arrow(ax, x0, y0, x1, y1, text="", color="#444", fs=8, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.6, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.012, text, ha="center", va="bottom",
                fontsize=fs, color=color, style="italic")


# ════════════════════════════════════════════════════════════════════════
# Fig 1 — pipeline overview
# ════════════════════════════════════════════════════════════════════════
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("exp049 v1b — bi-encoder パイプライン全体（入力＝GR 2本のみ・X,Y,Z/地層列は不使用）",
                 fontsize=13, weight="bold")

    # inputs
    box(ax, 0.01, 0.70, 0.16, 0.16,
        "型井 CSV\n(TVT, GR, Geology)", fc="#fbf0e6", ec="#c97a30")
    box(ax, 0.01, 0.14, 0.16, 0.16,
        "水平坑井 CSV\n(MD,X,Y,Z,GR,TVT_input)", fc="#fbf0e6", ec="#c97a30")

    # preprocessing
    box(ax, 0.205, 0.70, 0.165, 0.16,
        "型井リサンプル\n0.5ft/行・PS層±64ft\n→ t_gr  (T=256,)", ec="#3a6ea5")
    box(ax, 0.205, 0.14, 0.165, 0.16,
        "水平 12ft/列 平均\n履歴64列+評価704列\n→ h_gr  (H=768,)", ec="#3a6ea5")

    # encoders
    box(ax, 0.41, 0.70, 0.15, 0.16, "型井枝 f\n1D dilated-conv\n→ f(i) (64次元)", fc="#e7f3ea", ec="#3a9c54")
    box(ax, 0.41, 0.14, 0.15, 0.16, "水平枝 g\n1D dilated-conv\n→ g(j) (64次元)", fc="#e7f3ea", ec="#3a9c54")
    ax.text(0.485, 0.66, "★重み別・相手軸を一切見ない（分解＝factorization）",
            ha="center", va="top", fontsize=8.5, color="#3a9c54")

    # cost volume
    box(ax, 0.60, 0.42, 0.165, 0.18,
        "コストボリューム\nC(i,j) = − f(i)・g(j) / τ\n(T×H, 谷が複数立つ)", fc="#f3e9f5", ec="#8a4fa0")

    # loss + decode
    box(ax, 0.805, 0.70, 0.18, 0.16,
        "学習: 列 InfoNCE\n教師=matched_idx\n(σ=2 soft label)", fc="#fdeef0", ec="#c0506a")
    box(ax, 0.805, 0.40, 0.18, 0.17,
        "推論: anchored Viterbi\nPS層に錨・連続性\n→ 型井行 path(H,)", fc="#eaf0fb", ec="#3a6ea5")
    box(ax, 0.805, 0.12, 0.18, 0.15,
        "per-1ft 写像\n→ 評価ゾーン TVT 予測", fc="#eef7ef", ec="#3a9c54")

    arrow(ax, 0.17, 0.78, 0.205, 0.78)
    arrow(ax, 0.17, 0.22, 0.205, 0.22)
    arrow(ax, 0.37, 0.78, 0.41, 0.78)
    arrow(ax, 0.37, 0.22, 0.41, 0.22)
    arrow(ax, 0.56, 0.76, 0.60, 0.58, color="#3a9c54")     # f -> cost
    arrow(ax, 0.56, 0.24, 0.60, 0.46, color="#3a9c54")     # g -> cost
    arrow(ax, 0.69, 0.60, 0.80, 0.74, color="#c0506a")     # cost -> loss (train)
    arrow(ax, 0.69, 0.50, 0.805, 0.48, color="#3a6ea5")    # cost -> viterbi
    arrow(ax, 0.895, 0.40, 0.895, 0.27, color="#3a9c54")   # viterbi -> per-1ft

    ax.text(0.895, 0.885, "訓練のみ（推論には不使用）", ha="center", fontsize=8, color="#c0506a")
    ax.text(0.5, 0.025,
            "leak-free: 推論は GR 2本 → cost → PS錨 Viterbi のみ。評価ゾーンの真TVTは一切入力に入らない。",
            ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    p = os.path.join(OUT, "explainer_pipeline.png")
    fig.savefig(p, dpi=135, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


# ════════════════════════════════════════════════════════════════════════
# Fig 2 — bi-encoder architecture detail
# ════════════════════════════════════════════════════════════════════════
def fig_biencoder():
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("bi-encoder アーキテクチャ詳細（Branch1D ×2・cosine コスト・列 InfoNCE）",
                 fontsize=13, weight="bold")

    # Branch1D internal (shared structure)
    ax.text(0.20, 0.95, "Branch1D（型井枝 f / 水平枝 g で同形・重みは別）",
            ha="center", fontsize=10, weight="bold", color="#3a9c54")
    stages = ["入力 GR\n(N,)\nz-正規化", "Conv1d\n1→96\nd=1", "Conv1d\n96→96\nd=2",
              "Conv1d\n96→96\nd=4", "Conv1d\n96→96\nd=8", "Conv1d\n96→64\nk=1",
              "L2正規化\n→ (N,64)"]
    x = 0.01
    for i, s in enumerate(stages):
        w = 0.085 if i else 0.075
        box(ax, x, 0.74, w, 0.15, s, fc="#e7f3ea", ec="#3a9c54", fs=7.5)
        if i:
            arrow(ax, x - 0.012, 0.815, x, 0.815, color="#3a9c54")
        x += w + 0.012
    ax.text(0.49, 0.70, "GELU 各層後 / 受容野 RF≈31（井内の局所GR形状を符号化, 相手軸は見ない）",
            ha="center", fontsize=8, color="#3a9c54")

    # factorization -> cost volume
    box(ax, 0.05, 0.40, 0.17, 0.14, "f : 型井GR → (T,64)", fc="#e7f3ea", ec="#3a9c54")
    box(ax, 0.05, 0.16, 0.17, 0.14, "g : 水平GR → (H,64)", fc="#e7f3ea", ec="#3a9c54")
    box(ax, 0.30, 0.27, 0.21, 0.18,
        "C(i,j) = − f(i)・g(j) / τ\nτ=0.1\n(外積構造・joint結合なし)", fc="#f3e9f5", ec="#8a4fa0", fs=9)
    arrow(ax, 0.22, 0.47, 0.30, 0.40, color="#8a4fa0")
    arrow(ax, 0.22, 0.23, 0.30, 0.32, color="#8a4fa0")

    # InfoNCE
    box(ax, 0.59, 0.40, 0.38, 0.16,
        "学習: 列ごと InfoNCE（影の回帰でなく競争を採点）\n"
        "各列 j: softmax_i(C(:,j)) と\nσ=2 ガウス soft label(matched_idx[j]) の CE", fc="#fdeef0", ec="#c0506a", fs=9)
    box(ax, 0.59, 0.15, 0.38, 0.18,
        "★factorization の帰結（README §0/§10 で実証）:\n"
        "GR がそっくりな i*,i' は f(i*)≈f(i') が構造的に必然\n"
        "→ tie を引き剥がせず エイリアスを保存\n"
        "（2D U-Net は joint で commit するが bi-encoder はしない）",
        fc="#fff8e6", ec="#c79a30", fs=8.5)
    arrow(ax, 0.51, 0.40, 0.59, 0.46, color="#c0506a")

    ax.text(0.5, 0.04, "総パラメータ ≈ 0.18M（型井/水平で重み共有しないが規模は小・学習速い）",
            ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    p = os.path.join(OUT, "explainer_biencoder.png")
    fig.savefig(p, dpi=135, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


# ════════════════════════════════════════════════════════════════════════
# Fig 3 — real-well inputs + correlation panel
# ════════════════════════════════════════════════════════════════════════
def fig_inputs(well="00bbac68"):
    step = 0.5
    c = M.WellCache(well, M.DATA_DIR, step)
    s = M.build_sample(c, offset=0)
    t_gr = s["t_gr"]; h_gr = s["h_gr"]
    t_tvt = s["t_seg_tvt"]; matched = s["matched_idx"]; mmask = s["matched_mask"] > 0.5
    anchor = int(s["anchor_t_idx"])
    t_valid = s["t_mask"] > 0.5; h_valid = s["h_mask"] > 0.5
    T = len(t_gr); H = len(h_gr)

    # GR-difference² panel (the raw factorized signal the bi-encoder refines)
    C = (h_gr[None, :] - t_gr[:, None]) ** 2
    C = np.where(t_valid[:, None], C, np.nan)
    disp = np.log1p(C)

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 4.2], height_ratios=[1, 4.2],
                          wspace=0.04, hspace=0.05)
    ax_t = fig.add_subplot(gs[1, 0])   # typewell GR (left, vertical)
    ax_h = fig.add_subplot(gs[0, 1])   # horizontal GR (top)
    ax_m = fig.add_subplot(gs[1, 1])   # panel (center)
    fig.add_subplot(gs[0, 0]).axis("off")

    rows = np.arange(T)
    ax_t.plot(t_gr, rows, color="#c97a30", lw=1.0)
    ax_t.axhline(anchor, color="cyan", lw=1.2, ls="--")
    ax_t.set_ylim(0, T); ax_t.invert_xaxis()
    ax_t.set_ylabel("型井 深度 i  (0.5ft/行, T=256)")
    ax_t.set_xlabel("型井 GR")
    ax_t.text(0.5, 1.01, "f の入力", transform=ax_t.transAxes, ha="center", color="#3a9c54", fontsize=9)

    cols = np.arange(H)
    ax_h.plot(cols, h_gr, color="#c97a30", lw=0.9)
    ax_h.axvline(M.H_H, color="cyan", lw=1.2, ls="--")
    ax_h.set_xlim(0, H); ax_h.set_xticklabels([])
    ax_h.set_ylabel("水平 GR")
    ax_h.text(0.5, 1.04, "g の入力（水平GR, 12ft/列）", transform=ax_h.transAxes, ha="center",
              color="#3a9c54", fontsize=9)
    ax_h.text(M.H_H + 6, ax_h.get_ylim()[1], "PS", color="cyan", fontsize=8, va="top")

    im = ax_m.imshow(disp, aspect="auto", origin="lower", cmap="viridis_r")
    ax_m.plot(cols[mmask], matched[mmask], "w-", lw=1.4, label="真の軌跡 (matched_idx 教師)")
    ax_m.plot([M.H_H - 1], [anchor], "co", ms=7, label="Viterbi 錨 (PS既知層)")
    ax_m.axvline(M.H_H, color="cyan", lw=1.0, ls="--")
    ax_m.set_xlim(0, H); ax_m.set_ylim(0, T)
    ax_m.set_xlabel("水平位置 j  (12ft/列, H=768：履歴64 + 評価704)")
    ax_m.set_yticklabels([])
    ax_m.legend(loc="upper right", fontsize=8.5)
    ax_m.text(0.015, 0.04, "明るい谷が複数＝GRエイリアス\n（bi-encoderはこれを保存）",
              transform=ax_m.transAxes, fontsize=8.5, color="white",
              bbox=dict(fc="black", alpha=0.35, pad=3))
    fig.suptitle(f"入力特徴と相関パネル（実井 {well}）— 生GR差² log(1+C)。学習bi-encoderはこの場を尖鋭化する",
                 fontsize=12.5, weight="bold")
    p = os.path.join(OUT, "explainer_inputs.png")
    fig.savefig(p, dpi=135, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


# ════════════════════════════════════════════════════════════════════════
# Fig 4 — InfoNCE (one column) + anchored Viterbi (continuity)
# ════════════════════════════════════════════════════════════════════════
def fig_loss_decode():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # (a) one-column InfoNCE
    ax = axes[0]
    T = 60
    rows = np.arange(T)
    true_i = 30
    # two aliased valleys (true + decoy) in the similarity
    sim = (np.exp(-((rows - true_i) ** 2) / (2 * 4 ** 2))
           + 0.85 * np.exp(-((rows - 12) ** 2) / (2 * 4 ** 2)))
    p = np.exp(sim / 0.1); p /= p.sum()
    q = np.exp(-((rows - true_i) ** 2) / (2 * 2 ** 2)); q /= q.sum()
    ax.bar(rows, p, width=0.9, color="#8a4fa0", alpha=0.55, label="model  softmax_i C(:,j)")
    ax.plot(rows, q, "r-", lw=2, label="教師 σ=2 ガウス soft label")
    ax.axvline(true_i, color="green", ls=":", lw=1.5, label="真の型井行 i* (matched_idx[j])")
    ax.annotate("そっくりな別層 i'（エイリアス）\n→ 質量が残る＝保存", xy=(12, p[12]),
                xytext=(2, 0.5 * max(p)), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#555"))
    ax.set_xlabel("型井行 i"); ax.set_ylabel("確率")
    ax.set_title("(a) 列ごと InfoNCE（1列 j の中の競争を採点）", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

    # (b) anchored Viterbi continuity
    ax = axes[1]
    Hc = 40
    cols = np.arange(Hc)
    true_path = 30 + 4 * np.sin(cols / 6.0)
    decoy_path = 12 + 3 * np.cos(cols / 5.0)
    ax.plot(cols, true_path, "g-", lw=2, label="MAP 経路（連続性で正リボン）")
    ax.plot(cols, decoy_path, color="#bbb", lw=1.2, ls="--", label="エイリアス谷（罰で除外/温存）")
    ax.scatter([0], [true_path[0]], color="cyan", s=70, zorder=5, label="PS 錨（既知層）")
    for cc in range(0, Hc, 3):
        ax.plot([cc, cc], [true_path[cc] - 8, true_path[cc] + 8], color="#eee", lw=6, zorder=0)
    ax.set_xlabel("水平位置 j（評価ゾーン）"); ax.set_ylabel("型井行 i")
    ax.set_title("(b) anchored Viterbi（PS錨＋遷移罰 λ·|Δi| で連続性）", fontsize=11)
    ax.text(0.5, 0.06, "type-B 単列ノイズ谷は罰で除外、type-C 構造エイリアスは温存→Step6空間事前へ",
            transform=ax.transAxes, ha="center", fontsize=8, color="#555")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("学習(列InfoNCE) と 推論(anchored Viterbi) の要点", fontsize=12.5, weight="bold")
    fig.tight_layout()
    p = os.path.join(OUT, "explainer_loss_decode.png")
    fig.savefig(p, dpi=135, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    fig_pipeline()
    fig_biencoder()
    fig_inputs()
    fig_loss_decode()
    print("done")
