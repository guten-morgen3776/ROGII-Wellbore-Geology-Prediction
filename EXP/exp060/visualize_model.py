"""
exp060 — モデル構造 + 入力特徴の投入の可視化（解説資料用の図を生成）
=====================================================================
3枚生成（out/ へ）:
  fig_architecture.png    : GeoSteerNet 全体パイプライン（1Dログ→25ch入力→backbone→ASPP→decoder→SDF→Viterbi→軌跡）
  fig_input_channels.png  : 25ch 入力スタックの内訳（21ch baseline + exp060 cost-volume 4ch）と実データのサムネイル
  fig_costvolume_example  : 実井で「明示的GRマッチ＝コストボリューム」を可視化（GRパネル/gr_diff/cosine cost/prior/SDF）

    cd EXP/exp060
    ../exp042/.venv/bin/python visualize_model.py [WELL_ID]
"""
import sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
try:
    import japanize_matplotlib  # noqa: F401  (日本語の文字化け防止 / CLAUDE.md ルール)
except Exception:
    plt.rcParams["font.family"] = "sans-serif"

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
WELL = sys.argv[1] if len(sys.argv) > 1 else "b37fd114"

# ---- colors ----
C_IN   = "#cfe8ff"   # inputs
C_FEAT = "#d7f0d0"   # feature assembly
C_CV   = "#ffe0b3"   # cost-volume front-end (exp060)
C_NET  = "#e6d7f5"   # backbone / decoder
C_OUT  = "#ffd6d6"   # outputs
C_LOSS = "#f5f0c0"   # loss


# =============================================================================
# Figure 1 — 全体アーキテクチャ（schematic）
# =============================================================================
def box(ax, x, y, w, h, text, fc, fs=9, ec="#444"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.2, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=5)

def arrow(ax, p1, p2, color="#333", style="-|>", lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1))

def fig_architecture():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    ax.set_title("exp060 GeoSteerNet — モデル構造と入力特徴の投入（Stage 1, in_c=25）", fontsize=14, weight="bold")

    # --- 1D inputs (left) ---
    box(ax, 0.2, 7.4, 3.0, 1.0, "型井(typewell)\nGR・TVT  (0.5ft刻み)", C_IN)
    box(ax, 0.2, 6.0, 3.0, 1.0, "水平坑井\nGR・X,Y,Z,MD・TVT_input", C_IN)
    box(ax, 0.2, 4.7, 3.0, 1.0, "PS既知 TVT\n(評価ゾーンは NaN)", C_IN)

    # --- feature assembly -> 21ch panel ---
    box(ax, 3.8, 5.7, 3.1, 2.6,
        "2D相関パネル組立 (T=256 × W=768)\n"
        "・型井GR→横複製 / 水平GR→縦複製\n"
        "・gr_diff = t_gr − h_gr\n"
        "・多スケールGR(roll10/50/dGR)\n"
        "・井内ジオメトリ(dZ,dX,dY,az,…)\n"
        "・history SDF + mask / CoordConv\n"
        "= 21ch", C_FEAT, fs=8.5)

    # --- exp060 cost-volume front-end (branch) ---
    box(ax, 3.8, 2.0, 3.1, 3.0,
        "★ exp060 コストボリューム前段\n"
        "Siamese GR記述子(重み共有)\n"
        "型井GR / 生~1ft水平GR を符号化\n"
        "→ pool後段で T,W に整列\n"
        "→ コサイン相関 cost [3,T,W]\n"
        "+ dead-reckoning prior [1,T,W]\n"
        "(= PF骨格 dip継続)\n"
        "= +4ch", C_CV, fs=8.5)

    # concat -> 25ch
    box(ax, 7.3, 4.4, 1.7, 2.0, "concat\n\n25ch\n入力\n(25,256,768)", C_FEAT, fs=9)

    # --- backbone ---
    box(ax, 9.3, 6.4, 2.4, 1.7,
        "UNet-ResNet-SE\nstem 25→32\nlayer1..4 (/2 ×4)\n→ 512ch", C_NET, fs=8.5)
    box(ax, 9.3, 4.7, 2.4, 1.2, "ASPP\n(dil 1/4/8/12 + GAP)\n512→256", C_NET, fs=8.5)
    box(ax, 9.3, 3.0, 2.4, 1.3, "UNet デコーダ\nup3..0 (+skip)\n→ 32ch フル解像度", C_NET, fs=8.5)
    box(ax, 9.3, 1.6, 2.4, 1.0, "head\n(+history再注入=34ch)\n→ 1ch, tanh×3", C_NET, fs=8.5)

    # --- outputs ---
    box(ax, 12.2, 3.0, 1.9, 1.3, "SDF場\n(1,256,768)\n∈[−3,3]", C_OUT, fs=9)
    box(ax, 12.2, 1.4, 1.9, 1.2, "Viterbi デコード\n(PSアンカー+\n遷移ペナルティ)", C_OUT, fs=8.5)
    box(ax, 14.3, 1.4, 1.5, 2.9, "軌跡 TVT\n→1ft逆写像\n\n= 予測\n(評価ゾーン)", C_OUT, fs=8.5)

    # --- loss ---
    box(ax, 12.2, 5.2, 3.6, 1.6,
        "損失 = MSE+0.5L1+谷重み (SDF)\n  + CV_AUX_W · column_match_ce\n"
        "    (★コストボリューム=明示マッチ\n     の列内競争を直接採点)", C_LOSS, fs=8)

    # arrows
    arrow(ax, (3.2, 7.9), (3.8, 7.2)); arrow(ax, (3.2, 6.5), (3.8, 6.6))
    arrow(ax, (3.2, 5.2), (3.8, 4.2)); arrow(ax, (3.2, 6.3), (3.8, 3.7))
    arrow(ax, (6.9, 6.6), (7.3, 5.9))           # panel -> concat
    arrow(ax, (6.9, 3.4), (7.3, 4.8))           # cost volume -> concat
    arrow(ax, (9.0, 5.4), (9.3, 6.6))           # concat -> backbone
    arrow(ax, (10.5, 6.4), (10.5, 5.9))         # backbone -> aspp
    arrow(ax, (10.5, 4.7), (10.5, 4.3))         # aspp -> decoder
    arrow(ax, (10.5, 3.0), (10.5, 2.6))         # decoder -> head
    arrow(ax, (11.7, 2.1), (12.2, 3.2))         # head -> sdf
    arrow(ax, (13.15, 3.0), (13.15, 2.6))       # sdf -> viterbi
    arrow(ax, (14.1, 2.0), (14.3, 2.2))         # viterbi -> traj
    arrow(ax, (12.2, 3.9), (12.0, 5.2), color="#a08000", style="-|>", rad=-0.2)  # sdf -> loss
    arrow(ax, (6.9, 3.9), (12.2, 5.6), color="#a08000", style="-|>", rad=0.18)   # match_logits -> aux loss

    # legend
    leg = [("1Dログ入力", C_IN), ("特徴組立(21ch)", C_FEAT), ("exp060 cost volume(+4ch)", C_CV),
           ("CNN(backbone/ASPP/decoder)", C_NET), ("出力/デコード", C_OUT), ("損失", C_LOSS)]
    for i, (lab, c) in enumerate(leg):
        box(ax, 0.2 + i * 2.65, 0.2, 0.35, 0.35, "", c)
        ax.text(0.62 + i * 2.65, 0.37, lab, fontsize=8, va="center")

    ax.text(8.0, 0.05, "型井=縦軸 T(地層深度) / 水平坑井=横軸 W(測長MD)。セル(i,j)=「型井深度 i と水平位置 j が GR で合うか」。"
            "SDFのゼロ等高線=求める軌跡。", ha="center", fontsize=8, style="italic", color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "fig_architecture.png", dpi=130, bbox_inches="tight")
    print("wrote", OUT / "fig_architecture.png")


# =============================================================================
# Figure 2 — 25ch 入力スタックの内訳
# =============================================================================
def fig_input_channels(sample):
    groups = [
        ("型井GR (横複製)", 1, C_FEAT), ("水平GR (縦複製)", 1, C_FEAT), ("gr_diff = t−h", 1, C_FEAT),
        ("型井 多スケール\n(roll10/roll50/dGR)", 3, C_FEAT),
        ("水平 ジオメトリ+多スケール\n(dZ,dMD,dZ/dMD,dX,dY,az,\nroll10,roll50,dGR,relMD,C_est)", 11, C_FEAT),
        ("history SDF (既知のみ)", 1, "#bfe3b0"), ("history mask", 1, "#bfe3b0"),
        ("t_coords", 1, "#a9d49a"), ("h_coords", 1, "#a9d49a"),
        ("★ cost volume (3スケール\nコサイン相関)", 3, C_CV),
        ("★ dead-reckoning prior\n(dip継続 SDF)", 1, C_CV),
    ]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.7, 1]})
    # left: stacked channel bar
    y = 0; total = sum(g[1] for g in groups)
    for name, n, c in groups:
        axL.add_patch(plt.Rectangle((0, y), n, 0.8, facecolor=c, edgecolor="#444"))
        axL.text(n / 2 if n > 1 else 0.5, y + 0.4, f"{name}  [{n}ch]", ha="center", va="center", fontsize=8.5)
        y += 1
    axL.set_xlim(0, 12); axL.set_ylim(-0.3, len(groups) + 0.2); axL.axis("off")
    axL.set_title(f"GeoSteerNet 入力 25ch の内訳\n(21ch baseline + exp060 cost volume 4ch)  ※全て (T=256 × W=768)",
                  fontsize=12, weight="bold")
    axL.text(6, -0.15, "→ InstanceNorm(連続17ch) 後に history/mask/coords/cost/prior を連結 → backbone(in_c=25)",
             ha="center", fontsize=8, style="italic", color="#555")
    # boundary annotation 21 vs 25
    axL.annotate("21ch (exp043/044 baseline)", xy=(11.7, 4.5), fontsize=8.5, rotation=90,
                 va="center", ha="center", color="#2a6")
    axL.annotate("★+4ch (exp060)", xy=(11.7, 10.0), fontsize=8.5, rotation=90,
                 va="center", ha="center", color="#c70")

    # right: real channel thumbnails
    t_gr = sample["t_gr"].numpy(); h_gr = sample["h_gr"].numpy()
    T, H = len(t_gr), len(h_gr)
    t_img = np.repeat(t_gr[:, None], H, 1)
    h_img = np.repeat(h_gr[None, :], T, 0)
    gr_diff = (t_img - h_img)
    panels = [("型井GR (横複製)", t_img), ("水平GR (縦複製)", h_img), ("gr_diff ヒートマップ", gr_diff)]
    for k, (name, im) in enumerate(panels):
        a = axR.inset_axes([0.0, 0.66 - 0.34 * k, 1.0, 0.28])
        a.imshow(im, aspect="auto", cmap="viridis")
        a.set_title(name, fontsize=9); a.set_xticks([]); a.set_yticks([])
        a.set_ylabel("型井 i", fontsize=7)
    axR.axis("off")
    axR.set_title(f"実データ例 (well {WELL}) のチャンネル", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_input_channels.png", dpi=130, bbox_inches="tight")
    print("wrote", OUT / "fig_input_channels.png")


# =============================================================================
# Figure 3 — コストボリューム（明示的GRマッチ）の実例
# =============================================================================
def windowed_cosine(a, b, k=4):
    """raw(学習なし) 窓内コサイン相関: 型井GR(a, T) × 水平GR(b, W) -> (T,W)。
    各窓を demean → 形(wiggle)の相関（GRレベルはエイリアスなので形を見る）= cost volume の帰納バイアスの素描。"""
    T, W = len(a), len(b)
    pa = np.pad(a, k, mode="edge"); pb = np.pad(b, k, mode="edge")
    Aw = np.stack([pa[i:i + 2 * k + 1] for i in range(T)], 0).astype(float)
    Bw = np.stack([pb[j:j + 2 * k + 1] for j in range(W)], 0).astype(float)
    Aw -= Aw.mean(1, keepdims=True); Bw -= Bw.mean(1, keepdims=True)
    Aw /= (np.linalg.norm(Aw, axis=1, keepdims=True) + 1e-8)
    Bw /= (np.linalg.norm(Bw, axis=1, keepdims=True) + 1e-8)
    return Aw @ Bw.T


def fig_costvolume_example(sample):
    t_gr = sample["t_gr"].numpy(); h_gr = sample["h_gr"].numpy()
    t_tvt = sample["t_seg_tvt"].numpy(); h_tvt = sample["h_seg_tvt"].numpy()
    h_pred = sample["h_tvt_pred"].numpy()
    matched = sample["matched_idx"].numpy()
    mmask = sample["matched_mask"].numpy() > 0.5
    T, H = len(t_gr), len(h_gr)
    H_H = 64

    t_img = np.repeat(t_gr[:, None], H, 1); h_img = np.repeat(h_gr[None, :], H and T, 1) if False else np.repeat(h_gr[None, :], T, 0)
    gr_diff = t_img - h_img
    cost = windowed_cosine(t_gr, h_gr, k=4)                         # raw cosine cost volume
    sdf = np.clip((h_tvt[None, :] - t_tvt[:, None]) / 40.0, -3, 3)   # 真の SDF ターゲット
    prior_sdf = np.clip((h_pred[None, :] - t_tvt[:, None]) / 40.0, -3, 3)  # dead-reckoning prior volume

    jj = np.arange(H)[mmask]; traj = matched[mmask]                  # 真の軌跡（パネル座標）

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(f"exp060 コストボリューム化 — 「GRマッチを計算する」(well {WELL})", fontsize=14, weight="bold")

    def show(ax, im, title, cmap="viridis", traj_on=True, vmin=None, vmax=None):
        m = ax.imshow(im, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        if traj_on:
            ax.plot(jj, traj, color="red", lw=1.0, label="真の軌跡(SDF=0)")
        ax.axvline(H_H, color="white", ls=":", lw=1)
        ax.set_title(title, fontsize=10); ax.set_xlabel("水平位置 j (W)"); ax.set_ylabel("型井深度 i (T)")
        fig.colorbar(m, ax=ax, fraction=0.046, pad=0.02)

    show(axes[0, 0], t_img, "入力 ch1: 型井GR(横複製)", traj_on=False)
    show(axes[0, 1], h_img, "入力 ch2: 水平GR(縦複製)", traj_on=False)
    show(axes[0, 2], gr_diff, "gr_diff = t−h (明示チャネル)", cmap="coolwarm")
    show(axes[1, 0], cost, "★ コストボリューム(窓内コサイン相関)\n=明示的GRマッチ。学習せず計算", cmap="magma")
    axes[1, 0].legend(fontsize=7, loc="upper right")
    show(axes[1, 1], prior_sdf, "★ dead-reckoning prior(dip継続SDF)\n=PF骨格。曖昧時の落ちどころ", cmap="coolwarm")
    show(axes[1, 2], sdf, "学習ターゲット: 真SDF\n(ゼロ等高線=軌跡)", cmap="coolwarm")

    fig.text(0.5, 0.005,
             "白点線=PS境界(左=既知 history / 右=評価ゾーン)。コストボリュームの明るい尾根(高コサイン)に真の軌跡(赤)が沿う"
             "＝『どの型井深度と合うか』を*計算*。UNetはこの上で脱多義化(連続性・層順)だけを学ぶ。",
             ha="center", fontsize=8.5, style="italic", color="#555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(OUT / "fig_costvolume_example.png", dpi=130, bbox_inches="tight")
    print("wrote", OUT / "fig_costvolume_example.png")


def load_sample():
    sys.path.insert(0, str(HERE / "_build"))
    import config as C
    C.Config.STAGE = 1; C.apply_stage(C.Config)            # Stage 1 (fine GR / prior on)
    import dataset as D
    f = HERE.parent.parent / "input" / "train" / f"{WELL}__horizontal_well.csv"
    ds = D.WellboreSDFDataset(well_files=[f], is_train=False)
    return ds[0]


if __name__ == "__main__":
    fig_architecture()
    s = load_sample()
    fig_input_channels(s)
    fig_costvolume_example(s)
    print("done.")
