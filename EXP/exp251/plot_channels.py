"""
exp251 補足 — WARP 入力 15ch の構造(ユーザ質問「15chの詳細を解説して」への図)。

  ../exp008/.venv/bin/python plot_channels.py

左: occlusion 依存(exp239 A2 実測)/ 中: DC性(井内で動くか=形状ch か 井別タグか)/
右: 実質の独立自由度(冗長性の厳密検算に基づく)。
"""
import json, glob
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
A2 = HERE.parent / "exp239" / "res_A2.json"

N = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
     "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
IS_GR = [True] * 7 + [False] * 8


def setup_font():
    for p in glob.glob(str(HERE.parent / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        return
    print("[warn] ipaexg.ttf 未検出")


def main():
    setup_font()
    occ = json.load(open(A2))["channel_occlusion"]
    wells = joblib.load(CACHE)

    dc = []
    for i in range(15):
        wi = np.median([d["features"][:, i].std() for d in wells])
        be = np.array([d["features"][:, i].mean() for d in wells]).std()
        dc.append(be / (wi + 1e-9))

    fig = plt.figure(figsize=(19, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.15, 1.5])
    ax0, ax1, ax2 = [fig.add_subplot(gs[0, j]) for j in range(3)]

    # --- 左: occlusion 依存 ---
    d = np.array([occ[n]["delta_rmse"] for n in N])
    order = np.argsort(d)
    cols = ["#2ca02c" if IS_GR[i] else "#1f77b4" for i in order]
    ax0.barh(range(15), d[order], color=cols, alpha=0.85)
    ax0.set_yticks(range(15)); ax0.set_yticklabels([N[i] for i in order], fontsize=9)
    ax0.set_xscale("log")
    for j, i in enumerate(order):
        ax0.text(d[i] * 1.08, j, f"{d[i]:.2f}", va="center", fontsize=8)
    ax0.set_xlabel("occlusion ΔRMSE (ft, 対数軸) — 平均で潰した時の悪化")
    ax0.set_title("① 展開済ネットの依存度(exp239 A2 実測)\n緑=GR系 / 青=幾何系")
    ax0.grid(alpha=0.3, axis="x")
    ax0.set_xlim(0.2, 60)

    # --- 中: DC性 ---
    dcv = np.array(dc)
    o2 = np.argsort(dcv)
    cols2 = ["#2ca02c" if IS_GR[i] else "#1f77b4" for i in o2]
    ax1.barh(range(15), np.maximum(dcv[o2], 1e-3), color=cols2, alpha=0.85)
    ax1.set_yticks(range(15)); ax1.set_yticklabels([N[i] for i in o2], fontsize=9)
    ax1.set_xscale("log")
    ax1.axvline(1.0, ls="--", c="k", lw=1.2)
    ax1.text(1.15, 0.3, "→ 井別タグ寄り", fontsize=8, rotation=90, va="bottom")
    ax1.text(0.85, 0.3, "形状ch 寄り ←", fontsize=8, rotation=90, va="bottom", ha="right")
    for j, i in enumerate(o2):
        ax1.text(max(dcv[i], 1e-3) * 1.15, j, f"{dcv[i]:.2f}", va="center", fontsize=8)
    ax1.set_xlabel("DC比 = 井間sd(井別平均) / 井内sd(中央値)")
    ax1.set_title("② 井内で動くか(形状)/ 井ごとに固定か(タグ)\n"
                  "★azimuth・dydmd・dxdmd は井別ほぼ定数")
    ax1.grid(alpha=0.3, axis="x"); ax1.set_xlim(5e-4, 200)

    # --- 右: 実質の自由度(冗長構造) ---
    ax2.axis("off")
    txt = (
        "③ 15ch の実質的な独立自由度 = ★およそ 4 本\n"
        "   (すべて数値で厳密検算済)\n\n"
        "【GR ブロック 7ch → 独立は 1 本】\n"
        "   hgr(補間GR系列)が唯一の原信号。残り6chは その決定論的関数:\n"
        "     gr_d1  = hgr.diff()            max|Δ|~8e-6\n"
        "     gr_d2  = hgr.diff().diff()     max|Δ|~2e-5\n"
        "     gr_sm5 = rolling(5).mean       max|Δ|~6e-6\n"
        "     gr_sm15= rolling(15).mean      max|Δ|~6e-6\n"
        "     gr_env = rolling(21).max       max|Δ| = 0(厳密)\n"
        "     gr_lstd= rolling(15).std       max|Δ|~2e-6\n"
        "   → 情報ゼロ追加。効果は「畳込みで学ばずに済む」帰納バイアスのみ\n\n"
        "【幾何ブロック 8ch → 独立は 3 本】\n"
        "   ・位置 1本: md_since ≡ dxy ≡ frac\n"
        "       井内 corr = 1.000000(dxy の最小でも 1.0000)\n"
        "       dMD ≡ 1.000 ft(全点)→ md_since = 行番号そのもの\n"
        "       frac = md_since を井ごとに 0-1 へ再スケール(井間sd=0.0000)\n"
        "   ・方向 2本: (dxdmd, dydmd, dzdmd) は |·|=1.0001 の単位ベクトル\n"
        "       dzdmd   = sin(傾斜)\n"
        "       azimuth = arctan2(dydmd, dxdmd)  max|Δ| = 0(全378万点)\n"
        "       → 4ch で 2 自由度\n"
        "   ・z_rel = cumsum(dzdmd·dMD)   corr = 1.000000 / max|Δ| = 0.002 ft\n"
        "       → dzdmd の積分。新情報なし\n\n"
        "★結論: 15ch ≈ {GR系列, dzdmd, azimuth, 位置} の 4 信号の再符号化。\n"
        "   特徴追加の余地は「情報」ではなく「符号化/帰納バイアス」side にしかない\n"
        "   ([[exp241]] 情報律速・[[exp153]] 近似式天井と整合)"
    )
    # family は指定しない(monospace にすると IPAexGothic を上書きして日本語が豆腐になる)
    ax2.text(0.0, 1.0, txt, va="top", ha="left", fontsize=9.0, linespacing=1.45,
             transform=ax2.transAxes)

    fig.suptitle("exp251 補足 — WARP 入力 15ch の構造: 依存度・DC性・実質自由度", fontsize=13.5)
    fig.tight_layout()
    out = HERE / "exp251_channels.png"
    fig.savefig(out, dpi=140)
    print(f"[exp251] saved -> {out}")


if __name__ == "__main__":
    main()
