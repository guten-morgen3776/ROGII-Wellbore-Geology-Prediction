#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp155: LM-EnRML positioning figure.

2 パネル:
  左: pooled RMSE の手法 positioning 棒グラフ。GR-registration standalone 天井帯
      (12.8-13ft) を網掛けし、LM-EnRML standalone はこの帯に入る(提出 arm 不可)と注記。
  右: between/within 分解の積み上げ棒。LM-EnRML の狙い = likpf 同様 between を
      特徴で下げる、を矢印で注記。

RMSE は二乗和の平方根なので total = sqrt(between^2 + within^2)。
積み上げ表示は見やすさ優先(値はそのまま積む)である旨を図中に注記する。

数値はすべて確定値(MEMORY/exp 由来)。捏造禁止。
"""

import sys
import os

# ---- 日本語フォント設定: japanize_matplotlib を試み、ダメなら sans-serif フォールバック ----
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_jp_ok = False
try:
    import japanize_matplotlib  # noqa: F401

    _jp_ok = True
    _font_src = "japanize_matplotlib"
except Exception:
    # japanize_matplotlib の __init__ が distutils 依存で失敗する環境(py3.12+)向け。
    # パッケージ同梱の IPAexGothic フォントを直接登録してフォールバックする。
    try:
        import importlib.util as _u
        from matplotlib import font_manager as _fm

        _spec = _u.find_spec("japanize_matplotlib")
        if _spec is not None:
            _pkg_dir = os.path.dirname(_spec.origin)
            _font_path = os.path.join(_pkg_dir, "fonts", "ipaexg.ttf")
            if os.path.exists(_font_path):
                _fm.fontManager.addfont(_font_path)
                _prop = _fm.FontProperties(fname=_font_path)
                matplotlib.rcParams["font.family"] = _prop.get_name()
                _jp_ok = True
                _font_src = "ipaexg.ttf (manual)"
    except Exception:
        pass

if not _jp_ok:
    # 最終フォールバック: 環境にある日本語っぽい sans-serif を優先指定。
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [
        "Hiragino Sans",
        "Hiragino Maru Gothic Pro",
        "Yu Gothic",
        "Meiryo",
        "IPAexGothic",
        "Noto Sans CJK JP",
        "DejaVu Sans",
    ]
    _font_src = "matplotlib sans-serif fallback"

matplotlib.rcParams["axes.unicode_minus"] = False  # マイナス記号の文字化け回避

import numpy as np

print(f"[font] using: {_font_src}")

# ============================== データ(確定値) ==============================

# --- 左パネル: pooled RMSE positioning ---
methods = [
    "persistence\n(横引き)",
    "単純PF",
    "HGB\n(top30)",
    "HGB+likpf",
    "U2Net\nrefined",
    "blend\n(honest)",
    "oracle床",
]
rmse_vals = [15.9099, 11.08, 10.41, 9.5355, 9.30, 8.1, 6.70]

# GR-registration standalone 天井帯 (ft)
gr_band_lo, gr_band_hi = 12.8, 13.0

# --- 右パネル: between / within 分解 ---
decomp_methods = ["persistence", "HGB top30", "HGB+likpf", "U2Net refined"]
between = [13.0952, 8.0823, 7.2790, 6.9735]
within = [9.0354, 6.5675, 6.1597, 6.1598]
total = [15.9099, 10.4142, 9.5355, 9.3045]

# total == sqrt(between^2 + within^2) を検算(注記の根拠確認)
for m, b, w, t in zip(decomp_methods, between, within, total):
    calc = float(np.sqrt(b * b + w * w))
    assert abs(calc - t) < 1e-3, f"{m}: sqrt(b^2+w^2)={calc:.4f} != total={t}"
print("[check] total = sqrt(between^2 + within^2) OK for all methods")

# ================================ 作図 ================================

fig, (axL, axR) = plt.subplots(1, 2, figsize=(17, 8))

# ---------- 左パネル: positioning ----------
# 色: oracle 床は別色、blend は強調、その他はグラデ。
bar_colors = []
for m in methods:
    if "oracle" in m:
        bar_colors.append("#7f8c8d")
    elif "blend" in m:
        bar_colors.append("#e67e22")
    elif "U2Net" in m:
        bar_colors.append("#27ae60")
    elif "likpf" in m:
        bar_colors.append("#2ecc71")
    elif "HGB" in m:
        bar_colors.append("#3498db")
    elif "PF" in m:
        bar_colors.append("#9b59b6")
    else:
        bar_colors.append("#c0392b")

xpos = np.arange(len(methods))
barsL = axL.bar(xpos, rmse_vals, color=bar_colors, edgecolor="black", linewidth=0.8, zorder=3)

# GR-registration standalone 天井帯を網掛け
axL.axhspan(
    gr_band_lo,
    gr_band_hi,
    color="#d35400",
    alpha=0.18,
    zorder=1,
    label=f"GR-registration standalone 天井帯 ({gr_band_lo}-{gr_band_hi}ft)",
)
axL.axhline(gr_band_lo, color="#d35400", lw=1.0, ls="--", alpha=0.7, zorder=2)
axL.axhline(gr_band_hi, color="#d35400", lw=1.0, ls="--", alpha=0.7, zorder=2)

# 各バーに数値ラベル
for rect, v in zip(barsL, rmse_vals):
    axL.text(
        rect.get_x() + rect.get_width() / 2,
        v + 0.15,
        f"{v:.3f}".rstrip("0").rstrip(".") if v not in (8.1, 6.70) else f"{v:.2f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        zorder=4,
    )

# LM-EnRML 注記(天井帯内)
axL.annotate(
    "LM-EnRML standalone は\nこの帯に入る(提出 arm 不可)",
    xy=(len(methods) - 1.0, (gr_band_lo + gr_band_hi) / 2),
    xytext=(2.6, 14.6),
    fontsize=12,
    color="#7b3f00",
    fontweight="bold",
    ha="center",
    va="center",
    bbox=dict(boxstyle="round,pad=0.4", fc="#fdf2e9", ec="#d35400", lw=1.3),
    arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.6,
                    connectionstyle="arc3,rad=-0.25"),
    zorder=5,
)

axL.set_ylabel("pooled RMSE (ft)  ※低いほど良い", fontsize=12)
axL.set_title("手法 positioning: pooled RMSE", fontsize=15, fontweight="bold")
axL.set_xticks(xpos)
axL.set_xticklabels(methods, fontsize=10.5)
axL.set_ylim(0, 17.5)
axL.grid(axis="y", ls=":", alpha=0.5, zorder=0)
axL.legend(loc="upper right", fontsize=10.5, framealpha=0.95)

# ---------- 右パネル: between / within 分解 ----------
xpos2 = np.arange(len(decomp_methods))
width = 0.62

c_between = "#2980b9"
c_within = "#f1c40f"

bars_b = axR.bar(xpos2, between, width, label="between (井間: per-well レベル offset)",
                 color=c_between, edgecolor="black", linewidth=0.8, zorder=3)
bars_w = axR.bar(xpos2, within, width, bottom=between, label="within (井内 scatter)",
                 color=c_within, edgecolor="black", linewidth=0.8, zorder=3)

# between / within の数値ラベル(各セグメント中央)
for i in range(len(decomp_methods)):
    axR.text(xpos2[i], between[i] / 2, f"{between[i]:.3f}",
             ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=4)
    axR.text(xpos2[i], between[i] + within[i] / 2, f"{within[i]:.3f}",
             ha="center", va="center", fontsize=10.5, fontweight="bold", color="#333", zorder=4)
    # total(= sqrt(b^2+w^2)) を上に
    axR.text(xpos2[i], between[i] + within[i] + 0.25, f"total {total[i]:.4f}",
             ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#c0392b", zorder=4)

axR.set_ylabel("分解値 (ft)  ※積み上げは見やすさ優先", fontsize=12)
axR.set_title("between / within 分解", fontsize=15, fontweight="bold")
axR.set_xticks(xpos2)
axR.set_xticklabels(decomp_methods, fontsize=11)
axR.set_ylim(0, max(b + w for b, w in zip(between, within)) + 4.0)
axR.grid(axis="y", ls=":", alpha=0.5, zorder=0)
axR.legend(loc="upper right", fontsize=10.5, framealpha=0.95)

# between を下げる狙いの矢印注記(persistence -> U2Net refined の between 推移)
axR.annotate(
    "",
    xy=(xpos2[-1], between[-1]),
    xytext=(xpos2[0], between[0]),
    arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.2,
                    connectionstyle="arc3,rad=0.15"),
    zorder=5,
)
axR.text(
    1.5,
    11.4,
    "LM-EnRML の狙い:\nlikpf 同様、特徴で between を下げる\n(13.10 → 6.97 と段階的に低下)",
    fontsize=12,
    color="#922b21",
    fontweight="bold",
    ha="center",
    va="center",
    bbox=dict(boxstyle="round,pad=0.4", fc="#fdedec", ec="#c0392b", lw=1.3),
    zorder=6,
)

# RMSE 分解の注記(図全体下部)
fig.text(
    0.5,
    0.012,
    "注: RMSE は二乗和の平方根 → total = √(between² + within²)。"
    "右パネルの積み上げ高 (between+within) は見やすさのための線形和で total とは一致しない"
    "(total は各バー上部に併記)。",
    ha="center",
    va="bottom",
    fontsize=10.5,
    color="#444",
)

fig.suptitle(
    "exp155: LM-EnRML positioning — pooled RMSE と between/within 分解",
    fontsize=16,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0.035, 1, 0.96])

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm_enrml_positioning.png")
fig.savefig(out_path, dpi=150)
plt.close(fig)
print(f"[saved] {out_path}")
