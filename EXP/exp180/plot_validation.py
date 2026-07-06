"""exp180 結果図: Kaggle T4x2 実測(速度 + CV)+ 設計 + ローカル CUDASIM 検証。
  ../exp008/.venv/bin/python plot_validation.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

# ---- Kaggle T4x2 実測(773井, eval 3,783,989 点) ----
ENG = ["numba_grid\n(CPU 4core)", "cuda_f32\n(GPU per-well)", "cuda_f32\n(GPU batched)"]
TOT_S = [9018.64, 297.13, 239.70]        # 総時間 [s]
MSW = [11667.06, 384.39, 310.10]          # ms/well
CV = [10.7248, 10.9332, 10.8123]          # pooled RMSE [ft]
SPD = [1.0, 30.35, 37.62]                 # speedup vs numba
COL = ["#4C78A8", "#F58518", "#54A24B"]

fig = plt.figure(figsize=(14, 8.5))
fig.suptitle("exp180 — GPU(CUDA)最速 PF: Kaggle T4x2 実測(773井)+ 設計・検証",
             fontsize=14, fontweight="bold")

# --- (1) 速度: 773 総時間(対数)+ speedup ---
ax = fig.add_subplot(2, 2, 1)
bars = ax.bar(ENG, TOT_S, color=COL)
ax.set_yscale("log"); ax.set_ylabel("773井 総推論時間 [s](対数)")
ax.set_title("① 速度: exp160 CPU 2.5h → GPU 4分", fontsize=12, loc="left", fontweight="bold")
for b, t, s, m in zip(bars, TOT_S, SPD, MSW):
    lab = f"{t:.0f}s\n({m:.0f} ms/well)" + (f"\n{s:.1f}x" if s > 1 else "\n(基準)")
    ax.text(b.get_x() + b.get_width() / 2, t, lab, ha="center", va="bottom", fontsize=9)
ax.set_ylim(100, 30000)

# --- (2) CV: pooled RMSE(seed 実現帯内で等価)---
ax = fig.add_subplot(2, 2, 2)
bars = ax.bar(ENG, CV, color=COL)
ax.set_ylabel("773井 pooled RMSE [ft]")
ax.set_title("② CV: 全て seed 実現帯内で等価", fontsize=12, loc="left", fontweight="bold")
ax.set_ylim(10.4, 11.1)
for b, v in zip(bars, CV):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
ax.axhspan(10.72 - 0.05, 10.72 + 0.35, color="#4C78A8", alpha=0.08)
ax.text(0.02, 0.95, "numba 10.7248 = exp160 文書値と厳密一致(集計健全)\nGPU は +0.09〜0.21ft = 実現分散(±0.2〜0.35)内",
        fontsize=8.5, color="#555", transform=ax.transAxes, va="top")

# --- (3) 設計スキーマ ---
ax = fig.add_subplot(2, 2, 3)
ax.axis("off")
ax.set_title("③ fused kernel 設計(起動を1回に)", fontsize=12, loc="left", fontweight="bold")
lines = [
    "grid  = 128 blocks   ← seed(尤度重みアンサンブル)",
    "block = 512 threads  ← particle(500→512 に丸め)",
    "",
    "時間ループ(n≈4-6k step)を **カーネル内に1回だけ起動**",
    "  pos/rate/w  … shared memory 常駐(fp64 pos / fp32 尤度)",
    "  正規化・ESS・加重平均 … block tree reduction(log2(512)=9)",
    "  resample … Hillis–Steele scan + 二分探索(ダブルバッファ)",
    "",
    "batched = 複数井を1 grid で(起動/host往復を井間で償却)",
    "  → per-well 384 → batched 310 ms/well(+24% 高速)",
]
y = 0.90
for ln in lines:
    ax.text(0.02, y, ln, fontsize=9.5, transform=ax.transAxes, va="top")
    y -= 0.093

# --- (4) 要点 ---
ax = fig.add_subplot(2, 2, 4)
ax.axis("off")
ax.set_title("④ 要点(2026-07-03 実測で確定)", fontsize=12, loc="left", fontweight="bold")
pts = [
    ("●", "#54A24B", "1桁以上の高速化を実証: batched 37.6x / per-well 30.4x"),
    ("●", "#54A24B", "773 honest CV を 2.5h → 4分 に(CV 反復の回転↑)"),
    ("●", "#54A24B", "CV は seed 実現帯内で等価(高速化は分布を変えない)"),
    ("●", "#54A24B", "batched は実 T4 で gate PASS=正常(CUDASIM scramble は"),
    (" ", "#54A24B", "  シミュレータ固有と実機で確定)"),
    ("○", "#888888", "速度実験ゆえ LB は動かさない(答えは realization 内で不変)"),
    ("○", "#888888", "伸びしろ: N_SEEDS/粒子 増で実現分散↓ ・ dual-GPU で ~2x"),
]
y = 0.92
for mk, c, txt in pts:
    ax.text(0.02, y, mk, color=c, fontsize=12, fontweight="bold", transform=ax.transAxes, va="center")
    ax.text(0.08, y, txt, fontsize=9.3, transform=ax.transAxes, va="center")
    y -= 0.128
ax.text(0.02, y + 0.02, "ローカル CUDASIM 検証(exp008 venv, numba0.65.1): scan==searchsorted 32/32 /\n"
        "block_sum Δ1.9e-7 / 全セル通し実行 = 全 PASS",
        fontsize=8, style="italic", color="#555", transform=ax.transAxes, va="top")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("exp180_validation_summary.png", dpi=115, bbox_inches="tight")
print("saved exp180_validation_summary.png")
