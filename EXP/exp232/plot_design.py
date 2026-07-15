"""
exp232 — 設計・ローカル検証サマリ図(Kaggle 実行前)。実測値は scratchpad の timing 実験と
test_local.py / test_nb_cells.py の結果。

Run: EXP/exp008/.venv/bin/python EXP/exp232/plot_design.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
fig = plt.figure(figsize=(15.5, 9.2))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30, top=0.90, bottom=0.07)

# ── (1) CPU 特徴ビルドの内訳(実測, 中央値井 n_eval=4444, 単一コア) ────────────────
ax = fig.add_subplot(gs[0, 0])
comp = [("lik_pf\n(128seed×500粒子)", 8.31), ("_DI.impute", 0.76),
        ("pf_ens(16s×150p)", 0.37), ("dtw_stoch", 0.15), ("pf_z", 0.10),
        ("pf_ancc", 0.08), ("その他", 0.78)]
names = [c[0] for c in comp]
vals = [c[1] for c in comp]
cols = ["#d1495b"] + ["#9aa5b1"] * 6
ax.barh(range(len(vals))[::-1], vals, color=cols)
for i, v in enumerate(vals):
    ax.text(v + 0.15, len(vals) - 1 - i, f"{v:.2f}s", va="center", fontsize=9,
            fontweight="bold" if i == 0 else "normal")
ax.set_yticks(range(len(vals))[::-1])
ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("秒 / 井 (単一コア)")
ax.set_xlim(0, 10.5)
ax.set_title("① CPU 特徴ビルドの内訳(実測)\nlik_pf が 85% を占める = ここが律速", fontsize=11)
ax.grid(axis="x", alpha=.3)

# ── (2) 773井の壁時計(4プロセス, Mac 実測 → Kaggle 推定) ────────────────────────
ax = fig.add_subplot(gs[0, 1])
x = np.arange(2)
mac = [52.5, 13.0]
kag = [52.5 * 1.9, 13.0 * 1.9]
ax.bar(x - 0.19, mac, 0.36, label="Mac M5 (実測, 4proc)", color="#3b7dd8")
ax.bar(x + 0.19, kag, 0.36, label="Kaggle 4vCPU (推定 ×1.9)", color="#f0a202")
for i, (a, b) in enumerate(zip(mac, kag)):
    ax.text(i - 0.19, a + 1.5, f"{a:.0f}分", ha="center", fontsize=9)
    ax.text(i + 0.19, b + 1.5, f"{b:.0f}分", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(["likpf 込み\n(=従来)", "likpf 抜き\n(=exp232 pass1)"], fontsize=9)
ax.set_ylabel("773井の特徴ビルド 壁時計 (分)")
ax.set_title("② likpf を GPU に逃がすと CPU ビルドは 1/4\n(GPU likpf は別途 ~5-8分)", fontsize=11)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=.3)

# ── (3) 差し替えスコープ ───────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
ax.axis("off")
ax.set_title("③ 差し替えスコープ = likpf 4列のみ", fontsize=11)
rows = [
    ("likpf_s3_d  (pos17)", "★ exp180 CUDA PF", "#d1495b"),
    ("likpf_s5_d  (pos18)", "★ exp180 CUDA PF", "#d1495b"),
    ("likpf_s8_d  (pos19)", "★ exp180 CUDA PF", "#d1495b"),
    ("likpf_s12_d (pos20)", "★ exp180 CUDA PF", "#d1495b"),
    ("pf_ancc_d / pf_ens_d / pf_std", "u2net_core 既存(据置)", "#9aa5b1"),
    ("tdpf_n5 / dtw_vs_pf / sig_std", "上記 PF の派生(据置)", "#9aa5b1"),
    ("gr / beam / dtw / form ほか 19列", "据置", "#9aa5b1"),
]
for i, (a, b, c) in enumerate(rows):
    y = 0.88 - i * 0.125
    ax.add_patch(plt.Rectangle((0.02, y - 0.045), 0.96, 0.10,
                               facecolor=c, alpha=.18 if i > 3 else .30, edgecolor=c))
    ax.text(0.05, y, a, fontsize=9, va="center", fontweight="bold" if i < 4 else "normal")
    ax.text(0.97, y, b, fontsize=8.5, va="center", ha="right", color=c if i < 4 else "#555")
ax.text(0.5, 0.03, "→ 他 27列は 2 アームで同一配列 = bit 一致(NB 内でゲート検証)",
        ha="center", fontsize=9, style="italic")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# ── (4) Kaggle 実行時間の見積(既定 = GPU + control)──────────────────────────
ax = fig.add_subplot(gs[1, 0])
stages = ["pass1 CPU特徴(likpf抜き)", "pass2 ★GPU likpf", "pass3 ★学習(GPUアーム)",
          "pass4 CPU likpf(control)", "pass4 学習(control)"]
mins = [33, 7, 33, 70, 33]
colr = ["#9aa5b1", "#d1495b", "#d1495b", "#6c8ebf", "#6c8ebf"]
y = np.arange(len(mins))[::-1]
ax.barh(y, mins, color=colr, height=0.62)
for yy, m in zip(y, mins):
    ax.text(m + 1.5, yy, f"{m}分", va="center", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels(stages, fontsize=8.6)
ax.set_xlim(0, 92)
ax.set_xlabel("分 (Kaggle T4x2 推定)")
ax.grid(axis="x", alpha=.3)
ax.set_title(f"④ 実行時間の見積(既定: GPU + control)\n計 ~{sum(mins)/60:.1f}h — 9時間制限に十分収まる",
             fontsize=11)
ax.text(0.98, 0.06, "本命(★)だけなら ~1.2h", transform=ax.transAxes, ha="right",
        fontsize=8.5, style="italic", color="#d1495b")

# ── (5) ローカル検証の結果 ────────────────────────────────────────────────
ax = fig.add_subplot(gs[1, 1:])
ax.axis("off")
ax.set_title("⑤ Kaggle 投入前のローカル検証(全て PASS)", fontsize=11)
tests = [
    ("T1 ソース埋め込み round-trip", "NB が書き出す 7 モジュールが原本と byte 一致"),
    ("T2 パス集約(CLAUDE.md)", "pf_common の glob 自動探索を撤去 → COMP_DIR 参照に"),
    ("T3 import 疎通", "LIB_DIR から import / refined31 の列名・位置が exp176 と一致"),
    ("T4 ★分解の bit 一致", "「likpf stub ビルド → 後から likpf 注入」== 一体ビルド\n"
                            "     max|Δ| = 0 (非likpf 27列 / likpf 4列 / 全31列)"),
    ("T5 likpf 合成式", "softmax(liks/scale) 合成が exp176 pf_numba_diag と bit 一致"),
    ("T6 CUDA コードパス", "CUDASIM で run_likpf_cuda が 4 scale とも finite な (n,) を返す"),
    ("NB セル通し実行", "12井/2epoch の縮小版で cell1→9 が完走(ゲート実弾で発火)"),
]
for i, (a, b) in enumerate(tests):
    y = 0.90 - i * 0.135
    ax.text(0.01, y, "OK", fontsize=9.5, va="top", color="#2a8a3e", fontweight="bold")
    ax.text(0.06, y, a, fontsize=9.5, va="top", fontweight="bold")
    ax.text(0.34, y, b, fontsize=8.8, va="top")
ax.text(0.01, 0.90 - len(tests) * 0.135 + 0.02,
        "※CUDASIM は実 GPU の数値を保証しない(exp180 の教訓)。実 T4 での CV 等価性(±0.2〜0.35ft)は exp180 が実証済。",
        fontsize=8, style="italic", color="#666")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

fig.suptitle("exp232 — U2Net(exp176 refined31/5段)の likpf を GPU(exp180 CUDA PF)に差し替え: 設計 + ローカル検証",
             fontsize=13.5, fontweight="bold")
out = HERE / "exp232_design_validation.png"
fig.savefig(out, dpi=125)
print(f"saved {out}")
