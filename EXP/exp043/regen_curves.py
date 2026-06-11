"""Regenerate exp043 CV curves from the REAL early-stop run (rogii-exp043.log).

The local out/training_history.json was a 4-epoch preview built while authoring
the notebook; the actual Kaggle run trained 8/18/8/11 epochs. This script writes
the real per-epoch values (parsed from the log) and redraws the figures so the
README reflects the executed result (Average CV 15.04).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

# (train_loss, val_sdf_loss, val_rmse) per epoch, parsed from rogii-exp043.log
HIST = {
    0: [(0.3532, 0.2910, 16.21), (0.2445, 0.2449, 15.32), (0.2376, 0.2306, 15.24),
        (0.2305, 0.2342, 15.39), (0.2279, 0.2319, 15.38), (0.2249, 0.2361, 15.99),
        (0.2204, 0.2305, 15.41), (0.2197, 0.2279, 15.43)],
    1: [(0.3902, 0.2748, 16.20), (0.2502, 0.2607, 15.37), (0.2354, 0.2343, 15.03),
        (0.2304, 0.2257, 14.81), (0.2272, 0.2299, 15.35), (0.2268, 0.2205, 15.13),
        (0.2270, 0.2236, 14.77), (0.2212, 0.2227, 14.86), (0.2205, 0.2264, 15.71),
        (0.2190, 0.2177, 14.75), (0.2173, 0.2133, 14.73), (0.2124, 0.2192, 14.64),
        (0.2141, 0.2135, 14.48), (0.2056, 0.2163, 14.59), (0.2058, 0.2168, 14.47),
        (0.1959, 0.2175, 14.50), (0.1952, 0.2199, 14.86), (0.1907, 0.2174, 14.59)],
    2: [(0.3657, 0.2598, 16.56), (0.2436, 0.2482, 15.96), (0.2354, 0.2243, 15.63),
        (0.2309, 0.2228, 15.83), (0.2258, 0.2240, 15.94), (0.2246, 0.2160, 15.65),
        (0.2199, 0.2332, 16.04), (0.2206, 0.2179, 15.65)],
    3: [(0.3702, 0.2857, 16.46), (0.2525, 0.2397, 15.66), (0.2383, 0.2306, 15.52),
        (0.2361, 0.2399, 16.28), (0.2290, 0.2449, 16.07), (0.2279, 0.2168, 14.82),
        (0.2280, 0.2202, 15.33), (0.2250, 0.2223, 15.27), (0.2272, 0.2272, 15.44),
        (0.2252, 0.2249, 15.26), (0.2205, 0.2194, 15.01)],
}
PERSIST = 15.91
BEST = {0: 3, 1: 15, 2: 3, 3: 6}  # best epoch (1-indexed)

# ---- write real-run history json ----
hist_json = {}
for f, rows in HIST.items():
    best_ep = BEST[f]
    hist_json[str(f)] = [
        {"fold": f, "epoch": i + 1, "train_loss": tr, "val_sdf_loss": sdf,
         "val_rmse": rm, "is_best": (i + 1) == best_ep}
        for i, (tr, sdf, rm) in enumerate(rows)
    ]
with open("out/training_history.json", "w") as fp:
    json.dump(hist_json, fp, indent=2)

# ---- per-fold figure ----
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for f in range(4):
    rows = HIST[f]
    ep = list(range(1, len(rows) + 1))
    tr = [r[0] for r in rows]
    sdf = [r[1] for r in rows]
    rm = [r[2] for r in rows]
    be = BEST[f]
    # top: losses
    ax = axes[0, f]
    ax.plot(ep, tr, "o-", color="tab:blue", label="train loss")
    ax.plot(ep, sdf, "s-", color="tab:orange", label="val SDF loss")
    ax.set_title(f"Fold {f}  (best RMSE {rm[be-1]:.2f} @ep{be}, {len(ep)}ep)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.grid(alpha=0.3)
    if f == 0:
        ax.legend(fontsize=9)
    # bottom: val rmse
    ax = axes[1, f]
    ax.plot(ep, rm, "o-", color="tab:green", label="val RMSE")
    ax.scatter([be], [rm[be-1]], color="red", zorder=5, s=80, label="best")
    ax.axhline(PERSIST, ls="--", color="gray", label="persistence 15.91")
    ax.set_xlabel("epoch"); ax.set_ylabel("val RMSE (ft)"); ax.grid(alpha=0.3)
    ax.set_ylim(14.0, 17.2)
    if f == 0:
        ax.legend(fontsize=9)
fig.suptitle("exp043 CNN-SDF early-stop 実行結果 — train/val-SDF loss は降下継続 (underfit解消) "
             "なのに val RMSE は persistence 床で頭打ち  (Average CV 15.04)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("out/cv_curves_per_fold.png", dpi=110)
plt.close(fig)

# ---- combined figure ----
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
for f in range(4):
    rows = HIST[f]
    ep = list(range(1, len(rows) + 1))
    axes[0].plot(ep, [r[0] for r in rows], "o-", color=colors[f], label=f"fold {f}")
    axes[1].plot(ep, [r[2] for r in rows], "o-", color=colors[f], label=f"fold {f}")
    be = BEST[f]
    axes[1].scatter([be], [rows[be-1][2]], color=colors[f], edgecolor="black", zorder=5, s=70)
axes[0].set_title("train loss (全 fold 降下継続 = まだ underfit)")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train loss"); axes[0].grid(alpha=0.3); axes[0].legend()
axes[1].axhline(PERSIST, ls="--", color="gray", label="persistence 15.91")
axes[1].set_title("val RMSE (best=○) — 床近傍でノイジー, epoch を伸ばしても下がらない")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val RMSE (ft)"); axes[1].grid(alpha=0.3); axes[1].legend()
axes[1].set_ylim(14.0, 17.2)
fig.suptitle("exp043 早期停止実行: 4→最大18ep でも Average CV 15.05→15.04 (横ばい) = 学習予算は律速でない", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("out/cv_curves_combined.png", dpi=110)
plt.close(fig)

print("regenerated out/training_history.json, cv_curves_per_fold.png, cv_curves_combined.png")
avg = sum(HIST[f][BEST[f]-1][2] for f in range(4)) / 4
print(f"Average CV (best per fold) = {avg:.3f} ft")
