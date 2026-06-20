"""exp093 — blend(w) スイープ比較図。
  exp093 (combined_top50 × LGB×3+CB×2+Ridge)  vs
  exp059 (195特徴 × 同スタック)               vs
  exp075 (combined_top50 × 単一HGB) の best blend / exp041 baseline。
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TAG = "combined_top50_all"

z = np.load(os.path.join(HERE, f"blend_sweep_{TAG}.npz"), allow_pickle=True)
ws, blend = z["ws"], z["blend"]
r41 = float(z["r41"]); r_sub1 = float(z["r_sub1"])
wbest = float(z["wbest"]); bbest = float(z["bbest"])

z59 = np.load(os.path.join(ROOT, "EXP", "exp059", "blend_sweep_all.npz"))
ws59, blend59 = z59["ws"], z59["blend"]
r_sub1_59 = float(z59["r_sub1"])
i59 = int(np.argmin(blend59)); w59, b59 = float(ws59[i59]), float(blend59[i59])

# exp075 combined_top50 単一HGB(exp075_results.csv より定数)
sub1_75, blend75, w75 = 10.4059, 8.2582, 0.85

fig, ax = plt.subplots(figsize=(10, 6.3))
ax.plot(ws, blend, "o-", color="#d62728", lw=2,
        label=f"exp093: top50 × LGB×3+CB×2+Ridge (sub_1={r_sub1:.3f})")
ax.plot(ws59, blend59, "s--", color="#1f77b4", alpha=0.8,
        label=f"exp059: 195特徴 × 同スタック (sub_1={r_sub1_59:.3f})")
ax.axhline(blend75, color="#2ca02c", ls=":", alpha=0.85,
           label=f"exp075: top50 × 単一HGB best blend = {blend75:.3f} @w{w75:.2f}")
ax.axhline(r41, color="purple", ls=":", alpha=0.6, label=f"exp041 単体 = {r41:.3f}")

ax.plot([wbest], [bbest], "*", color="#d62728", ms=20, zorder=5)
ax.annotate(f"exp093 best\n{bbest:.4f} @ w={wbest:.2f}", (wbest, bbest),
            textcoords="offset points", xytext=(8, 14), fontsize=10, color="#d62728")
ax.plot([w59], [b59], "*", color="#1f77b4", ms=14, zorder=5)
ax.annotate(f"exp059 best\n{b59:.4f} @ w={w59:.2f}", (w59, b59),
            textcoords="offset points", xytext=(8, -28), fontsize=9, color="#1f77b4")

ax.set_xlabel("w (exp041 重み)   ·   blend = w·exp041 + (1−w)·sub_1")
ax.set_ylabel("honest 773 tw-fold OOF pooled RMSE [ft]")
ax.set_title("exp093: exp059スタックの特徴を exp075 combined_top50 に差し替え\n"
             "→ exp041 との最適ブレンド比率探索", fontsize=12)
ax.set_ylim(min(bbest, blend75, b59) - 0.05, 8.55)
ax.set_xlim(0.55, 1.001)
ax.legend(fontsize=9, loc="upper center"); ax.grid(alpha=0.3)
fig.tight_layout()
p = os.path.join(HERE, "exp093_blend.png")
fig.savefig(p, dpi=130); plt.close(fig)
print("saved", p)
print(f"exp093 sub_1={r_sub1:.4f}  best blend={bbest:.4f}@w{wbest:.2f}")
print(f"  vs exp059 blend {b59:.4f}@w{w59:.2f} (Δ{bbest-b59:+.4f})")
print(f"  vs exp075 blend {blend75:.4f}@w{w75:.2f} (Δ{bbest-blend75:+.4f})")
print(f"  vs exp041 {r41:.4f} (Δ{bbest-r41:+.4f})")
