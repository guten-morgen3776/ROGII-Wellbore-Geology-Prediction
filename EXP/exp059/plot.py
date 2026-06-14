"""exp059 — blend sweep の可視化(w=exp041重み vs pooled RMSE)。"""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1] if len(sys.argv) > 1 else "lgb1"
z = np.load(os.path.join(HERE, f"blend_sweep_{which}.npz"))
ws, blend, blend_sg = z["ws"], z["blend"], z["blend_sg"]
r41, r_sub1, r_sub1_sg = float(z["r41"]), float(z["r_sub1"]), float(z["r_sub1_sg"])

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(ws, blend, "o-", label="blend (sub_1: apply_pp)", color="#1f77b4")
ax.plot(ws, blend_sg, "s--", label="blend (sub_1: +SavGol)", color="#2ca02c", alpha=0.7)
ax.axhline(r41, color="crimson", ls=":", label=f"exp041 単体 = {r41:.4f}")
ibest = int(np.argmin(blend)); wbest, bbest = ws[ibest], blend[ibest]
ax.scatter([wbest], [bbest], color="black", zorder=5)
ax.annotate(f"best {bbest:.4f}\n@w={wbest:.2f}", (wbest, bbest),
            textcoords="offset points", xytext=(8, 12))
ax.set_xlabel("w = exp041 の重み  (1.0=exp041単体, 0.0=sub_1単体)")
ax.set_ylabel("pooled 773 RMSE (honest tw-OOF)")
ax.set_title(f"exp059: exp041 × ridge-sp45 sub_1 出力線形結合 [{which}]\n"
             f"exp041={r41:.4f}  sub_1={r_sub1:.4f}  best blend={bbest:.4f} ({bbest-r41:+.4f})")
ax.legend(); ax.grid(alpha=0.3)
out = os.path.join(HERE, f"exp059_blend_{which}.png")
plt.tight_layout(); plt.savefig(out, dpi=130)
print("saved", out)
