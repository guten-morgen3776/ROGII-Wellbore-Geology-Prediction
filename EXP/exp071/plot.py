"""exp071 — 単一 HGB sub_1 の blend sweep 可視化(w=exp041重み vs pooled RMSE)。exp059(LGB×3+CB×2+Ridge)と重畳比較。"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "blend_sweep_hgb.npz"))
ws, blend, blend_sg = z["ws"], z["blend"], z["blend_sg"]
r41, r_sub1, r_sub1_sg = float(z["r41"]), float(z["r_sub1"]), float(z["r_sub1_sg"])

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(ws, blend, "o-", label="blend (HGB sub_1: apply_pp)", color="#1f77b4")
ax.plot(ws, blend_sg, "s--", label="blend (HGB sub_1: +SavGol)", color="#2ca02c", alpha=0.7)
ax.axhline(r41, color="crimson", ls=":", label=f"exp041 単体 = {r41:.4f}")

# exp059(LGB×3+CB×2+Ridge)の sweep を重ねる(あれば)
ref = os.path.join(HERE, "..", "exp059", "blend_sweep_all.npz")
if os.path.exists(ref):
    zr = np.load(ref)
    ax.plot(zr["ws"], zr["blend"], "^-", color="#ff7f0e", alpha=0.6,
            label=f"exp059 blend (LGB×3+CB×2+Ridge, sub_1={float(zr['r_sub1']):.3f})")

ibest = int(np.argmin(blend)); wbest, bbest = ws[ibest], blend[ibest]
ax.scatter([wbest], [bbest], color="black", zorder=5)
ax.annotate(f"best {bbest:.4f}\n@w={wbest:.2f}", (wbest, bbest),
            textcoords="offset points", xytext=(8, 12))
ax.set_xlabel("w = exp041 の重み  (1.0=exp041単体, 0.0=sub_1単体)")
ax.set_ylabel("pooled 773 RMSE (honest tw-OOF)")
ax.set_title("exp071: exp041 × 単一HGB sub_1 出力線形結合(同一195特徴, モデルのみ HGB に置換)\n"
             f"exp041={r41:.4f}  HGB sub_1={r_sub1:.4f}  best blend={bbest:.4f} ({bbest-r41:+.4f})")
ax.legend(); ax.grid(alpha=0.3)
out = os.path.join(HERE, "exp071_blend_hgb.png")
plt.tight_layout(); plt.savefig(out, dpi=130)
print("saved", out)
