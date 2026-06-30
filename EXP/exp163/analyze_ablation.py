"""exp163 ablation 解析: 全体分解 + per-bin(code) 内訳 + 図。"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "ablation_per_well.npz"), allow_pickle=True)
VAR = ['pers', 'scale8_global', 'scale12_global', 'beam_only',
       'scale_only', 'hold_only', 'no_beam', 'full']
n = d["n"]; code = d["code"]
sse = {v: d[f"sse_{v}"] for v in VAR}
BINVAR = {0: "s5 hold.20", 1: "s3 hold.15", 2: "s12 beam.2 hold.15",
          3: "s5 hold.15", 4: "s5 beam.05 hold.05", 5: "s12 beam.2 hold.05"}


def pooled(v, mask=None):
    s = sse[v] if mask is None else sse[v][mask]
    nn = n if mask is None else n[mask]
    return float(np.sqrt(s.sum() / nn.sum()))


print("== 全体 pooled (773) ==")
for v in VAR:
    print(f"  {v:16s} {pooled(v):8.4f}")
base = pooled('scale8_global')
print(f"\n== 分解 (基準 scale8_global={base:.4f}, 正=改善) ==")
print(f"  routing   (→scale_only): {base - pooled('scale_only'):+.4f}")
print(f"  hold      (→hold_only) : {base - pooled('hold_only'):+.4f}")
print(f"  routing+hold(→no_beam) : {base - pooled('no_beam'):+.4f}")
print(f"  beam      (no_beam→full): {pooled('no_beam') - pooled('full'):+.4f}")
print(f"  TOTAL     (→full)      : {base - pooled('full'):+.4f}")

print("\n== per-bin(code) 内訳 ==")
print(f"{'code':>4} {'variant':20s} {'井':>4} {'pts':>9} {'scale8':>8} {'scl_only':>9} "
      f"{'hold_only':>9} {'no_beam':>8} {'full':>8} {'beamΔ':>7}")
rows = []
for c in range(6):
    m = code == c
    if not m.any():
        continue
    nb, fl = pooled('no_beam', m), pooled('full', m)
    row = (c, BINVAR[c], int(m.sum()), int(n[m].sum()),
           pooled('scale8_global', m), pooled('scale_only', m), pooled('hold_only', m),
           nb, fl, nb - fl)
    rows.append(row)
    print(f"{c:>4} {row[1]:20s} {row[2]:>4} {row[3]:>9} {row[4]:>8.3f} {row[5]:>9.3f} "
          f"{row[6]:>9.3f} {row[7]:>8.3f} {row[8]:>8.3f} {row[9]:>+7.3f}")

# ---- figure ----
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# (1) 全体分解 瀑布
labels = ['scale8\n(素PF)', '+routing', '+hold', '+beam\n(=full)']
vals = [base, pooled('scale_only'), pooled('no_beam'), pooled('full')]
ax[0].plot(range(4), vals, 'o-', color='C0', ms=9)
for i, v in enumerate(vals):
    ax[0].annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=10)
ax[0].axhline(base, ls=':', color='gray', alpha=.6)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels)
ax[0].set_ylabel("pooled RMSE (773 honest)")
contrib = (f"routing {base-pooled('scale_only'):+.3f} / "
           f"hold {base-pooled('hold_only'):+.3f} / "
           f"beam {pooled('no_beam')-pooled('full'):+.3f}")
ax[0].set_title(f"selector 分解 (合計 {base-pooled('full'):+.3f}ft)\n{contrib}")
ax[0].grid(alpha=.3)

# (2) 寄与の内訳(棒): routing / hold / beam
g_routing = base - pooled('hold_only') if False else base - pooled('scale_only')
g_hold = base - pooled('hold_only')
g_beam = pooled('no_beam') - pooled('full')
bars = ['routing\n(scale使い分け)', 'hold\n(persistence混合)', 'beam\n(混合)']
gains = [g_routing, g_hold, g_beam]
cols = ['C1', 'C2', 'C3']
ax[1].bar(bars, gains, color=cols)
for i, g in enumerate(gains):
    ax[1].annotate(f"{g:+.3f}\n({g/(base-pooled('full'))*100:.0f}%)", (i, g),
                   textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10)
ax[1].set_ylabel("pooled RMSE 改善 (ft)")
ax[1].set_title("各要素の単独寄与")
ax[1].grid(alpha=.3, axis='y')

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_ablation.png"), dpi=120)
print("\nsaved fig_ablation.png")
