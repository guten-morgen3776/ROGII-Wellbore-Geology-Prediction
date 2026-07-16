"""exp241 D2 figures: (a) 誤差分解 variance/bias × offset/shape  (b) ρ vs ensemble削減曲線
(c) S別 実効RMSE(実測 vs 理論)。res_D2.json を読む。"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib3 as P3
P3.PL.setup_jp_font()

R = json.load(open(HERE / "res_D2.json"))
FIG = HERE / "figs"; FIG.mkdir(exist_ok=True)
C = R["components"]

# ── (a) 誤差分解: total = offset ⊕ shape、各成分を irreducible(bias, S→∞床) + variance headroom に ──
fig, ax = plt.subplots(figsize=(8.2, 6))
comps = ["offset", "shape"]
irr = [C[c]["floor_Sinf"] for c in comps]
var = [C[c]["variance_headroom"] for c in comps]
x = np.arange(len(comps))
b1 = ax.bar(x, irr, 0.55, label="irreducible bias(S→∞床=σ√ρ)", color="#c0392b")
b2 = ax.bar(x, var, 0.55, bottom=irr, label="variance headroom(ensembleで削れる)", color="#2980b9")
for i, c in enumerate(comps):
    ax.text(i, irr[i] / 2, f"{irr[i]:.2f}", ha="center", va="center", color="w", fontsize=11, fontweight="bold")
    ax.text(i, irr[i] + var[i] / 2, f"{var[i]:.2f}", ha="center", va="center", color="w", fontsize=10)
    ax.text(i, irr[i] + var[i] + 0.15, f"σ={C[c]['sigma_single']:.2f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(["offset\n(井別平均=nugget)", "shape\n(井内登録残差)"], fontsize=11)
ax.set_ylabel("RMSE (ft)")
ax.set_title(f"D2 誤差分解(full 773)  total σ={R['single_seed_sigma']:.2f}ft = √(offset²+shape²)\n"
             f"irreducible床(S→∞)={R['irreducible']['total_from_components']:.2f}ft, "
             f"offset SSE {R['canonical_exp207']['sse_offset_frac']*100:.0f}%")
ax.legend(loc="upper right", fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "D2_a_bias_variance_decomp.png", dpi=130); plt.close(fig)

# ── (b) ρ vs ensemble削減曲線(total/offset/shape) ──
fig, ax = plt.subplots(figsize=(8.2, 6))
colors = {"total": "#2c3e50", "offset": "#c0392b", "shape": "#27ae60"}
for name in ["total", "offset", "shape"]:
    cv = C[name]["curve"]
    Ss = sorted(int(k) for k in cv.keys())
    ys = [cv[str(s)] if str(s) in cv else cv[s] for s in Ss]
    ax.plot(Ss, ys, "-o", ms=3, color=colors[name],
            label=f"{name}(σ={C[name]['sigma_single']:.2f}, ρ={C[name]['rho']:.3f})")
    ax.axhline(C[name]["floor_Sinf"], ls="--", lw=1, color=colors[name], alpha=0.6)
    ax.text(50, C[name]["floor_Sinf"], f" 床{C[name]['floor_Sinf']:.2f}", va="center", color=colors[name], fontsize=9)
ax.set_xlabel("アンサンブル seed 数 S"); ax.set_ylabel("RMSE (ft)")
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 20, 50]); ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50])
ax.set_title("D2(b) 等相関 ensemble 削減曲線  σ√(ρ+(1−ρ)/S)  破線=S→∞床(=bias)")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "D2_b_ensemble_rho_curve.png", dpi=130); plt.close(fig)

# ── (c) S別 実効RMSE(total): 実測 vs 理論 ──
fig, ax = plt.subplots(figsize=(8.2, 6))
cum = R["cum_ens_rmse"]
Sm = list(range(1, len(cum) + 1))
ax.plot(Sm, cum, "-o", color="#8e44ad", ms=7, label="実測 累積 ensemble(total)")
cvt = C["total"]["curve"]
Ss = sorted(int(k) for k in cvt.keys())
ax.plot(Ss, [cvt[str(s)] if str(s) in cvt else cvt[s] for s in Ss], "--", color="#2c3e50",
        label="理論 σ√(ρ+(1−ρ)/S)")
ax.axhline(C["total"]["floor_Sinf"], ls=":", color="#c0392b",
           label=f"S→∞床(irreducible)={C['total']['floor_Sinf']:.2f}")
ax.axhline(R["single_seed_sigma"], ls=":", color="#7f8c8d", alpha=0.6,
           label=f"単seed σ={R['single_seed_sigma']:.2f}")
for i, s in enumerate(Sm):
    ax.annotate(f"{cum[i]:.3f}", (s, cum[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.set_xlabel("アンサンブル seed 数 S"); ax.set_ylabel("total RMSE (ft)")
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 30]); ax.set_xticklabels([1, 2, 3, 5, 10, 30])
vh = C["total"]["variance_headroom"]
ax.set_title(f"D2(c) S別 実効RMSE  variance headroom(全体)={vh:.2f}ft  "
             f"= 単seed {R['single_seed_sigma']:.2f}→床 {C['total']['floor_Sinf']:.2f}")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "D2_c_S_effective_rmse.png", dpi=130); plt.close(fig)

print("[figs] wrote D2_a / D2_b / D2_c")
