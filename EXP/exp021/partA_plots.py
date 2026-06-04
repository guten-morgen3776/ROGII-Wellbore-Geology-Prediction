"""exp021 — figures for the variogram / anisotropy study (saved as PNG)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import partA_variogram as PA
from geostat import MODELS

ref, clouds = PA.build()
rng = np.random.default_rng(0)
sample = rng.choice(ref.index.values, size=min(PA.N_SAMPLE, len(ref)), replace=False)
FORMS = PA.FORMS

# ---------- Fig 1: omnidirectional residual vs raw (trend signature) ----------
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for ax, c in zip(axes.ravel(), FORMS):
    lagR, gR, cntR = PA.accumulate(c, True, ref, clouds, sample)
    lagW, gW, cntW = PA.accumulate(c, False, ref, clouds, sample)
    mR = cntR > 0; mW = cntW > 0
    ax.plot(lagR[mR], gR[mR], "o-", color="C0", label="residual (UK)")
    ax.plot(lagW[mW], gW[mW], "s--", color="C3", label="raw field (OK)")
    # fitted residual model
    from json import load
    fit = load(open(HERE / "partA_variogram.json"))["forms"][c]["resid_fit"]
    hh = np.linspace(1, lagR[mR].max(), 200)
    ax.plot(hh, MODELS[fit["model"]](hh, fit["c0"], fit["c"], fit["a"]),
            "-", color="C0", alpha=0.4, lw=3,
            label=f"fit {fit['model']} (effR~{(3*fit['a'] if fit['model']=='exp' else fit['a']):.0f}ft)")
    ax.axvspan(468, 1292, color="gray", alpha=0.12)
    ax.set_title(c); ax.set_ylabel("semivariance γ(h)"); ax.legend(fontsize=7)
    ax.text(0.97, 0.05, "shaded = K=3 well-spacing band", transform=ax.transAxes,
            ha="right", fontsize=6, color="gray")
for ax in axes[-1]:
    ax.set_xlabel("lag h (ft)")
fig.suptitle("exp021 Fig1 — RAW field grows unbounded (trend ⇒ OK mismatched) vs "
             "residual sills (UK). Residual structured (nugget/sill≈0.26) at well-spacing band.",
             fontsize=11)
fig.tight_layout(); fig.savefig(HERE / "fig1_omni_resid_vs_raw.png", dpi=110)
print("wrote fig1_omni_resid_vs_raw.png")

# ---------- Fig 2: directional residual variograms (anisotropy + pair counts) ----------
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
colors = {30: "C0", 75: "C1", 120: "C2", 165: "C3"}
for ax, c in zip(axes.ravel(), FORMS):
    for az in PA.AZ:
        lag, g, cnt = PA.accumulate(c, True, ref, clouds, sample, azimuth=az)
        m = cnt > 0
        ax.plot(lag[m], g[m], "o-", color=colors[az], ms=3,
                label=f"az {az:.0f}° (n={int(cnt.sum()/1e3)}k)")
    ax.axvspan(468, 1292, color="gray", alpha=0.12)
    ax.set_title(c); ax.set_ylabel("γ(h)"); ax.legend(fontsize=7)
for ax in axes[-1]:
    ax.set_xlabel("lag h (ft)")
fig.suptitle("exp021 Fig2 — Directional residual variograms. az120°(along-well) has ~5× pairs & "
             "low γ (dense smooth within-well points); az30°(cross-well, where targets sit) sparse/noisy.\n"
             "Apparent anisotropy is a SAMPLING artifact of the ~120° well alignment, not geology "
             "(major axis flips across the 6 conformable formations).", fontsize=10)
fig.tight_layout(); fig.savefig(HERE / "fig2_directional_anisotropy.png", dpi=110)
print("wrote fig2_directional_anisotropy.png")

# ---------- Fig 3: CV summary ----------
res = {"plane\n(exp004)": 12.2930, "OK": 12.1058, "OKa": 14.3991, "UK": 10.8638, "UKa": 11.0425}
fig, ax = plt.subplots(figsize=(8, 5))
names = list(res); vals = [res[n] for n in names]
bars = ax.bar(names, vals, color=["#888", "#d62728", "#8c564b", "#2ca02c", "#98df8a"])
ax.axhline(12.2919, ls="--", color="k", lw=1, label="exp004 plane 12.292")
ax.axhline(15.9099, ls=":", color="gray", lw=1, label="flat 15.910")
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.05, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylabel("pooled RMSE (ft) — full 773 CV, lower better")
ax.set_ylim(10, 16.5)
ax.set_title("exp021 Fig3 — UK ≪ OK (trend matters); UK −1.43ft vs plane; anisotropy hurts")
ax.legend()
fig.tight_layout(); fig.savefig(HERE / "fig3_cv_summary.png", dpi=110)
print("wrote fig3_cv_summary.png")
