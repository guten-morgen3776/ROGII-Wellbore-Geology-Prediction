"""exp116 図の作成。per_well_metrics.csv と例井から。"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))
TRAIN = os.path.join(ROOT, "input", "train")

r = pd.read_csv(os.path.join(OUT, "per_well_metrics.csv"))
r["absdip"] = r["dip_deg"].abs()


def well_steps(w):
    df = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    return df


# ---------- fig1: a, b の分布 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0, 0].hist(r["a_full"].dropna(), bins=60, color="C0", alpha=.8)
ax[0, 0].axvline(-1, color="r", ls="--", label="a=-1")
ax[0, 0].set_title(f"傾き a (full-well)\n平均{r['a_full'].mean():.3f} 中央{r['a_full'].median():.3f} std{r['a_full'].std():.3f}")
ax[0, 0].legend(); ax[0, 0].set_xlabel("a")

ax[0, 1].hist(r["a_lat"].dropna(), bins=60, color="C1", alpha=.8)
ax[0, 1].axvline(-1, color="r", ls="--", label="a=-1")
ax[0, 1].set_title(f"傾き a (lateral)\n平均{r['a_lat'].mean():.3f} 中央{r['a_lat'].median():.3f} std{r['a_lat'].std():.3f}")
ax[0, 1].legend(); ax[0, 1].set_xlabel("a")

ax[1, 0].hist(r["b_full"].dropna(), bins=60, color="C0", alpha=.8, range=(-0.15, 0.15))
ax[1, 0].axvline(0, color="r", ls="--", label="b=0")
ax[1, 0].set_title(f"切片 b (full-well)\n平均{r['b_full'].mean():.4f} 中央{r['b_full'].median():.4f} std{r['b_full'].std():.4f}")
ax[1, 0].legend(); ax[1, 0].set_xlabel("b (ft/ft)")

ax[1, 1].hist(r["b_lat"].dropna(), bins=60, color="C1", alpha=.8, range=(-0.15, 0.15))
ax[1, 1].axvline(0, color="r", ls="--", label="b=0")
ax[1, 1].set_title(f"切片 b (lateral)\n平均{r['b_lat'].mean():.4f} 中央{r['b_lat'].median():.4f} std{r['b_lat'].std():.4f}")
ax[1, 1].legend(); ax[1, 1].set_xlabel("b (ft/ft)")
fig.suptitle("exp116  dTVT ≈ a·dz + b  の係数分布 (773井)", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_ab_dist.png"), dpi=110)
plt.close(fig)

# ---------- fig2: corr の分布 ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].hist(r["corr_full"].dropna(), bins=60, color="C0", alpha=.8)
ax[0].axvline(-1, color="r", ls="--")
ax[0].set_title(f"corr(dz,dTVT) full-well\n平均{r['corr_full'].mean():.3f} 中央{r['corr_full'].median():.3f}")
ax[0].set_xlabel("corr")
ax[1].hist(r["corr_lat"].dropna(), bins=60, color="C1", alpha=.8)
ax[1].axvline(-1, color="r", ls="--")
ax[1].set_title(f"corr(dz,dTVT) lateral\n平均{r['corr_lat'].mean():.3f} 中央{r['corr_lat'].median():.3f}")
ax[1].set_xlabel("corr")
fig.suptitle("exp116  corr(dz, dTVT) の分布", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_corr_dist.png"), dpi=110)
plt.close(fig)

# ---------- fig3: 理論曲線 corr = -1/sqrt(1+var_ratio) ----------
m = r[["corr_lat", "var_ratio_lat"]].dropna()
m = m[m["var_ratio_lat"] < 30]
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(m["var_ratio_lat"], m["corr_lat"], s=10, alpha=.4, label="井 (lateral)")
xx = np.linspace(0, 30, 300)
ax.plot(xx, -1 / np.sqrt(1 + xx), "r-", lw=2.5, label=r"理論 $-1/\sqrt{1+\mathrm{var}(dEGFDL)/\mathrm{var}(dz)}$")
ax.set_xlabel("var(dEGFDL) / var(dz)  [lateral, per-step]")
ax.set_ylabel("corr(dz, dTVT)")
ax.set_title(f"exp116  corr の -1 からの緩みは分散比で決まる\n観測 vs 理論 の相関 = "
             f"{np.corrcoef(m['corr_lat'], -1/np.sqrt(1+m['var_ratio_lat']))[0,1]:.3f}")
ax.legend(); ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_corr_theory.png"), dpi=110)
plt.close(fig)

# ---------- fig4: dip は b に出る、corr には出ない ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
d = r.dropna(subset=["dip_deg"])
ax[0].scatter(d["absdip"], d["b_full"].abs(), s=10, alpha=.4)
sp = np.corrcoef(d["absdip"].rank(), d["b_full"].abs().rank())[0, 1]
ax[0].set_xlabel("|構造ディップ| (deg, EGFDL傾き)")
ax[0].set_ylabel("|b_full|  (ft/ft)")
ax[0].set_title(f"ディップ→切片 b に直結\nSpearman = {sp:.3f}")
ax[0].grid(alpha=.3)
ax[1].scatter(d["absdip"], d["corr_lat"], s=10, alpha=.4, color="C1")
sp2 = np.corrcoef(d["absdip"].rank(), d["corr_lat"].rank())[0, 1]
ax[1].set_xlabel("|構造ディップ| (deg)")
ax[1].set_ylabel("corr(dz,dTVT) lateral")
ax[1].set_title(f"ディップは corr を緩めない(仮説の訂正)\nSpearman = {sp2:.3f} ≈ 0")
ax[1].grid(alpha=.3)
fig.suptitle("exp116  ディップの署名は『傾き/相関』でなく『切片 b』", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_dip_signature.png"), dpi=110)
plt.close(fig)

# ---------- fig5: 例井 (pos恒等式 + dz-dTVT散布) ----------
# tight: var_ratio 小, loose: var_ratio 大
mm = r.dropna(subset=["var_ratio_lat"])
tight = mm.sort_values("var_ratio_lat").iloc[5]["well"]
loose = mm.sort_values("var_ratio_lat").iloc[-30]["well"]

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for col, (w, tag) in enumerate([(tight, "低分散比(タイト)"), (loose, "高分散比(緩い)")]):
    df = well_steps(w)
    pos = df["TVT"].values + df["Z"].values
    eg = df["EGFDL"].values
    # 上段: pos=TVT+Z と EGFDL+C
    c = np.nanmedian(pos - eg)
    ax[0, col].plot(df["MD"], pos, label="pos = TVT + Z", lw=1.2)
    ax[0, col].plot(df["MD"], eg + c, "r--", label=f"EGFDL + {c:.0f}", lw=1.0)
    ax[0, col].set_title(f"{w} ({tag})\npos=TVT+Z=EGFDL+C 残差std={np.nanstd(pos-eg):.4f}ft")
    ax[0, col].set_xlabel("MD"); ax[0, col].legend()
    # 下段: dz vs dTVT 散布 + fit
    dz = np.diff(df["Z"].values); dtvt = np.diff(df["TVT"].values)
    incl = np.abs(dz) < 0.10  # lateral っぽい step
    ax[1, col].scatter(dz[incl], dtvt[incl], s=6, alpha=.3, label="lateral step")
    a, b = np.polyfit(dz[incl], dtvt[incl], 1)
    cc = np.corrcoef(dz[incl], dtvt[incl])[0, 1]
    xs = np.array([dz[incl].min(), dz[incl].max()])
    ax[1, col].plot(xs, a * xs + b, "r-", lw=2, label=f"fit a={a:.2f} b={b:.3f}")
    ax[1, col].plot(xs, -xs, "k:", lw=1, label="dTVT=-dz")
    # 表示は中央99%に収める(まれな断層的TVT跳びで潰れるのを防ぐ)
    lo, hi = np.percentile(dtvt[incl], [0.5, 99.5])
    pad = 0.25 * (hi - lo) + 0.02
    ax[1, col].set_ylim(lo - pad, hi + pad)
    ax[1, col].set_title(f"corr(dz,dTVT)={cc:.3f}")
    ax[1, col].set_xlabel("dz/dMD"); ax[1, col].set_ylabel("dTVT/dMD"); ax[1, col].legend()
fig.suptitle("exp116  例井: pos恒等式と dz–dTVT 関係", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_examples.png"), dpi=110)
plt.close(fig)

print("saved fig1..fig5")
print("examples: tight=", tight, " loose=", loose)
