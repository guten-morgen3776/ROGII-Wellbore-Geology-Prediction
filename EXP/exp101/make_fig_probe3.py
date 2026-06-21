"""exp101 PROBE3 summary figure: GR LEVEL-registration of pos (=TVT+Z).

Reads probe3_summary_seg80.csv + per-combo CSVs (FULL 773) and draws 4 panels:
  (A) |resid| median vs prior-window for 3 modes, oracle vs persist families
  (B) GR-RMS vs persistence-baseline RMS (does GR beat flat persistence?)
  (C) residual histogram: blind vs oracle-w2 vs persist-w10
  (D) misfit floor vs misfit_at_hat (aliasing: argmin fits a wrong offset better)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = 80
S = pd.read_csv(os.path.join(HERE, f"probe3_summary_seg{SEG}.csv"), index_col=0)

fig, ax = plt.subplots(2, 2, figsize=(15, 11))
colors = {"pos": "#1f77b4", "tvt": "#d62728", "tvt_shape": "#2ca02c"}

# ---- (A) |resid| median vs prior window ----
a = ax[0, 0]
for mode in ("pos", "tvt", "tvt_shape"):
    for fam, ls, mk in (("oracle", "-", "o"), ("persist", "--", "s")):
        sub = S[(S["mode"] == mode) & (S["family"] == fam)].copy()
        if len(sub) == 0:
            continue
        sub["pw"] = sub["prior"].apply(lambda v: 40.0 if str(v) == "blind" else float(v))
        sub = sub.sort_values("pw")
        a.plot(sub["pw"], sub["resid_med"], ls, marker=mk, color=colors[mode],
               label=f"{mode} ({fam})", alpha=0.85)
a.set_xlabel("事前分布の探索半幅 [ft]  (40=blind)")
a.set_ylabel("|pos_hat - pos_true| 中央値 [ft]")
a.set_title("(A) GRレベル合わせ: 事前が緩いほど誤差大\noracle中心(真値)=GRの天井 / persist中心=GRの実力", fontsize=11)
a.legend(fontsize=8, ncol=1); a.grid(alpha=0.3)

# ---- (B) GR-RMS vs persistence baseline (persist family only) ----
b = ax[0, 1]
sub = S[S["family"] == "persist"].copy()
sub["pw"] = sub["prior"].astype(float)
for mode in ("pos", "tvt", "tvt_shape"):
    ss = sub[sub["mode"] == mode].sort_values("pw")
    b.plot(ss["pw"], ss["resid_rms"], "-o", color=colors[mode], label=f"{mode} GR後")
pbl = sub[sub["mode"] == "pos"].sort_values("pw")
b.plot(pbl["pw"], pbl["persist_rms"], "k--", lw=2.2, label="persistenceのみ(GR無)")
b.set_xlabel("事前分布の探索半幅 [ft]")
b.set_ylabel("RMS 残差 [ft]")
b.set_title("(B) GRはflat persistenceを超えない\n緩い窓ではGRが正しいアンカーを壊し悪化", fontsize=11)
b.legend(fontsize=8); b.grid(alpha=0.3)

# ---- (C) residual histograms (mode=tvt_shape) ----
c = ax[1, 0]
def _load(tag):
    p = os.path.join(HERE, f"probe3_{tag}_seg{SEG}.csv")
    return pd.read_csv(p)["resid"].values if os.path.exists(p) else np.array([])
for tag, lab, col in (("tvt_shape_oracle_wblind", "blind argmin (±40)", "#888888"),
                      ("tvt_shape_oracle_w2", "oracle事前 ±2ft (GRの天井)", "#2ca02c"),
                      ("tvt_shape_persist_w10", "persist事前 ±10ft (GRの実力)", "#d62728")):
    r = _load(tag)
    if len(r):
        c.hist(np.clip(r, -30, 30), bins=80, histtype="step", lw=1.8,
               color=col, label=f"{lab}  med|r|={np.median(np.abs(r)):.1f}", density=True)
c.axvline(0, color="k", lw=0.6)
c.set_xlabel("残差 hat - true [ft]")
c.set_ylabel("密度")
c.set_title("(C) 残差分布: 盲目argminは発散(多峰)\noracleは尖るがpersist実力は広い", fontsize=11)
c.legend(fontsize=8); c.grid(alpha=0.3)

# ---- (D) misfit floor vs at_hat (aliasing) ----
d = ax[1, 1]
sub = S[S["family"] == "oracle"].copy()
sub["pw"] = sub["prior"].apply(lambda v: 40.0 if str(v) == "blind" else float(v))
for mode in ("pos", "tvt", "tvt_shape"):
    ss = sub[sub["mode"] == mode].sort_values("pw")
    d.plot(ss["pw"], ss["floor_med"], "-o", color=colors[mode], label=f"{mode} floor(真値)")
    d.plot(ss["pw"], ss["at_hat_med"], "--s", color=colors[mode], alpha=0.55,
           label=f"{mode} at_hat(推定)")
d.set_xlabel("探索半幅 [ft]")
d.set_ylabel("GR ミスフィット [API]")
d.set_title("(D) エイリアス: 緩い窓では『誤位置』のGR適合が真値より良い\n(at_hat<floor)=GR単独で絶対測位不可", fontsize=11)
d.legend(fontsize=7, ncol=1); d.grid(alpha=0.3)

fig.suptitle("exp101 PROBE3 — GRはpos(=TVT+Z)のLEVELを合わせるが、良い事前がある時のみ。"
             "flat persistenceを単独で超えない(エイリアス壁) / FULL 773井 seg80ft", fontsize=13, y=1.00)
fig.tight_layout()
p = os.path.join(HERE, "fig_probe3_level_registration.png")
fig.savefig(p, dpi=130, bbox_inches="tight")
print("saved", p)
