"""exp038 figures — CORRECTED (faithful per-well damp). Uses preds_faithful.npz."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from pathlib import Path

HERE = Path(__file__).resolve().parent
z = np.load(HERE / "preds_faithful.npz", allow_pickle=True)
y = z["y"]; well = z["well"].astype(str)
dd = z["dd"]; cloud = z["cloud"]; faith = z["faith"]; sel = z["sel"]; uk = z["uk"]
damp = z["damp_faithful"]; fit_err = z["fit_err"]


def pooled(p):
    return float(np.sqrt(np.mean((np.asarray(p, np.float64) - y) ** 2)))


cgs = float(np.dot(dd, y) / np.dot(dd, dd))

# ---------- Fig 1: standalone — faithful taming works ----------
fig, ax = plt.subplots(figsize=(10, 6))
labels = ["flat\npersistence", "raw dense50\n(untamed)", "dense50\n大域shrink\n(1スカラ)",
          "dense50 +cloud taming★\n(faithful, 本実験)", "cloud_comb\n(tamed plane)"]
vals = [pooled(np.zeros_like(y)), pooled(dd), pooled(cgs * dd), pooled(faith), pooled(cloud)]
colors = ["#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
bars = ax.bar(labels, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_ylabel("単体 pooled RMSE (ft) — 低いほど良い")
ax.set_title("exp038(修正後): dense50 に cloud_comb の taming を忠実移植 → 単体 19.99→12.78\n"
             "per-well damp が効き、大域shrink(13.27)を超え cloud_comb(12.29)に肉薄 = taming は機能する",
             fontsize=11)
ax.set_ylim(0, 22)
plt.tight_layout(); plt.savefig(HERE / "fig1_standalone.png", dpi=130); plt.close()

# ---------- Fig 2: the damp bug + cap sweep ----------
dxy = pd.read_parquet(HERE / "method_preds.parquet")["dxy"].to_numpy(np.float64)
blend = np.exp(-dxy / 40000.0)
damp_broken = np.full_like(dd, 0.2)


def tame(cap=100, dmp=None, ublend=True):
    w = np.ones_like(dd) if dmp is None else dmp.copy()
    if ublend: w = w * blend
    return w * np.clip(dd, -cap, cap)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
groups = ["cap のみ", "cap+damp", "cap+damp+blend★"]
broken = [pooled(tame(dmp=None, ublend=False)), pooled(tame(dmp=damp_broken, ublend=False)),
          pooled(tame(dmp=damp_broken, ublend=True))]
faithv = [pooled(tame(dmp=None, ublend=False)), pooled(tame(dmp=damp, ublend=False)),
          pooled(tame(dmp=damp, ublend=True))]
x = np.arange(3); w = 0.38
a1.bar(x - w/2, broken, w, label="壊れた damp (定数0.2)", color="#d62728")
a1.bar(x + w/2, faithv, w, label="忠実 per-well damp", color="#1f77b4")
for i in range(3):
    a1.text(x[i]-w/2, broken[i]+0.1, f"{broken[i]:.2f}", ha="center", fontsize=9)
    a1.text(x[i]+w/2, faithv[i]+0.1, f"{faithv[i]:.2f}", ha="center", fontsize=9)
a1.set_xticks(x); a1.set_xticklabels(groups); a1.set_ylabel("単体 pooled RMSE (ft)"); a1.set_ylim(0, 19)
a1.axhline(pooled(cgs*dd), ls="--", color="#ff7f0e", label=f"大域shrink {pooled(cgs*dd):.2f}")
a1.set_title("damp駆動の修正: stored dense_rmse(~10932,未除バイアス)→定数0.2に潰れる\n"
             "忠実な fit_err(中央値11.7)で per-well damp が復活し −1ft", fontsize=10)
a1.legend(fontsize=8)
caps = [20, 50, 100, 200, 400, 2000]
a2.plot(caps, [pooled(tame(cap=c, dmp=damp)) for c in caps], "o-", color="#1f77b4", label="忠実 damp")
a2.plot(caps, [pooled(tame(cap=c, dmp=damp_broken)) for c in caps], "o-", color="#d62728", label="壊れ damp(0.2)")
a2.set_xscale("log"); a2.set_xlabel("drift cap (±ft)"); a2.set_ylabel("単体 pooled RMSE (ft)")
a2.set_title("cap スイープ: 忠実 damp 下では cap が効く(底=cap50≈12.67)\n"
             "壊れ damp では tail が既に潰れ cap 無効に見えた(検証で判明)", fontsize=10)
a2.legend(fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "fig2_damp_bug.png", dpi=130); plt.close()

# ---------- Fig 3: the trade-off (standalone vs stack value) ----------
grp = pd.Series(well).map(pd.read_csv(HERE.parent.parent / "EDA" / "typewell_groups.csv")
                          .drop_duplicates("case").set_index("case")["typewell_group"]).fillna(-1).to_numpy()


def insample_gain(feat):
    Xb = np.c_[sel, uk]; cb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    Xt = np.c_[sel, uk, feat]; ct, *_ = np.linalg.lstsq(Xt, y, rcond=None)
    return float(np.sqrt(np.mean((Xb@cb - y)**2)) - np.sqrt(np.mean((Xt@ct - y)**2)))


pts = [("raw dense50", pooled(dd), insample_gain(dd), 0.17, "#d62728"),
       ("faithful tamed★", pooled(faith), insample_gain(faith), 0.43, "#1f77b4"),
       ("cloud_comb", pooled(cloud), insample_gain(cloud), 0.44, "#2ca02c")]
fig, ax = plt.subplots(figsize=(9, 6))
for nm, sa, gain, pno, col in pts:
    ax.scatter(sa, gain, s=220, color=col, zorder=5)
    ax.annotate(f"{nm}\n(P(無利得)={pno:.0%})", (sa, gain),
                textcoords="offset points", xytext=(10, 8), fontsize=9)
ax.axhline(0, color="gray", lw=1)
ax.annotate("", xy=(12.6, 0.003), xytext=(19.8, 0.030),
            arrowprops=dict(arrowstyle="->", color="purple", lw=2))
ax.text(15, 0.022, "taming で\n単体↑ だが\nstack寄与→0", color="purple", fontsize=10)
ax.set_xlabel("単体 pooled RMSE (ft) ← 良い")
ax.set_ylabel("lin2 への in-sample 利得 (ft, 上限)")
ax.set_title("核心: taming は単体を良くするが stack 多様性を殺す\n"
             "生 dense は単体最悪だが stack 寄与最大(只しP=17%で噪声内)。"
             "忠実 taming すると UK と冗長化し寄与≈0", fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(HERE / "fig3_tradeoff.png", dpi=130); plt.close()

# ---------- Fig 4: decisive stack with bootstrap CI ----------
# (numbers from corrected_analysis bootstrap, 2000x group-resample)
fig, ax = plt.subplots(figsize=(9, 5.5))
names = ["lin2 base\n[selPF, UK]", "+raw dense", "+faithful\ntamed★", "+cloud_comb"]
gains = [0.0, 0.0316, 0.0002, 0.0004]      # in-sample gains
ci_lo = [0.0, -0.0371, -0.0027, -0.0040]
ci_hi = [0.0, 0.0916, 0.0036, 0.0048]
pno = ["", "17%", "43%", "44%"]
cols = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c"]
xs = np.arange(4)
ax.bar(xs, gains, color=cols)
err = np.array([[g - lo for g, lo in zip(gains, ci_lo)], [hi - g for g, hi in zip(gains, ci_hi)]])
ax.errorbar(xs[1:], gains[1:], yerr=err[:, 1:], fmt="none", ecolor="black", capsize=5)
for i in range(1, 4):
    ax.text(xs[i], ci_hi[i] + 0.004, f"P(無利得)\n{pno[i]}", ha="center", fontsize=9)
ax.axhline(0, color="black", lw=1)
ax.set_xticks(xs); ax.set_xticklabels(names)
ax.set_ylabel("lin2 への利得 (ft) + 95% bootstrap CI\n(正=改善)")
ax.set_title("決定的検証(修正後): 生産stack lin2(offset-UK-k4を含む)への寄与\n"
             "どの offset 変種も CI が0を跨ぎ信頼利得なし。忠実 taming dense は完全に冗長(≈0)", fontsize=11)
plt.tight_layout(); plt.savefig(HERE / "fig4_decisive.png", dpi=130); plt.close()

print("saved fig1..fig4 (corrected)")
print(f"  standalone: raw {pooled(dd):.2f} | shrink {pooled(cgs*dd):.2f} | "
      f"faithful tamed {pooled(faith):.2f} | cloud {pooled(cloud):.2f}")
