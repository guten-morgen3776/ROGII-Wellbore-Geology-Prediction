"""exp099 図2 — 利得の正体(stacking arm)・gating信号・直交性。saved artifactsから再構成(重い再学習なし)。"""
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SOFT = ["seed_spread", "particle_std_mean", "gr_sens_ens", "resamp_frac",
        "gr_resid_ens", "gr_shift_mean", "loglik_mean", "neff_mean"]

# --- データ(直交性・gating はlive, isolation はhonest 773 log値)
ab = np.load(ROOT / "EXP/exp093/analysis_bundle.npz", allow_pickle=True)
ro = np.load(ROOT / "EXP/exp099/readout_oof.npz", allow_pickle=True)
t, d41, sub75 = ab["target"], ab["d41"], ab["sub75"]
rM1 = ro["d_readout"]
assert np.max(np.abs(t - ro["target"])) < 1e-6
def rmse(p): return float(np.sqrt(np.mean((p - t) ** 2)))
def stack(cols):
    A = np.column_stack(cols); w, *_ = np.linalg.lstsq(A, t, rcond=None); return rmse(A @ w)
r2, r3 = stack([d41, sub75]), stack([d41, sub75, rM1])
ec_41 = np.corrcoef(rM1 - t, d41 - t)[0, 1]
ec_75 = np.corrcoef(rM1 - t, sub75 - t)[0, 1]

g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet", columns=["well", "target"]).to_pandas()
g["step"] = g.groupby("well", sort=False).cumcount()
pfx = pd.read_parquet(ROOT / "EXP/exp099/pf_step_features.parquet")
pfx["step"] = pfx.groupby("well", sort=False).cumcount()
df = g.merge(pfx, on=["well", "step"], how="left")
pf_err = np.abs((df["pf_ens_pred"] - df["last_tvt"]).values - df["target"].values)
gate = {c: np.corrcoef(df[c].values, pf_err)[0, 1] for c in SOFT}

fig, axs = plt.subplots(1, 3, figsize=(18, 5.3))

# ① isolation
ax = axs[0]
labels = ["M0\n幾何", "M0+軟診断\nのみ", "M0+pf_ens_d\n(PF予測)", "M1\n幾何+PF全部"]
vals = [10.372, 10.333, 9.495, 9.417]
cols = ["#999", "#bdbdbd", "#4caf50", "#2e7d32"]
b = ax.bar(range(4), vals, color=cols)
for bb, v in zip(b, vals):
    ax.text(bb.get_x() + bb.get_width()/2, v + 0.03, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10)
ax.set_ylim(9.0, 10.7); ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("honest pooled RMSE [ft] (773)")
ax.set_title("① 利得の正体: ほぼ全て『PF予測=stacking arm』\n軟診断のみは M0 とほぼ同じ(≒null)", fontsize=11, fontweight="bold")
ax.grid(alpha=0.25, axis="y")

# ② gating
ax = axs[1]
items = sorted(gate.items(), key=lambda kv: kv[1])
names = [k for k, _ in items]; rs = [v for _, v in items]
cc = ["#c0504d" if n == "seed_spread" else ("#ff9800" if n == "particle_std_mean" else "#999") for n in names]
ax.barh(range(len(names)), rs, color=cc)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("corr( 特徴 , |PF誤差| )")
ax.set_title("② gating信号: seed_spread のみ実在(r=0.37)\nGR尤度系(loglik/gr_resid/gr_sens)は≒0", fontsize=11, fontweight="bold")
ax.grid(alpha=0.25, axis="x")

# ③ orthogonality
ax = axs[2]
labels3 = ["d41+sub75\n(最良2本)", "+readout\n(3本目)"]
vals3 = [r2, r3]
b = ax.bar(range(2), vals3, color=["#2196f3", "#4caf50"])
for bb, v in zip(b, vals3):
    ax.text(bb.get_x() + bb.get_width()/2, v + 0.003, f"{v:.3f}", ha="center", fontweight="bold", fontsize=11)
ax.set_ylim(8.0, 8.30); ax.set_xticks(range(2)); ax.set_xticklabels(labels3, fontsize=9)
ax.set_ylabel("honest pooled RMSE [ft]")
ax.set_title(f"③ 直交性: 最良ブレンドへ +readout は Δ{r3-r2:+.3f}\n(readout↔arms 相関 {ec_41:.2f}/{ec_75:.2f} = 大半は既存部分空間)", fontsize=11, fontweight="bold")
ax.grid(alpha=0.25, axis="y")

fig.tight_layout(); fig.savefig(ROOT / "EXP/exp099/fig2_anatomy.png", dpi=130); plt.close(fig)
print(f"orthogonality: 2-arm={r2:.4f} 3-arm={r3:.4f} Δ={r3-r2:+.4f}")
print(f"err corr readout↔d41={ec_41:.3f} ↔sub75={ec_75:.3f}")
print("gating:", {k: round(v, 3) for k, v in gate.items()})
print("saved fig2_anatomy.png")
