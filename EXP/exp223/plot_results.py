"""exp223 結果グラフ: HMM vs PF の per-well RMSE 散布 + pooled バー + 誤差相関。"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "cv773_hmm.npz"), allow_pickle=True)
true, hmm, pf, per = d["true"], d["hmm"], d["pf"], d["per"]
rw_hmm, rw_pf = d["rw_hmm"], d["rw_pf"]
n = d["n"]


def pooled(p):
    return float(np.sqrt(np.mean((p - true) ** 2)))


blend = 0.5 * hmm + 0.5 * pf
vals = {"persist": pooled(per), "PF(exp160)": pooled(pf), "HMM": pooled(hmm),
        "blend50": pooled(blend)}
res_corr = np.corrcoef(hmm - true, pf - true)[0, 1]
rw_corr = np.corrcoef(rw_hmm, rw_pf)[0, 1]

fig, ax = plt.subplots(1, 3, figsize=(17, 5))

# 1. pooled bars
ks = list(vals.keys())
b = ax[0].bar(ks, [vals[k] for k in ks], color=["#bbb", "#5a8", "#a58", "crimson"])
for i, k in enumerate(ks):
    ax[0].text(i, vals[k] + 0.05, f"{vals[k]:.2f}", ha="center", fontsize=10)
ax[0].set_ylabel("pooled RMSE (ft)")
ax[0].set_title("773フル honest CV")
ax[0].grid(alpha=.25, axis="y")

# 2. per-well RMSE scatter HMM vs PF
ax[1].scatter(rw_pf, rw_hmm, s=8, alpha=.35, color="purple")
lim = max(rw_pf.max(), rw_hmm.max()) * 1.02
ax[1].plot([0, lim], [0, lim], color="gray", ls=":", lw=1)
ax[1].set_xlabel("PF(exp160) per-well RMSE (ft)")
ax[1].set_ylabel("HMM per-well RMSE (ft)")
ax[1].set_title(f"per-well: 同じ井で失敗?  corr={rw_corr:.2f}")
ax[1].grid(alpha=.25)

# 3. residual (error) scatter — blend律速
idx = np.random.RandomState(0).choice(len(true), size=min(8000, len(true)), replace=False)
ax[2].scatter((pf - true)[idx], (hmm - true)[idx], s=4, alpha=.15, color="teal")
L = 40
ax[2].plot([-L, L], [-L, L], color="gray", ls=":", lw=1)
ax[2].axhline(0, color="k", lw=.5); ax[2].axvline(0, color="k", lw=.5)
ax[2].set_xlim(-L, L); ax[2].set_ylim(-L, L)
ax[2].set_xlabel("PF error (pred-true, ft)")
ax[2].set_ylabel("HMM error (pred-true, ft)")
ax[2].set_title(f"残差相関 ρ={res_corr:.2f}  (ブレンド利得の律速)")
ax[2].grid(alpha=.25)

plt.tight_layout()
out = os.path.join(HERE, "exp223_hmm_vs_pf.png")
plt.savefig(out, dpi=120)
print("saved", out)
print({k: round(v, 4) for k, v in vals.items()},
      "res_corr", round(float(res_corr), 4), "rw_corr", round(float(rw_corr), 4))
