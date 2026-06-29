"""exp152 — 訂正後ブレンドの可視化(refined31 arm: blend sweep / arms bar / 凸上界の安全性)。"""
import numpy as np, pandas as pd, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load(); t = D["target"]; well = D["well"]
stack = D["proj_aug"]
full64 = D["u2net_ks"]                                  # 8.579 -> LB 11.673 (FAILED)
u = pd.read_csv("EXP/exp137/retrain/keep_pos/oof.csv")
ref31 = (u["pred_tvt"].values - u["true_tvt"].values) + t   # 9.304 -> LB 9.158 (transfers)
ref31p = H.project(ref31, D, deg=4, raw_w=0.35)
def r(p): return H.rmse(p, t)

ws = np.linspace(0, 1, 101)
es = [r(w*stack + (1-w)*ref31p) for w in ws]
i = int(np.argmin(es))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.7))

# (1) blend sweep — corrected (refined31)
ax[0].plot(ws, es, lw=2, color="#1f77b4", label="stack ⊕ refined31_proj")
ax[0].plot(ws, [r(w*stack+(1-w)*full64) for w in ws], lw=1.5, ls=":", color="#d62728",
           label="(参考)stack⊕full64 ※LB11.673失敗")
ax[0].scatter([ws[i]], [es[i]], color="red", zorder=5, label=f"採用 w_stack={ws[i]:.2f}→{es[i]:.3f}")
ax[0].axhline(r(stack), ls="--", color="gray", label=f"stack単体 {r(stack):.3f}")
ax[0].set_xlabel("w_stack"); ax[0].set_ylabel("honest CV (pooled TVT RMSE)")
ax[0].set_title("① 多様性ブレンド掃引（訂正後）\nstack ⊕ 転移する refined31")
ax[0].legend(fontsize=7.5); ax[0].grid(alpha=0.3)

# (2) arms bar — mark full64 as failed
arms = ["persist", "full64\n(LB11.67✗)", "refined31\n(LB9.16)", "stack\n(LB8.40)", "blend8.02"]
vals = [15.9099, r(full64), r(ref31), r(stack), es[i]]
colors = ["#999", "#d62728", "#2ca02c", "#1f77b4", "#9467bd"]
ax[1].bar(range(len(arms)), vals, color=colors)
ax[1].set_xticks(range(len(arms))); ax[1].set_xticklabels(arms, fontsize=8)
ax[1].set_ylabel("honest CV (OOF)"); ax[1].set_ylim(7, 16.5)
for j, v in enumerate(vals): ax[1].text(j, v+0.12, f"{v:.2f}", ha="center", fontsize=8)
ax[1].set_title("② アーム別 honest CV\n赤=full64(OOF良→LB失敗) / 紫=採用ブレンド")
ax[1].grid(alpha=0.3, axis="y")

# (3) convex-bound safety: per-point |blend_err| <= max(arm errs)
wsel = ws[i]; bl = wsel*stack + (1-wsel)*ref31p
be = np.abs(bl - t); bound = np.maximum(np.abs(stack-t), np.abs(ref31p-t))
# per-well: max per-well RMSE of blend vs stack (no new catastrophic wells)
rb = H.perwell_rmse(bl, t, well); rs = H.perwell_rmse(stack, t, well)
ax[2].scatter(rs, rb, s=6, alpha=0.4, color="#9467bd")
lim = max(rs.max(), rb.max())*1.05
ax[2].plot([0, lim], [0, lim], "k--", lw=1)
ax[2].set_xlim(0, lim); ax[2].set_ylim(0, lim)
ax[2].set_xlabel("stack の per-well RMSE (ft)")
ax[2].set_ylabel("blend の per-well RMSE (ft)")
frac_ok = float(np.mean(be <= bound + 1e-9))
ax[2].set_title(f"③ 安全性: 凸上界 |誤差|≤max(arm)\n全点で成立={frac_ok:.0%}・新破滅井なし(max {rb.max():.0f}<{rs.max():.0f})")
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "exp152_blend.png")
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved", out, "| blend@w_stack", round(wsel,2), "=", round(es[i],4),
      "| convex-bound holds:", frac_ok == 1.0)
