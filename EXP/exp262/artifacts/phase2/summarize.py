import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262")
from common import setup_japanese_font
setup_japanese_font()

R = {
 "full773": {
   "yiyu_upf_level_base": 7.5745, "yiyu_sg_prop": 7.4536, "yiyu_delta": -0.1209,
   "our_honest_excludeself1_sg_prop": 8.2973, "our_honest_delta": +0.7228,
   "our_leaky_excludeself0_sg_prop": 7.4543, "our_leaky_delta": -0.1202,
   "repro_residual_vs_yiyu": 7.4543-7.4536,
   "our_full249_base_sg_prop": 8.4110, "full249_base": 7.8770,
 },
 "smoke60_alpha_sweep_full249": {
   "anchor": 6.8514,
   "0.64": 7.8566, "0.45": 7.2779, "0.30": 6.9756, "0.15": 6.8301,
   "0.64_leak": 7.6119,
 },
 "smoke60_other": {
   "upf_level_anchor": 6.7678, "upf_a0.64": 7.5480, "upf_a0.30": 6.8111,
   "exp249_anchor": 6.7239, "exp249_a0.30": 6.6958,
   "yiyu_sg_prop_on_same60": 7.1469, "yiyu_delta_on_same60": +0.3791,
 },
 "alpha_is_pure_scalar": {"max_abs_dev_vs_scalar_pred": 2.62e-6, "corr": 1.0000000000},
}
json.dump(R, open("artifacts/phase2/phase2_summary.json","w"), indent=2)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

a = axes[0]
lbl = ["yiyu\n(leak)", "我々\nleak有", "我々\nhonest"]
val = [7.4536, 7.4543, 8.2973]
c = ["#888", "#d1495b", "#2e86ab"]
a.bar(lbl, val, color=c)
a.axhline(7.5745, ls="--", c="k", lw=1.2, label="base upf_level 7.5745")
for i, v in enumerate(val): a.text(i, v+0.03, f"{v:.4f}", ha="center", fontsize=10)
a.set_ylim(7.2, 8.5); a.set_ylabel("sg_prop RMSE (ft)")
a.set_title("773井 同一base(upf_level)/同一α=0.64\nleak を合わせると 0.0007ft で再現")
a.legend(fontsize=8)

a = axes[1]
al = [0.15, 0.30, 0.45, 0.64]
sg = [6.8301, 6.9756, 7.2779, 7.8566]
a.plot(al, sg, "o-", color="#2e86ab", label="honest (EXCLUDE_SELF=1)")
a.plot([0.64], [7.6119], "s", ms=9, color="#d1495b", label="leak (EXCLUDE_SELF=0)")
a.axhline(6.8514, ls="--", c="k", lw=1.2, label="anchor full249 6.8514")
a.set_xlabel("apply_ramped_move の α"); a.set_ylabel("sg_prop RMSE (ft)")
a.set_title("60井 α掃引: α→0 で anchor に収束するだけ\n(α は move の純スカラー倍 corr=1.0000000000)")
a.legend(fontsize=8)

a = axes[2]
x = np.arange(2); w = 0.35
a.bar(x-w/2, [+0.3791, -0.1209], w, label="yiyu", color="#888")
a.bar(x+w/2, [+0.7802, +0.7228], w, label="我々 honest", color="#2e86ab")
a.axhline(0, c="k", lw=1)
a.set_xticks(x); a.set_xticklabels(["先頭60井\n(易しい部分集合)", "773井フル"])
a.set_ylabel("Δ sg_prop − base (ft)  下が良い")
a.set_title("★60井では yiyu も悪化(+0.379)\n= 60井は本件の検証に使えない")
a.legend(fontsize=8)

fig.suptitle("exp262 Phase2: sg_prop 劣化の正体 = surface prior の自井リーク", fontsize=13)
fig.tight_layout()
fig.savefig("artifacts/phase2/phase2_sgprop.png", dpi=130)
print("saved")
