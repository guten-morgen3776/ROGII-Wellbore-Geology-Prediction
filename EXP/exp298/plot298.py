"""exp298 作図 — exp298_summary.png"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"
sys.path.insert(0, str(E))

R = json.loads((ART / "blend298.json").read_text())
H = json.loads((ART / "hist_diag_s42.json").read_text())

fig, ax = plt.subplots(2, 3, figsize=(19, 10))

# A: fold0 エポック曲線
h = H["hist"]["0"]
ep = [r["epoch"] for r in h]
va = [r.get("val_rmse") for r in h]
tl = [r["train_loss"] for r in h]
a = ax[0, 0]
a.plot(ep, va, "o-", color="#c0392b", label="val RMSE (fold0)")
a.axhline(va[-1], ls=":", color="#c0392b")
a.set_xlabel("epoch"); a.set_ylabel("val RMSE (ft)")
a.set_title("A. fold0 エポック診断 — ep11以降は平坦\n(完走値 %.4f を採用。best-over-epochs は使わない)" % va[-1])
a2 = a.twinx(); a2.plot(ep, tl, "s--", color="#7f8c8d", ms=3, alpha=.6, label="train loss")
a2.set_ylabel("train loss (deep supervision 和)", color="#7f8c8d")
a.legend(loc="upper right", fontsize=9); a.grid(alpha=.3)

# B: standalone
a = ax[0, 1]
sa = R["standalone"]
keys = ["modelb441", "modelb", "tabm", "c354", "u2net", "sdf", "m2", "hmm", "warp"]
vals = [sa[k] for k in keys]
cols = ["#e74c3c" if k == "u2net" else "#95a5a6" for k in keys]
a.barh(range(len(keys)), vals, color=cols)
for i, v in enumerate(vals):
    a.text(v + .05, i, f"{v:.4f}", va="center", fontsize=9)
a.set_yticks(range(len(keys))); a.set_yticklabels(keys); a.invert_yaxis()
a.set_xlabel("773 honest CV (ft)"); a.set_xlim(0, max(vals) * 1.15)
a.set_title("B. アーム単体性能\n(赤 = 本 exp の U2Net421)")
a.grid(alpha=.3, axis="x")

# C: ρ_level
a = ax[0, 2]
rl = R["rho_level"]["u2net"]
ks = [k for k in ["modelb441", "modelb", "tabm", "c354", "sdf", "m2", "hmm", "warp"]]
vs = [rl[k] for k in ks]
a.barh(range(len(ks)), vs, color=["#c0392b" if v > .9 else "#2980b9" for v in vs])
for i, v in enumerate(vs):
    a.text(v + .01, i, f"{v:.3f}", va="center", fontsize=9)
a.set_yticks(range(len(ks))); a.set_yticklabels(ks); a.invert_yaxis()
a.axvline(0.98, color="k", ls="--", lw=1)
a.text(0.98, len(ks) - .3, " 撤退基準 0.98", fontsize=8)
a.set_xlim(0, 1.05); a.set_xlabel("ρ_level (井別 level offset の相関)")
a.set_title("C. U2Net の脱相関度")
a.grid(alpha=.3, axis="x")

# D: ラダー(情報量)
a = ax[1, 0]
bases = ["V5", "F6", "B1"]
x = np.arange(len(bases)); w = .27
b_cv = [R["summary"][b]["base"] for b in bases]
n_cv = [R["summary"][b]["uninformative"] for b in bases]
u_cv = [R["summary"][b]["plus_u2net"] for b in bases]
a.bar(x - w, b_cv, w, label="base", color="#95a5a6")
a.bar(x, n_cv, w, label="+無情報アーム(基準)", color="#f39c12")
a.bar(x + w, u_cv, w, label="+U2Net421", color="#c0392b")
for i in range(len(bases)):
    a.text(x[i] + w, u_cv[i] - .04, f"{u_cv[i]:.4f}", ha="center", fontsize=9, color="w")
    a.text(x[i], n_cv[i] - .04, f"{n_cv[i]:.4f}", ha="center", fontsize=9, color="w")
    a.text(x[i] - w, b_cv[i] - .04, f"{b_cv[i]:.4f}", ha="center", fontsize=9, color="w")
a.set_xticks(x); a.set_xticklabels([f"{b}\n({len(R['blend'][b]['arms'])}arm)" for b in bases])
a.set_ylabel("773 honest CV (ft)"); a.set_ylim(min(u_cv) - .25, max(b_cv) + .12)
a.set_title("D. ラダー — ★判定は「無情報アーム基準」との差\n(exp294 §13-5: 無情報1本で +0.0245 悪化する)")
a.legend(fontsize=9); a.grid(alpha=.3, axis="y")

# E: 情報量 vs 見かけ
a = ax[1, 1]
app = [R["summary"][b]["apparent"] for b in bases]
inf = [R["summary"][b]["information"] for b in bases]
a.bar(x - .18, app, .36, label="見かけ (vs base)", color="#7f8c8d")
a.bar(x + .18, inf, .36, label="★情報量 (vs 無情報基準)", color="#c0392b")
for i in range(len(bases)):
    a.text(x[i] - .18, app[i], f"{app[i]:+.4f}", ha="center",
           va="top" if app[i] < 0 else "bottom", fontsize=9)
    a.text(x[i] + .18, inf[i], f"{inf[i]:+.4f}", ha="center",
           va="top" if inf[i] < 0 else "bottom", fontsize=9)
a.axhline(0, color="k", lw=1)
a.axhline(-0.0132, color="b", ls="--", lw=1); a.text(2.3, -0.0132, " −MDE", fontsize=8, color="b")
a.set_xticks(x); a.set_xticklabels(bases); a.set_ylabel("ΔCV (ft、負が改善)")
a.set_title("E. 土台が強いほど取り分が減るか(P7)")
a.legend(fontsize=9); a.grid(alpha=.3, axis="y")

# F: S1 井別 dsse スクリーン
a = ax[1, 2]
pw = pd.read_csv(ART / "per_well298.csv")
ratio = pw["rmse_u2net"] / pw["rmse_modelb"].clip(lower=1e-9)
a.scatter(pw["rmse_modelb"], pw["rmse_u2net"], s=8, alpha=.5,
          c=np.where(ratio >= 2, "#c0392b", "#2980b9"))
lim = max(pw["rmse_modelb"].max(), pw["rmse_u2net"].max()) * 1.05
a.plot([0, lim], [0, lim], "k-", lw=1)
a.plot([0, lim], [0, 2 * lim], "r--", lw=1, label="2倍悪化ライン")
a.set_xlim(0, lim); a.set_ylim(0, lim)
a.set_xlabel("ModelB421 の井別 RMSE (ft)"); a.set_ylabel("U2Net421 の井別 RMSE (ft)")
a.set_title("F. S1 スクリーン — 破滅井の有無(exp144 の再来チェック)\n"
            f"u2net {R['S1']['u2net']['n_ge_2']}井 vs 対照 sdf {R['S1']['sdf']['n_ge_2']}井 "
            f"/ 773(絶対破綻はどちらも {R['S1']['u2net']['n_abs_ge_20ft_and_modelb_lt_10']}井)")
a.legend(fontsize=9); a.grid(alpha=.3)

plt.suptitle("exp298 — SCA-U2Net(421列・系列 conv)を第8アームとして線形層に置く", fontsize=15)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(E / "exp298_summary.png", dpi=110)
print("saved", E / "exp298_summary.png")
