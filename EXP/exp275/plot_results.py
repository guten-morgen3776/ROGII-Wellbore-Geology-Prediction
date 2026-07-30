#!/usr/bin/env python3
"""exp275 — fold揃え4アームブレンド(geo)の重み・CV・脱相関を misaligned(exp265)と対比可視化."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "weights_geo.json"))
arms = d["arm_order"]                       # full249/warp/hmm/sdf
labels = ["full249", "WARP", "HMM", "SDF"]

fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6))

# (1) 重み比較
x = np.arange(len(arms)); w = 0.38
wm = np.array(d["misaligned"]["w_opt"]); wg = np.array(d["geo_aligned"]["w_opt"])
ax[0].bar(x - w/2, wm, w, color="#4C72B0", label=f"misaligned exp265 (CV {d['misaligned']['cv_opt']:.4f})", alpha=.85)
ax[0].bar(x + w/2, wg, w, color="#C0392B", label=f"geo-aligned exp275 (CV {d['geo_aligned']['cv_opt']:.4f})", alpha=.85)
for i in range(len(arms)):
    ax[0].text(i - w/2, wm[i]+0.006, f"{wm[i]:.3f}", ha="center", fontsize=8.5)
    ax[0].text(i + w/2, wg[i]+0.006, f"{wg[i]:.3f}", ha="center", fontsize=8.5)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set_ylabel("最適重み"); ax[0].set_ylim(0, 0.5)
ax[0].set_title("重みは fold を揃えてもほぼ不動\n(SDF が僅かに ↑、full249 が僅かに ↓)", fontsize=12)
ax[0].legend(fontsize=8.5, loc="upper center")

# (2) pooled CV + fold別(geo-aligned)
pf = d["geo_per_fold"]
fids = sorted(pf, key=int)
ax[1].bar([f"fold{f}" for f in fids], [pf[f] for f in fids], color="#C0392B", alpha=.7)
for i, f in enumerate(fids):
    ax[1].text(i, pf[f]+0.05, f"{pf[f]:.2f}", ha="center", fontsize=9)
ax[1].axhline(d["geo_aligned"]["cv_round"], color="#C0392B", ls="-", lw=1.5,
              label=f"geo-aligned pooled {d['geo_aligned']['cv_round']:.4f}")
ax[1].axhline(d["misaligned"]["cv_opt"], color="#4C72B0", ls="--", lw=1.5,
              label=f"misaligned exp265 {d['misaligned']['cv_opt']:.4f}")
ax[1].set_ylabel("773 CV [ft]"); ax[1].set_ylim(0, 9)
ax[1].set_title(f"geo-aligned ブレンドの fold別 CV\npooled {d['geo_aligned']['cv_round']:.4f}"
                f"(misaligned +{d['geo_aligned']['cv_opt']-d['misaligned']['cv_opt']:.4f})", fontsize=12)
ax[1].legend(fontsize=9)

# (3) 脱相関(誤差 Pearson): misaligned → geo
corr = d["corr"]
pairs = list(corr.keys())
cm = [corr[p]["misaligned"] for p in pairs]
cg = [corr[p]["geo"] for p in pairs]
y = np.arange(len(pairs))
ax[2].barh(y - 0.2, cm, 0.4, color="#4C72B0", label="misaligned", alpha=.85)
ax[2].barh(y + 0.2, cg, 0.4, color="#C0392B", label="geo-aligned", alpha=.85)
ax[2].set_yticks(y); ax[2].set_yticklabels([p.replace("full249", "f249") for p in pairs], fontsize=8.5)
ax[2].invert_yaxis()
ax[2].set_xlabel("アーム誤差の Pearson 相関")
ax[2].set_title("脱相関はほぼ不変(揃えると僅かに↑)\n=misaligned は脱相関を微過大評価していた", fontsize=12)
ax[2].legend(fontsize=9, loc="lower right"); ax[2].grid(alpha=0.3, axis="x")

plt.suptitle("exp275 — exp265 の4アームブレンドを全アーム geo_kmeans fold に揃えて重み取り直し",
             fontsize=13, y=1.02)
plt.tight_layout()
out = HERE / "exp275_geo_aligned_blend.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
