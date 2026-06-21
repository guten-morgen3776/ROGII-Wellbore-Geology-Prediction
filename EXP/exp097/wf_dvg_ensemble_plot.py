#!/usr/bin/env python
"""Plot ensemble-outcome evidence for exp097 ensemble_outcome step."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
m = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_ensemble_merged.csv")
cmap = {"good": "tab:green", "easy_over": "tab:orange", "diverge": "tab:red"}
col = m["mode"].map(cmap)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].scatter(m["sum_abs_motion"], m["pf_rmse"], c=col, alpha=0.7)
ax[0].set_xlabel("sum_abs_motion (dip-error drift)")
ax[0].set_ylabel("pf_rmse (32-seed ensemble)")
ax[0].set_title("dip-error magnitude (sp=+0.60)")

ax[1].scatter(m["med_gsens"], m["pf_rmse"], c=col, alpha=0.7)
ax[1].set_xlabel("med_gsens (GR positional sensitivity)")
ax[1].set_ylabel("pf_rmse")
ax[1].set_title("GR sensitivity (sp=+0.02, ~null)")

ax[2].scatter(m["corr_eff"], m["pf_rmse"], c=col, alpha=0.7)
ax[2].set_xlabel("corr_eff (frac dip-drift GR cancelled)")
ax[2].set_ylabel("pf_rmse")
ax[2].set_title("GR corrective efficacy (sp=-0.39)")

handles = [plt.Line2D([0], [0], marker="o", ls="", color=cmap[k], label=k)
           for k in ["good", "easy_over", "diverge"]]
ax[0].legend(handles=handles, fontsize=8)
fig.suptitle("exp097 ensemble_outcome: dip-error primary, gsens ~null (32-seed pf_rmse)")
fig.tight_layout()
fig.savefig(f"{BASE}/EXP/exp097/ensemble_outcome.png", dpi=120)
print("saved EXP/exp097/ensemble_outcome.png")
