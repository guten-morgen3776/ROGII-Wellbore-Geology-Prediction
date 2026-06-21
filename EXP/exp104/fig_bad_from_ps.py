import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
wid = P["wid"]; md_from_ps = P["md_from_ps"]; err_fin = P["err_fin"]

order = np.argsort(wid, kind="stable")
wid_s = wid[order]; md_s = md_from_ps[order]; ef_s = err_fin[order]
uniq, starts = np.unique(wid_s, return_index=True)
ends = np.append(starts[1:], len(wid_s))
rows = []
for w, a, b in zip(uniq, starts, ends):
    md = md_s[a:b]; ef = ef_s[a:b]
    md0, md1 = md.min(), md.max()
    af = np.abs(ef[md <= md0+100]).mean()
    al = np.abs(ef[md >= md1-100]).mean()
    rmse = np.sqrt(np.mean(ef**2))
    rows.append((w, af, al, rmse))
D = pd.DataFrame(rows, columns=["wid","af100","al100","rmse"]).set_index("wid")

fig, ax = plt.subplots(1, 2, figsize=(13,5.5))

# scatter first100 vs last100, color by rmse
sc = ax[0].scatter(D["af100"], D["al100"], c=D["rmse"], cmap="viridis", s=14, alpha=.7)
ax[0].axvline(3, color="r", ls="--", lw=1, label="|first100|=3ft threshold")
ax[0].set_xlabel("|err_fin| first100ft"); ax[0].set_ylabel("|err_fin| last100ft")
ax[0].set_xlim(0,22); ax[0].set_title("各wellの初期誤差 vs 末端誤差")
plt.colorbar(sc, ax=ax[0], label="rmse_fin")
ax[0].legend()

# top-15 worst rmse: stacked first vs last
top = D.sort_values("rmse", ascending=False).head(15)
x = np.arange(len(top))
ax[1].bar(x-0.2, top["af100"], width=0.4, label="|first100|", color="tab:blue")
ax[1].bar(x+0.2, top["al100"], width=0.4, label="|last100|", color="tab:orange")
ax[1].axhline(3, color="r", ls="--", lw=1)
ax[1].set_xticks(x); ax[1].set_xticklabels(top.index, rotation=90, fontsize=7)
ax[1].set_ylabel("|err_fin| (ft)")
ax[1].set_title("最悪rmse上位15井: ほぼ末端breakaway型(first100小)")
ax[1].legend()

plt.tight_layout()
plt.savefig("EXP/exp104/fig_bad_from_ps.png", dpi=110)
print("saved")
