import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
wid = P["wid"]; h = P["h"]; ef = P["err_fin"]; el = P["err_flat"]
eucl = P["eucl"]

df = pd.DataFrame({"wid": wid, "h": h, "ef": ef, "el": el, "eucl": eucl})
intr = df[df["h"] < 0].copy()
print("total eval pts:", len(df), " interior pts:", len(intr),
      " frac interior:", round(len(intr)/len(df), 4))

def rmse(x): return float(np.sqrt(np.mean(x**2)))
g = intr.groupby("wid")
pw = g.apply(lambda s: pd.Series({
    "n": len(s),
    "rmse_fin": rmse(s["ef"].values),
    "rmse_flat": rmse(s["el"].values),
    "mean_eucl": s["eucl"].mean(),
    "mean_absh": s["h"].abs().mean(),
}), include_groups=False)
pw["gain"] = pw["rmse_flat"] - pw["rmse_fin"]
print("wells with interior pts:", len(pw))

pw["q"] = pd.qcut(pw["rmse_flat"], 4, labels=["easy","q2","q3","hard"])
qg = pw.groupby("q", observed=True)["gain"].mean()
print("\n=== unweighted per-well gain by flat-difficulty quartile (analyst recipe) ===")
print(qg.round(3).to_string())
print("easy:", round(qg["easy"],3), " hard:", round(qg["hard"],3))
print("frac wells final<flat (interior):", round((pw["gain"]>0).mean(),4))

print("\n=== point-weighted pooled gain by quartile ===")
merged = intr.merge(pw[["q"]], left_on="wid", right_index=True)
for q in ["easy","q2","q3","hard"]:
    sub = merged[merged["q"]==q]
    rf = rmse(sub["ef"].values); rl = rmse(sub["el"].values)
    print(f"{q}: n={len(sub)} pooled_flat={rl:.3f} pooled_fin={rf:.3f} gain={rl-rf:.3f}")

print("\n=== confound correlations (per-well, interior) ===")
print("corr(rmse_flat, mean_eucl) :", round(pw["rmse_flat"].corr(pw["mean_eucl"]),3))
print("corr(rmse_flat, mean_absh) :", round(pw["rmse_flat"].corr(pw["mean_absh"]),3))
print("corr(gain,      rmse_flat) :", round(pw["gain"].corr(pw["rmse_flat"]),3))
print("corr(gain,      mean_eucl) :", round(pw["gain"].corr(pw["mean_eucl"]),3))
print("corr(gain,      mean_absh) :", round(pw["gain"].corr(pw["mean_absh"]),3))

def resid(y, x):
    x1 = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(x1, y, rcond=None)[0]
    return y - x1 @ b
ry = resid(pw["gain"].values, pw["mean_eucl"].values)
rx = resid(pw["rmse_flat"].values, pw["mean_eucl"].values)
print("partial corr(gain,flat | eucl):", round(float(np.corrcoef(ry, rx)[0,1]),3))
ry2 = resid(pw["gain"].values, pw["mean_absh"].values)
rx2 = resid(pw["rmse_flat"].values, pw["mean_absh"].values)
print("partial corr(gain,flat | absh):", round(float(np.corrcoef(ry2, rx2)[0,1]),3))

near = pw[pw["mean_eucl"] <= pw["mean_eucl"].median()].copy()
near["q2flat"] = pd.qcut(near["rmse_flat"], 4, labels=["easy","q2","q3","hard"])
ng = near.groupby("q2flat", observed=True)["gain"].mean()
print("\n=== gain by flat-quartile, WITHIN near-eucl half (control eucl) ===")
print(ng.round(3).to_string())

fig, ax = plt.subplots(1,2, figsize=(11,4.2))
ax[0].bar(range(4), qg.values, color="steelblue")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(qg.index)
ax[0].axhline(0, color="k", lw=.8)
ax[0].set_title("内挿gain (flat-fin) by flat難易度四分位")
ax[0].set_ylabel("gain ft")
ax[1].scatter(pw["rmse_flat"], pw["gain"], s=6, alpha=.3)
ax[1].axhline(0, color="r", lw=.8)
ax[1].set_xlabel("interior flat RMSE"); ax[1].set_ylabel("gain")
ax[1].set_title(f"gain vs flat難易度 r={pw['gain'].corr(pw['rmse_flat']):.2f}")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_interior_gain.png", dpi=110)
print("\nsaved fig")
