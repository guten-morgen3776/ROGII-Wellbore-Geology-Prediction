"""exp229 idea1 — 3アーム(exp207 base / both / ruler)の総括図。"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
WELLS = {w["wid"]: w for w in joblib.load(HERE.parent.parent / "exp204" / "gr_features_cache.pkl")}
ARMS = [("exp207 base", HERE.parent.parent / "exp207" / "oof_raw.npz", "#4C72B0"),
        ("案1-A both",  HERE / "oof_reanchor_both_raw.npz", "#DD8452"),
        ("案1 ruler",   HERE / "oof_reanchor_ruler_raw.npz", "#C44E52")]
BANDS = [(0, 8), (8, 12), (12, 18), (18, 999)]


def load(p):
    d = np.load(p, allow_pickle=True)
    wid, pred, true, n = d["wid"].astype(str), d["pred"].astype(float), d["true"].astype(float), d["n"].astype(int)
    o = np.concatenate([[0], np.cumsum(n)])
    sse = np.array([np.sum((pred[o[i]:o[i+1]] - true[o[i]:o[i+1]]) ** 2) for i in range(len(wid))])
    amt = np.array([np.sqrt(np.mean((pred[o[i]:o[i+1]] - WELLS[w]["last_tvt"]) ** 2)) for i, w in enumerate(wid)])
    exc = np.array([np.sqrt(np.mean((true[o[i]:o[i+1]] - WELLS[w]["last_tvt"]) ** 2)) for i, w in enumerate(wid)])
    return wid, n, sse, amt, exc


base_wid, n, sse_b, amt_b, exc_b = load(ARMS[0][1])
rmse_base_well = np.sqrt(sse_b / n)

fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))

# (a) standalone + 本線6アーム drop-in
dro = {t: json.load(open(HERE / f"dropin_{t}.json")) for t in ("both", "ruler")}
labels = ["exp207\nbase", "案1-A\nboth", "案1\nruler"]
sa = [11.3089, 12.0786, 11.9258]
dp = [7.4325, dro["both"]["dropin"]["safe"]["proj_new"], dro["ruler"]["dropin"]["safe"]["proj_new"]]
x = np.arange(3)
a2 = ax[0].twinx()
ax[0].bar(x - 0.2, sa, 0.4, color=[c for _, _, c in ARMS], alpha=.55, label="standalone CV")
a2.plot(x + 0.2, dp, "o-", color="k", ms=9, lw=2, label="★本線6アーム drop-in (safe)")
for i, (s, d) in enumerate(zip(sa, dp)):
    ax[0].text(i - 0.2, s + .05, f"{s:.3f}", ha="center", fontsize=9)
    a2.text(i + 0.2, d + .012, f"{d:.4f}", ha="center", fontsize=9, fontweight="bold")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set(ylabel="standalone honest CV (ft)", ylim=(10.8, 12.5), title="(a) ★判定: 両変種とも全軸で悪化")
a2.set(ylabel="6アーム drop-in safe (ft)", ylim=(7.40, 7.60))
a2.axhline(7.4325, color="k", ls=":", lw=.8)
ax[0].legend(loc="upper left", fontsize=8); a2.legend(loc="lower right", fontsize=8)

# (b) 帯別 Δ(base 比)
w = 0.35
for k, (nm, p, c) in enumerate(ARMS[1:]):
    _, _, sse_a, _, _ = load(p)
    ds = []
    for lo, hi in BANDS:
        m = (rmse_base_well >= lo) & (rmse_base_well < hi)
        ds.append(np.sqrt(sse_a[m].sum()/n[m].sum()) - np.sqrt(sse_b[m].sum()/n[m].sum()))
    ax[1].bar(np.arange(4) + (k - .5) * w, ds, w, color=c, label=nm)
    for i, d in enumerate(ds):
        ax[1].text(i + (k - .5) * w, d + (.06 if d > 0 else -.14), f"{d:+.2f}", ha="center", fontsize=8)
ax[1].axhline(0, c="k", lw=.8)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels([f"[{lo},{hi})\nn={((rmse_base_well>=lo)&(rmse_base_well<hi)).sum()}井" for lo, hi in BANDS])
ax[1].set(ylabel="Δ RMSE vs base (ft, −=改善)", xlabel="難易度帯(base の井別 RMSE)",
          title="(b) 帯別再配分: 動く井は改善、易/平坦井を破壊")
ax[1].legend(fontsize=8)

# (c) スタック全体からの脱相関 ρ
keys = ["pf", "hgb", "cnn", "pers", "hmm"]
rb = dro["both"]["rho_warp_base"]
ax[2].bar(np.arange(5) - .27, [rb[k] for k in keys], .27, color="#4C72B0", label="exp207 base")
ax[2].bar(np.arange(5), [dro["both"]["rho_warp_new"][k] for k in keys], .27, color="#DD8452", label="案1-A both")
ax[2].bar(np.arange(5) + .27, [dro["ruler"]["rho_warp_new"][k] for k in keys], .27, color="#C44E52", label="案1 ruler")
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(keys)
ax[2].set(ylabel="ρ(warp 残差, 他アーム残差)", title="(c) ★死因: 脱相関の崩壊(pers +0.12 が最大)")
ax[2].legend(fontsize=8)

# (d) under-warp(縮み)は直っていない
for nm, p, c in ARMS:
    _, _, _, amt, exc = load(p)
    a, b = np.polyfit(exc, amt, 1)
    xs = np.linspace(0, exc.max(), 50)
    ax[3].plot(xs, a * xs + b, color=c, lw=2, label=f"{nm}: {a:.3f}·x + {b:.2f}")
ax[3].plot([0, exc_b.max()], [0, exc_b.max()], "k--", lw=1, label="理想(縮みなし)")
ax[3].scatter(exc_b, amt_b, s=6, alpha=.15, color="#4C72B0")
ax[3].set(xlabel="max_exc(真に動くべき量, ft)", ylabel="warp_amt(予測が動いた量, ft)",
          title="(d) under-warp は直らない(傾きはむしろ低下)")
ax[3].legend(fontsize=8)

plt.tight_layout(); plt.savefig(HERE / "fig_idea1_summary.png", dpi=120); plt.close()
print("-> fig_idea1_summary.png")
