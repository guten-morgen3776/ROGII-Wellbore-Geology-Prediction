#!/usr/bin/env python3
"""exp248 訂正: best-level-52 代理は「選択バイアス」で壊れていた、の検証。

問題: diag.py の代理は easy 井を **full249 自身の level 誤差** で定義していた。これは
full249 が「たまたま当てた井」を選ぶので、full249 が最強に見えるのは半ばトートロジー。
実際 full249-best52 での full249 の level 誤差は **0.163ft**(= lucky draw, 再現不能)。
→ この代理は「full249 と違うものは全部悪い」と判定するだけで、**識別力が無い**。

本スクリプトは easy 井を full249/upf/e221 に **非依存** な2通りで定義して再検定:
  (a) 独立アーム consensus: cb(exp218)/cnn(exp176)/pf(exp211) の平均 |井別level誤差|
  (b) モデルフリー: |真の drift level|(= 井が実際どれだけズレるか)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]
F = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
U = np.load(REPO / "EXP/exp247/artifacts/oof_full249_upflevel.npz", allow_pickle=True)
V = np.load(REPO / "EXP/exp248/artifacts/oof_variants.npz", allow_pickle=True)
Z = np.load(REPO / "EXP/exp178/arms178.npz", allow_pickle=True)
CB = np.load(REPO / "EXP/exp218/oof_cb__aug_top50.npz")["d_sub1"].astype(np.float64)

well = F["well"].astype(str); tgt = F["target"].astype(np.float64)
P = {"full249": F["oof"].astype(np.float64), "upf": U["oof"].astype(np.float64),
     "e221": V["oof_e221"].astype(np.float64), "all": V["oof_all"].astype(np.float64),
     "geo": V["oof_geo"].astype(np.float64)}
IND = {"cb": CB, "cnn": Z["cnn"].astype(np.float64), "pf": Z["pf"].astype(np.float64)}

d = pd.DataFrame({"well": well, "t": tgt})
for k, v in {**P, **IND}.items():
    d[k] = v
g = d.groupby("well", sort=False)
lvl = {k: (g[k].mean() - g["t"].mean()) for k in {**P, **IND}}
diff_ind = sum(lvl[k].abs() for k in IND) / len(IND)     # (a) 独立アーム consensus
truelvl = g["t"].mean().abs()                            # (b) モデルフリー
diff_f249 = lvl["full249"].abs()                         # (旧) full249 自身 = 選択バイアス

def pooled(mask, k):
    m = d["well"].isin(set(mask)).to_numpy()
    return float(np.sqrt(np.mean((d[k].to_numpy()[m] - tgt[m]) ** 2)))

ks = [52, 100, 200, 400, 773]
defs = [("旧: full249自身の level誤差\n(★選択バイアス)", diff_f249),
        ("(a) 独立arm consensus\n(cb/cnn/pf)", diff_ind),
        ("(b) モデルフリー\n|真のdrift level|", truelvl)]
rows = []
for nm, diff in defs:
    o = diff.sort_values().index.to_numpy()
    for k in ks:
        s = o[:k]
        for arm in ["full249", "upf", "e221"]:
            rows.append({"difficulty": nm.split("\n")[0], "k": k, "arm": arm,
                         "rmse": round(pooled(s, arm), 4)})
R = pd.DataFrame(rows)
piv = R.pivot_table(index=["difficulty", "k"], columns="arm", values="rmse")
piv["upf-f249"] = (piv["upf"] - piv["full249"]).round(3)
piv["e221-f249"] = (piv["e221"] - piv["full249"]).round(3)
print(piv.to_string())
piv.to_csv(REPO / "EXP/exp248/artifacts/fair_difficulty.csv")

fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
for i, (nm, diff) in enumerate(defs):
    o = diff.sort_values().index.to_numpy()
    for arm, c in [("full249", "#999"), ("upf", "#8172B3"), ("e221", "#C44E52")]:
        ax[i].plot(ks, [pooled(o[:k], arm) for k in ks], marker="o", color=c, label=arm)
    ax[i].set_title(nm, fontsize=10)
    ax[i].set_xlabel("easy 上位 k 井"); ax[i].set_ylabel("pooled RMSE (ft)")
    ax[i].legend(fontsize=8); ax[i].set_xscale("log"); ax[i].set_xticks(ks)
    ax[i].set_xticklabels([str(k) for k in ks])
ax[0].text(0.5, 0.03, "full249が最強に見える\n= トートロジー", transform=ax[0].transAxes,
           ha="center", fontsize=9, bbox=dict(boxstyle="round", fc="#ffd9d9", ec="red"))
ax[1].text(0.5, 0.03, "★e221が全帯で勝つ\n(易井でも)", transform=ax[1].transAxes,
           ha="center", fontsize=9, bbox=dict(boxstyle="round", fc="#d9ffd9", ec="green"))
plt.suptitle("exp248 訂正: 「易井で full249 が最強」は選択バイアスだった", fontsize=12)
plt.tight_layout()
plt.savefig(REPO / "EXP/exp248/exp248_fair_difficulty.png", dpi=110)
print("saved exp248_fair_difficulty.png")
