"""
exp110 — 推論結果の可視化
最良構成 (local IDWトレンド + γon λ=0.3 + shared MLP + k_feat=8) を fold0 train で学習し、
fold0 の hold-out (val) 井の評価ゾーン予測を NK / UK-on-5fold / flat / 真TVT で重ね描き。

出力:
  viz_predictions.png   … 代表6井の TVT(MD) 軌跡 (NK/UK/flat/真値, PS点)
  viz_scatter.png       … val 全井の per-well RMSE 散布 (NK vs UK, vs flat)
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import KFold

import nk_common as C
from nk_data import NKContext
from nk_train import train_full_nk
from nk_predict import predict_well_nk, predict_well_uk

dev = C.get_device()
files = C.train_files()
folds = list(KFold(5, shuffle=True, random_state=0).split(range(len(files))))
tr, va = folds[0]
tr_files = [files[i] for i in tr]

print(f"[viz] device={dev}  train-fold={len(tr)}  val={len(va)}")
ctx = NKContext(tr_files, k_feat=8, trend_mode="local", m_trend=48, verbose=True)
model = train_full_nk(ctx, mode="shared", lam=0.3, epochs=12, lr=1e-3, device=dev, seed=0, verbose=True)

ref, cloud, _ = C.build_reference(tr_files)
vgm = C.load_partA_vgm()

recs = []
for i in va:
    f = files[i]; w = C.well_id(f)
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"]).reset_index(drop=True)
    nk = predict_well_nk(df, ctx, model, dev)
    uk = predict_well_uk(df, w, ref, cloud, vgm)
    if nk is None or uk is None:
        continue
    nkp, anchor, kn = nk; ukp, _, _ = uk; ev = ~kn
    if ev.sum() == 0:
        continue
    true = df.TVT.values
    recs.append(dict(w=w, df=df, kn=kn, anchor=anchor, nkp=nkp, ukp=ukp,
                     nk=C.rmse(nkp[ev], true[ev]), uk=C.rmse(ukp[ev], true[ev]),
                     flat=C.rmse(np.full(ev.sum(), anchor), true[ev]), nev=int(ev.sum())))
print(f"[viz] predicted {len(recs)} val wells")

# ---- 代表6井: NK rmse 分位点 (best/25/50/75/worst) + UKが最も勝つ井 ----
recs.sort(key=lambda r: r["nk"])
n = len(recs)
pick = [recs[0], recs[n // 4], recs[n // 2], recs[3 * n // 4],
        min(recs, key=lambda r: r["nk"] - r["uk"]),    # NK が最も勝つ井
        max(recs, key=lambda r: r["nk"] - r["uk"])]    # UK が最も勝つ井
seen = set(); pick = [r for r in pick if not (r["w"] in seen or seen.add(r["w"]))][:6]

fig, axes = plt.subplots(2, 3, figsize=(19, 10))
for ax, r in zip(axes.ravel(), pick):
    df = r["df"]; kn = r["kn"]; ev = ~kn
    md = df.MD.values; true = df.TVT.values
    ps = md[np.where(kn)[0][-1]]
    ax.plot(md, true, color="k", lw=1.6, label="真TVT", zorder=5)
    ax.plot(md[ev], r["nkp"][ev], color="crimson", lw=1.4, label=f"NK予測 ({r['nk']:.1f})")
    ax.plot(md[ev], r["ukp"][ev], color="royalblue", lw=1.4, label=f"UK予測 ({r['uk']:.1f})")
    ax.plot(md[ev], np.full(ev.sum(), r["anchor"]), color="gray", ls="--", lw=1.1,
            label=f"flat ({r['flat']:.1f})")
    ax.axvline(ps, color="green", ls=":", lw=1.3, label="PS点")
    ax.axvspan(md.min(), ps, color="green", alpha=0.05)
    yv = np.concatenate([true[ev], r["nkp"][ev], r["ukp"][ev], [r["anchor"]]])
    lo, hi = np.percentile(yv, [1, 99])           # NK スパイクで潰れないよう robust
    pad = (hi - lo) * 0.18 + 1
    ax.set_xlim(ps - 0.12 * (md.max() - ps), md.max())
    ax.set_ylim(hi + pad, lo - pad)               # invert (深いTVTを下に)
    ax.set_title(f"{r['w']}  (eval {r['nev']}pt)", fontsize=10)
    ax.set_xlabel("MD (ft)"); ax.set_ylabel("TVT (ft)")
    ax.legend(fontsize=8, loc="best")
fig.suptitle("exp110 Neural Kriging 推論結果 (fold0 val) — NK=local+γon+shared+k8 / UK-on-5fold / flat persistence",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("viz_predictions.png", dpi=110)
print("[viz] wrote viz_predictions.png")

# ---- per-well RMSE 散布 (NK vs UK) ----
nk = np.array([r["nk"] for r in recs]); uk = np.array([r["uk"] for r in recs])
flat = np.array([r["flat"] for r in recs])
fig2, ax = plt.subplots(1, 2, figsize=(14, 6))
lim = max(nk.max(), uk.max()) * 1.05
ax[0].scatter(uk, nk, s=14, alpha=0.5, color="purple")
ax[0].plot([0, lim], [0, lim], "k--", lw=1)
ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
ax[0].set_xlabel("UK per-well RMSE (ft)"); ax[0].set_ylabel("NK per-well RMSE (ft)")
ax[0].set_title(f"per-well RMSE: NK vs UK (val {len(recs)}井)\nNK勝ち {int((nk<uk).sum())} / UK勝ち {int((uk<nk).sum())}")
for lab, arr, col in [("NK", nk, "crimson"), ("UK", uk, "royalblue"), ("flat", flat, "gray")]:
    ax[1].hist(np.clip(arr, 0, 40), bins=40, histtype="step", lw=1.8, label=f"{lab} (中央値 {np.median(arr):.1f})", color=col)
ax[1].set_xlabel("per-well RMSE (ft, clip40)"); ax[1].set_ylabel("井数")
ax[1].set_title("per-well RMSE 分布"); ax[1].legend()
fig2.suptitle("exp110 fold0 val: NK(local+γon+k8) vs UK-on-5fold vs flat", fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.95])
fig2.savefig("viz_scatter.png", dpi=110)
print("[viz] wrote viz_scatter.png")
print(f"[viz] fold0 val pooled-ish: NK_med={np.median(nk):.2f} UK_med={np.median(uk):.2f} flat_med={np.median(flat):.2f}")
