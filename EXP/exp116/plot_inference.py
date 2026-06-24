"""exp116: 提出手法の推論(予測)結果の可視化。
手法: TVT_pred = TVT(PS) - c*(ΔZ - b*dN), b=近傍K80 掘削方位D·u (LOO), c=0.6。
fig14: 誤差分位ごとの代表井で 予測/真/persistence の TVT vs MD。
fig15: 全井サマリー(per-well RMSE method vs persistence + 改善ヒスト)。
"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))
TRAIN = os.path.join(ROOT, "input", "train")
C = 0.6

# 近傍掘削方位 b は estimation_accuracy.csv の b_pred80(LOO) を使用
acc = pd.read_csv(os.path.join(OUT, "estimation_accuracy.csv")).set_index("case")
bpred = acc["b_pred80"].to_dict()

# 全井: 予測/真/persistence, per-well RMSE
recs = []
store = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in bpred:
        continue
    df = pd.read_csv(f)
    md, Z, TVT, TI = df.MD.values, df.Z.values, df.TVT.values, df.TVT_input.values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0:
        continue
    ps = np.where(known)[0][-1]
    tps, zps, mps = TVT[ps], Z[ps], md[ps]
    b = bpred[case]
    pred = tps - C * ((Z[ev] - zps) - b * (md[ev] - mps))
    true = TVT[ev]
    rmse_m = float(np.sqrt(np.mean((pred - true) ** 2)))
    rmse_p = float(np.sqrt(np.mean((tps - true) ** 2)))
    recs.append(dict(case=case, rmse_m=rmse_m, rmse_p=rmse_p, b=b, n=int(ev.sum())))
    store[case] = dict(md=md, TVT=TVT, TI=TI, ev=ev, ps=ps, tps=tps, zps=zps, mps=mps,
                       Z=Z, pred=pred, b=b)

R = pd.DataFrame(recs).sort_values("rmse_m").reset_index(drop=True)
print(f"n wells {len(R)}  pooled RMSE method={np.sqrt((R['rmse_m']**2*R['n']).sum()/R['n'].sum()):.3f}")

# ---------- fig14: 誤差分位の代表井 ----------
pcts = [10, 25, 40, 55, 70, 85, 95, 99]
idxs = [int(np.clip(round(p / 100 * (len(R) - 1)), 0, len(R) - 1)) for p in pcts]
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for axx, p, ix in zip(axes.ravel(), pcts, idxs):
    case = R.loc[ix, "case"]; s = store[case]
    ps = s["ps"]; ev = s["ev"]
    lo = max(0, ps - 400)                   # 既知の lead-in を少し表示
    mdk = s["md"][lo:ps + 1]; tk = s["TI"][lo:ps + 1]
    mde = s["md"][ev]; te = s["TVT"][ev]
    axx.plot(mdk, tk, color="k", lw=1.0, alpha=.5, label="既知 TVT_input")
    axx.plot(mde, te, color="k", lw=1.6, label="真 TVT")
    axx.plot(mde, s["pred"], color="#2ca02c", lw=1.4, label="exp116 予測")
    axx.axhline(s["tps"], color="#7f7f7f", ls="--", lw=1.1, label="persistence")
    axx.axvline(s["mps"], color="b", ls=":", lw=1, alpha=.6)
    axx.set_title(f"{case}  p{p}\nmethod {R.loc[ix,'rmse_m']:.1f} / persist {R.loc[ix,'rmse_p']:.1f}ft  b={s['b']:+.3f}",
                  fontsize=10)
    axx.set_xlabel("MD"); axx.set_ylabel("TVT")
    axx.legend(fontsize=7)
fig.suptitle("exp116 推論結果: 予測 TVT vs 真 TVT vs persistence (誤差分位 p10〜p99 の代表井, LOO)", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig14_inference_examples.png"), dpi=110)
plt.close(fig)
print("saved fig14_inference_examples.png  examples:", [R.loc[i, "case"] for i in idxs])

# ---------- fig15: 全井サマリー ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
imp = R["rmse_p"] - R["rmse_m"]            # 正=method が persistence より良い
sc = ax[0].scatter(R["rmse_p"], R["rmse_m"], s=12, c=imp, cmap="RdYlGn", vmin=-6, vmax=6, alpha=.7)
lim = [0, max(R["rmse_p"].max(), R["rmse_m"].max())]
ax[0].plot(lim, lim, "k--", lw=1, label="y=x (改善なし)")
ax[0].set_xlabel("per-well RMSE  persistence (ft)")
ax[0].set_ylabel("per-well RMSE  exp116 (ft)")
ax[0].set_title(f"(a) 井別 RMSE: 対角線下=改善\nmethod が良い井 {int((imp>0).mean()*100)}% / 悪い井 {int((imp<0).mean()*100)}%")
ax[0].legend(); plt.colorbar(sc, ax=ax[0], label="persist−method (ft, 正=改善)")
ax[1].hist(imp, bins=60, color="#2ca02c", alpha=.8)
ax[1].axvline(0, color="k", ls=":")
ax[1].axvline(imp.median(), color="r", lw=1.5, label=f"中央 {imp.median():+.2f}ft")
ax[1].set_xlabel("per-well 改善 (persist − method, ft)")
ax[1].set_ylabel("井数")
ax[1].set_title(f"(b) 井別改善分布\n平均 {imp.mean():+.2f}ft (正=persistence より良い)")
ax[1].legend()
fig.suptitle("exp116 推論サマリー(773 train LOO): persistence 15.91 → 12.15", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig15_inference_summary.png"), dpi=110)
plt.close(fig)
print(f"saved fig15_inference_summary.png  井別改善 中央{imp.median():+.2f} 平均{imp.mean():+.2f}  改善井率{(imp>0).mean():.2f}")
