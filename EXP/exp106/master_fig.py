"""exp106 master図(敵対検証で訂正後)— 地層面推定誤差の正体
①マスター軸=PSアンカーからの距離(eucl): 誤差はアンカーで~0→距離で滑らかに増大。
  「データ直近でも8.7ft(nugget床)」は交絡(dist_nnとeuclは直交)→データ＆アンカー双方近傍なら1.4ft。
②誤差は『滑らか』(高周波nuggetでない): 隣接差0.06ft/ft。nugget(坑井間不一致~8ft)は per-well レベルオフセットとして現れる。
③クロスウェル不一致(=地層面のズレ): robust σ~6-8ft(mean推定の15ftはテール過大)。これがlevel offsetの源で offset井から復元不能。
④局所粗さは無効(Sp0.011)/ クリギングσは平均は当たるがテール過信。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
P = np.load(HERE / "exp106_point.npz", allow_pickle=True)
eg = P["err_geo"]; d = P["dist_nn"]; eucl = P["eucl"]; ks = P["krige_sd"]; rough = P["roughness"]
wid = P["wid"]; md = P["md_from_ps"]
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# ① マスター軸 = PSアンカーからの距離
a = ax[0, 0]
eb = np.array([0, 100, 300, 600, 1000, 2000, 3000, 4000, 6000, 1e9])
ec = [(eb[i] + eb[i + 1]) / 2 for i in range(len(eb) - 1)]
rg = [np.sqrt(np.mean(eg[(eucl >= eb[i]) & (eucl < eb[i + 1])] ** 2)) if ((eucl >= eb[i]) & (eucl < eb[i + 1])).sum() > 50 else np.nan for i in range(len(eb) - 1)]
a.plot([min(c, 7000) for c in ec], rg, "o-", color="tab:red", label="RMS|地層面誤差| vs PS距離")
a.scatter([30], [np.sqrt(np.mean(eg[d < 50] ** 2))], s=80, c="purple", zorder=5,
          label="dist_nn<50のみ=8.7ft (交絡!)")
a.scatter([30], [np.sqrt(np.mean(eg[(d < 50) & (eucl < 200)] ** 2))], s=80, c="green", zorder=5,
          label="dist_nn<50 & eucl<200=1.4ft")
a.set(title="① マスター軸=PSアンカーからの距離(eucl)\n誤差はアンカーで~0(0.77ft)→距離で滑らかに増大(14ft)。\n『データ近傍でも8.7ft』はeucl交絡(dist_nn⊥eucl, corr0.04)",
      xlabel="PSアンカーからの距離 eucl (ft)", ylabel="RMS|地層面誤差| (ft)"); a.legend(fontsize=8); a.grid(alpha=.3)

# ② 滑らか(高周波nuggetでない)+ 代表井の誤差曲線
a = ax[0, 1]
df = pd.DataFrame({"w": wid, "e": eg, "md": md})
# 代表井をいくつか(誤差中規模)
wstat = df.groupby("w").e.agg(["mean", "count"])
pick = wstat[(wstat["count"] > 1500)].reindex(wstat[(wstat["count"] > 1500)]["mean"].abs().sort_values().index)
sample = list(pick.index[len(pick)//2-2:len(pick)//2+1]) + list(pick.index[-2:])
for w in sample[:5]:
    s = df[df.w == w].sort_values("md")
    a.plot(s.md, s.e, lw=1, alpha=.8)
a.axhline(0, color="k", lw=.5)
a.set(title="② 誤差は坑井に沿って『滑らか』(高周波nuggetでない)\n隣接差0.06ft/ft(白色nuggetなら~11ft)。各井は滑らかにドリフト=level offset",
      xlabel="PSからの距離 md (ft)", ylabel="符号付 地層面誤差 (ft)"); a.grid(alpha=.3)
wmean = df.groupby("w").e.mean()
a.text(.97, .04, f"per-well mean(err) RMS={np.sqrt((wmean**2).mean()):.1f}ft ≈ √c0(nugget)7.85\n→ nuggetは『per-well レベルオフセット』として現れる",
       transform=a.transAxes, ha="right", va="bottom", fontsize=8.5, bbox=dict(boxstyle="round", fc="wheat", alpha=.6))

# ③ クロスウェル不一致(robust vs mean)
a = ax[1, 0]
lags = [38, 75, 150, 300, 600, 1200, 2400]
rms_mean = [15.30, 14.92, 23.70, 20.80, 26.52, 39.28, 75.88]   # mean推定(テール過大)
a.plot(lags, rms_mean, "o-", color="tab:purple", label="mean推定 RMS差(テール過大)")
a.axhline(7.85, color="green", ls="--", label="fit/robust nugget √c0=7.85ft (典型)")
a.axhline(np.sqrt(2) * 7.85, color="green", ls=":", lw=.8, label="→ 2坑井RMS差 √2·√c0≈11ft")
a.set(title="③ クロスウェル不一致=地層面のズレ(=nuggetの源)\n近接異坑井は地層面が食い違う。robust σ~6-8ft(mean推定15ftはテール過大)\noffset井から target井固有のズレは復元不能=irreducible",
      xlabel="2坑井間 水平距離 lag (ft)", ylabel="異坑井ペア RMS 地層面差 (ft)", xscale="log")
a.legend(fontsize=8); a.grid(alpha=.3)

# ④ 粗さ無効 + 分散校正
a = ax[1, 1]
kb = np.quantile(ks, np.linspace(0, 1, 9)); pv, av = [], []
for i in range(len(kb) - 1):
    m = (ks >= kb[i]) & (ks <= kb[i + 1])
    if m.sum() > 100: pv.append(ks[m].mean()); av.append(np.sqrt(np.mean(eg[m] ** 2)))
a.plot(pv, av, "o-", color="tab:orange", label="クリギングσ校正")
lim = [min(pv + av), max(pv + av)]; a.plot(lim, lim, "k--", lw=.8, label="y=x")
sp = spearmanr(np.abs(eg[np.isfinite(rough)]), rough[np.isfinite(rough)]).statistic
a.set(title=f"④ クリギングσは平均は当たる(10.18≈10.41)がテール過信\n局所粗さは無効(Sp(|err|,粗さ)={sp:+.3f}≈0=誤差は地層のwiggleでない)",
      xlabel="クリギング予測σ (ft)", ylabel="実 RMS|誤差| (ft)"); a.legend(fontsize=8); a.grid(alpha=.3)

fig.suptitle("exp106(訂正版)— 地層面推定誤差=『滑らかな面のレジストレーション誤差』: PSで~0→距離で開く, 大きさはクロスウェル不一致(~6-8ft,irreducible), 高周波でも局所粗さでもない",
             fontsize=11.5, y=1.005)
fig.tight_layout(); fig.savefig(HERE / "fig_master_summary.png", dpi=115, bbox_inches="tight")
print("[done] fig_master_summary.png (corrected framing)")
print(f"  near-anchor(eucl<200) RMS={np.sqrt(np.mean(eg[eucl<200]**2)):.2f}  far(eucl>4000) RMS={np.sqrt(np.mean(eg[eucl>4000]**2)):.2f}")
print(f"  per-well level-offset RMS={np.sqrt((wmean**2).mean()):.2f}  within-well RMS={np.sqrt(df.groupby('w').e.apply(lambda s:(s-s.mean()).pow(2).mean()).mean()):.2f}")
