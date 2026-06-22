"""exp107 図(敵対検証で訂正後)— 局所バリオグラム vs グローバル(全773 honest CV)
当初の +0.42 penalty は fit アーティファクト(range無capで6840ft, cloud全体1平面detrendで地域trend混入)。
clean fit(井別detrend+range cap)で penalty は ~+0.07 に縮小。最良は 90%global+10%local で −0.028(ノイズ規模)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
orig = pd.read_csv(HERE / "exp107_confirm_well.csv")    # 当初(artifact) + 診断params + fat-tail
clean = pd.read_csv(HERE / "exp107_skeptic_well.csv")   # clean fit
shr = pd.read_csv(HERE / "exp107b_confirm_well.csv")    # shrinkage sweep


def pool(d, col):
    n = d["n"].values; m = np.isfinite(d[col].values)
    return float(np.sqrt(np.sum(d[col].values[m] ** 2 * n[m]) / n[m].sum()))


G = pool(orig, "rmse_global")
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# ① 訂正済 confirm bars
a = ax[0, 0]
items = [("グローバル\n(基準)", G, "tab:green"),
         ("当初local k20α1\n(fit artifact)", pool(orig, "rmse_local_k20_a1"), "tab:gray"),
         ("clean local α=1\n(井別detrend+cap)", pool(clean, "rmse_localclean_a1"), "tab:red"),
         ("clean local α=0.5", pool(clean, "rmse_localclean_a05"), "tab:orange"),
         ("最良 90%glob+10%loc\nk20 α=0.1", pool(shr, "rmse_shr_k20_a0.1"), "tab:blue")]
vals = [v for _, v, _ in items]
a.bar(range(len(items)), vals, color=[c for *_, c in items])
a.axhline(G, color="k", ls="--", lw=.8)
for i, (_, v, _) in enumerate(items):
    a.text(i, v + 0.005, f"{v:.3f}\n{v-G:+.3f}", ha="center", va="bottom", fontsize=8.5)
a.set_xticks(range(len(items))); a.set_xticklabels([s for s, *_ in items], fontsize=8)
a.set(title="① 訂正版 confirm(本番6blend, full773)\n当初+0.42はfitアーティファクト→clean fitで+0.07・最良は−0.028(ノイズ規模)",
      ylabel="final pooled RMSE (ft)"); a.set_ylim(10.5, 11.15)

# ② shrinkage α 曲線(K_vgm=12, 20)
a = ax[1, 0]
for kv, col in [(12, "tab:blue"), (20, "tab:red")]:
    als = [0.05, 0.1, 0.15, 0.2]
    ys = [pool(shr, f"rmse_shr_k{kv}_a{al}") - G for al in als]
    a.plot(als, ys, "o-", color=col, label=f"K_vgm={kv}")
a.axhline(0, color="k", ls="--", label="グローバル基準")
a.set(title="② 収縮α曲線(Δ vs グローバル): 浅い谷が α≈0.1(=10%局所)\nそれ以上局所を強めると不安定で悪化。谷の深さ−0.028はノイズ規模",
      xlabel="α(局所の重み; 0=グローバル, 1=純局所)", ylabel="Δ pooled RMSE vs global (ft)")
a.legend(fontsize=9); a.grid(alpha=.3)

# ③ 機序: clean fit でも params は不安定(でも当初ほど暴れない)
a = ax[0, 1]
g = {"c0": 61.7, "c": 172.1, "a": 2859.0}
# 当初(artifact) params 分布
d0 = [orig["loc_c0_egfdl"].clip(upper=400), orig["loc_c_egfdl"].clip(upper=1500), (orig["loc_a_egfdl"] * 0.1).clip(upper=800)]
bp = a.boxplot(d0, positions=[1, 2, 3], widths=.5, showfliers=False, patch_artist=True,
               tick_labels=["c0(nugget)", "c(sill)", "a(range)×0.1"])
for p in bp["boxes"]: p.set_facecolor("tab:gray"); p.set_alpha(.5)
for i, (k, m) in enumerate([("c0", 1), ("c", 1), ("a", 0.1)]):
    a.plot(i + 1, g[k] * m, "D", color="green", ms=11, zorder=5, label="グローバル値" if i == 0 else None)
a.set(title="③ 機序: 当初local(K_vgm=20)バリオグラムparamは過大&不安定\nsill c中央409(global172, 2.4x)・range a中央6840ft(grid cap)=地域trend混入。緑◆=global",
      ylabel="param値"); a.legend(fontsize=9)

# ④ fat-tail: 損失は少数井に集中(per-well Δ)
a = ax[1, 1]
delta = orig["rmse_local_k20_a1"] - orig["rmse_global"]
a.hist(delta.clip(-3, 3), bins=70, color="tab:red", alpha=.7)
a.axvline(0, color="k")
win = (delta < 0).mean() * 100
worst = delta.max()
a.set(title=f"④ 損失はfat-tail: 井別は{win:.0f}%が局所勝ち(390-383)・中央Δ≈0\nだが少数井が暴走(最悪+{worst:.0f}ft, 1井で純損失SSEの85%)→pooled悪化",
      xlabel="ΔRMSE per well (ft, <0=局所が良い; 当初k20α1)", ylabel="井数")
a.text(.97, .97, f"局所勝率 {win:.0f}% (390/773)\n中央Δ={delta.median():+.3f}ft\n最悪 +{worst:.0f}ft (896d15b9)",
       transform=a.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round", fc="wheat", alpha=.6))

fig.suptitle("exp107(訂正版)— 局所バリオグラム NO-GO(but penalty は当初+0.42でなく clean fit で+0.07)。"
             "空間相関は概ね均一(exp025/106)で exploit 余地小・局所化は推定分散を増やすだけ。最良は90%global+10%局所で−0.028(ノイズ)",
             fontsize=10.5, y=1.005)
fig.tight_layout(); fig.savefig(HERE / "fig_local_vs_global.png", dpi=115, bbox_inches="tight")
print("[done] fig_local_vs_global.png (corrected)")
print(f"  global={G:.4f} clean_local_a1={pool(clean,'rmse_localclean_a1'):.4f} best_shrink={pool(shr,'rmse_shr_k20_a0.1'):.4f}")
