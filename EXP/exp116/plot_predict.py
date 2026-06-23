"""exp116 続き: a,b予測法の検証結果を可視化。"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial import cKDTree

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))
TRAIN = os.path.join(ROOT, "input", "train")

resu = pd.read_csv(os.path.join(OUT, "predict_ab_results.csv"))
diag = pd.read_csv(os.path.join(OUT, "predict_diag.csv"))
ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")

PERS, UK, BLEND = 15.9099, 10.6414, 8.26

# ============== 図1: variant RMSE 棒グラフ ==============
fig, ax = plt.subplots(figsize=(12, 7))
d = resu.copy()
colors = []
for k in d["variant"]:
    if k.startswith("ORC"):
        colors.append("#2ca02c")          # oracle 緑
    elif k == "A0_persistence":
        colors.append("#7f7f7f")
    else:
        colors.append("#d62728")          # operational 赤
yy = np.arange(len(d))
ax.barh(yy, d["rmse"], color=colors)
ax.set_yticks(yy); ax.set_yticklabels(d["label"], fontsize=8)
ax.invert_yaxis()
ax.axvline(PERS, color="k", ls="--", lw=1.5, label=f"persistence {PERS}")
ax.axvline(15.2266, color="orange", ls="-", lw=1.2, label="leak-free rescue 最良 15.23 (+0.68)")
ax.axvline(UK, color="b", ls=":", lw=1.5, label=f"UK 面推定 {UK}")
ax.axvline(BLEND, color="purple", ls=":", lw=1.2, label=f"既存最良 blend {BLEND}")
for i, v in enumerate(d["rmse"]):
    ax.text(min(v, 115) + 1, i, f"{v:.1f}", va="center", fontsize=8)
ax.set_xlim(0, 120)
ax.set_xlabel("pooled RMSE (ft, 773 honest CV)")
ax.set_title("exp116  a,b予測法の honest CV\n緑=oracle天井(eval真値使用) / 赤=operational(全て persistence 以下) / 灰=baseline")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig9_predict_rmse.png"), dpi=110)
plt.close(fig)
print("saved fig9_predict_rmse.png")

# ============== 図2: 核心診断(訂正版) ==============
# 訂正: ディップは「無価値」でなく「steer out」。a=-1 の正しい b は地層ディップ率 b_am1。
m = diag.dropna(subset=["b_struct", "b_a0", "b_am1"])
c_am1 = np.corrcoef(m["b_struct"], m["b_am1"])[0, 1]
c_a0 = np.corrcoef(m["b_struct"], m["b_a0"])[0, 1]
fig, ax = plt.subplots(1, 3, figsize=(17, 5.3))
# (a) dip は a=-1 の正しい b(地層ディップ率)を完璧予測
ax[0].scatter(m["b_struct"], m["b_am1"], s=10, alpha=.4, color="#1f77b4")
lim = [m["b_struct"].min(), m["b_struct"].max()]
ax[0].plot(lim, lim, "r--", lw=1.2, label="1:1")
ax[0].set_xlabel("構造ディップ b_struct (=azimuth×dip)")
ax[0].set_ylabel("a=-1 の最適 b = 地層ディップ率 b_am1")
ax[0].set_title(f"(a) ディップは正しい b を完璧予測\ncorr={c_am1:.3f}  ⇒ 幾何は実在・予測可能(無価値でない)")
ax[0].legend(fontsize=9)
# (b) だが net TVT ドリフトは ~0 = steer out
ax[1].hist(m["b_am1"], bins=50, alpha=.6, color="#1f77b4",
           label=f"地層ディップ率 b_am1\n中央 {m['b_am1'].median():.4f}(±有限)")
ax[1].hist(m["b_a0"], bins=50, alpha=.7, color="#ff7f0e",
           label=f"純TVTドリフト率 b_a0\n中央 {m['b_a0'].median():.4f}≈0")
ax[1].axvline(0, color="k", ls=":")
ax[1].set_xlabel("ft/ft"); ax[1].set_ylabel("井数")
ax[1].set_title(f"(b) だが geosteering で steer out\nディップは有限・TVTドリフトは≈0  corr(dip,drift)={c_a0:.3f}")
ax[1].legend(fontsize=8)
# (c) 残る wander は per-well 固有で予測不能 + レバー腕
ax[2].hist(diag["orc_a"].dropna(), bins=50, color="#2ca02c", alpha=.7)
ax[2].axvline(-1, color="r", ls="--", label="a=-1(per-step 恒等式)")
ax[2].axvline(diag["orc_a"].median(), color="k", lw=1.5,
              label=f"eval最適a 中央 {diag['orc_a'].median():.2f}")
ax[2].set_xlabel("eval最適 a (per-well, oracle)")
ax[2].set_ylabel("井数")
ax[2].set_title("(c) 残る TVT wander は per-well 固有\noracle a≈-0.76(OOS R²0.06)+レバー腕(×N)で操作不能")
ax[2].legend(fontsize=8)
fig.suptitle("exp116  核心診断(訂正): ディップは予測可能だが『steer out』、残る wander は予測不能", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig10_predict_diagnostic.png"), dpi=110)
plt.close(fig)
print(f"saved fig10_predict_diagnostic.png  corr(b_struct,b_am1)={c_am1:.3f}  corr(b_struct,b_a0)={c_a0:.3f}")

# ============== 図3: 例井 予測 (TVT vs MD) ==============
# 近傍 localD のため ref から木を作る
az_rad = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
B_struct = ref["b_full"].values
PSxy = ref[["ps_x", "ps_y"]].values
cref = ref.index.to_numpy(); cidx = {c: i for i, c in enumerate(cref)}
tree = cKDTree(PSxy)

# 例井: eval が長く典型的な3井
ex = diag.sort_values("dN_max", ascending=False)
examples = [ex.iloc[3]["case"], ex.iloc[60]["case"], ex.iloc[200]["case"]]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for axx, case in zip(axes, examples):
    df = pd.read_csv(os.path.join(TRAIN, f"{case}__horizontal_well.csv"))
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    known = df["TVT_input"].notna().values; ev = ~known
    ps = np.where(known)[0][-1]
    tps, zps, mps = TVT[ps], Z[ps], md[ps]
    dZ = Z[ev] - zps; dN = md[ev] - mps
    # oracle a=-1 best b
    dtvt = TVT[ev] - tps
    b_orc = np.sum(dN * (dtvt + dZ)) / np.sum(dN * dN)
    # operational localD az
    i = cidx[case]
    _, nb = tree.query(PSxy[i], k=13); nb = np.array([j for j in nb if j != i][:12])
    D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
    b_op = float(D @ U_all[i])
    mdv = md[ev]
    axx.plot(mdv, TVT[ev], "k-", lw=1.6, label="真 TVT")
    axx.axhline(tps, color="#7f7f7f", ls="--", lw=1.2, label="persistence")
    axx.plot(mdv, tps - dZ + b_orc * dN, color="#2ca02c", lw=1.2, label=f"oracle a=-1,b={b_orc:.3f}")
    axx.plot(mdv, tps - dZ + b_op * dN, color="#d62728", lw=1.0, alpha=.8, label=f"operational a=-1,b={b_op:.3f}")
    axx.axvline(mps, color="b", ls=":", lw=1, alpha=.6)
    axx.set_xlabel("MD"); axx.set_ylabel("TVT")
    axx.set_title(f"{case}")
    axx.legend(fontsize=8)
fig.suptitle("exp116  例井予測: a=-1 は既知Zうねりを注入(operationalは b 誤差×N で発散), persistence は平坦", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig11_predict_examples.png"), dpi=110)
plt.close(fig)
print(f"saved fig11_predict_examples.png  examples={examples}")
