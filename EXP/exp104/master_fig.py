"""
exp104 master figure — UK 失敗機序の統合(検証済の訂正版)
左上: 誤差 vs PS距離(マスター軸): UK は全距離帯で persistence に勝ち、誤差は PS で~0→距離で減速成長
右上: 内挿誤差は『凸包の深さ h』に非依存(信号~0)、効くのは『PS からの距離』
左下: 良い外挿は実在(|err_fin|<5 が 40.6%)。内挿 vs 外挿の |err| 分布(CDF)
右下: 失敗はテール集中(worst5%井=39%SSE)+ 破綻は凸包離脱前に始まる(68%)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
P = np.load(HERE / "exp104_point.npz", allow_pickle=True)
W = pd.read_pickle(HERE / "exp104_well.pkl")
md, h, eucl = P["md_from_ps"], P["h"], P["eucl"]
ef, er, el = np.abs(P["err_fin"]), np.abs(P["err_raw"]), np.abs(P["err_flat"])

fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# ---- 左上: マスター軸 = PS からの距離 ----
edges = np.arange(0, 6001, 250)
ctr = (edges[:-1] + edges[1:]) / 2
idx = np.digitize(md, edges) - 1
def band_rmse(e):
    return np.array([np.sqrt(np.mean(e[idx == b] ** 2)) if (idx == b).sum() > 50 else np.nan
                     for b in range(len(ctr))])
a = ax[0, 0]
a.plot(ctr, band_rmse(ef), "o-", color="tab:blue", label="final (本番UK)")
a.plot(ctr, band_rmse(er), "^-", color="tab:cyan", label="rawuk (素のUK面)")
a.plot(ctr, band_rmse(el), "s--", color="gray", label="flat (persistence)")
a.axvline(np.median(md), color="r", ls=":", lw=1, label=f"eval点 中央距離={np.median(md):.0f}ft")
a.set(title="① マスター軸: 誤差 vs PS(アンカー)からの距離\nUKは全距離帯でpersistenceに勝つ・誤差はPSで~0→減速成長",
      xlabel="PS からの along-MD 距離 (ft)", ylabel="band RMSE (ft)")
a.legend(); a.grid(alpha=.3)

# ---- 右上: 内挿で効くのは深さhでなく距離 ----
intr = h < 0
a = ax[0, 1]
# h-depth bins (interior)
hb = np.array([-3000, -1000, -500, -200, -100, 0])
hc = (hb[:-1] + hb[1:]) / 2
hi = np.digitize(h[intr], hb) - 1
mh = [np.mean(ef[intr][hi == b]) if (hi == b).sum() > 50 else np.nan for b in range(len(hc))]
# eucl bins (interior)
eb = np.array([0, 500, 1000, 2000, 3000, 4000, 6000])
ec = (eb[:-1] + eb[1:]) / 2
ei = np.digitize(eucl[intr], eb) - 1
me = [np.mean(ef[intr][ei == b]) if (ei == b).sum() > 50 else np.nan for b in range(len(ec))]
a.plot(-hc, mh, "o-", color="tab:purple", label="vs 凸包の深さ |h| (内挿)  → 平坦=無信号")
a.plot(ec, me, "s-", color="tab:orange", label="vs PSからの距離 eucl (内挿)  → 単調増")
a.set(title="② 内挿の誤差は『凸包の深さ』に非依存\n(partial spearman |err|~h|eucl = -0.055, ~0)",
      xlabel="距離 (ft)  [|h| または eucl]", ylabel="内挿点 MAE_final (ft)")
a.legend(); a.grid(alpha=.3)

# ---- 左下: 良い外挿は実在 (CDF) ----
a = ax[1, 0]
for lab, msk, col in [("内挿 h<0", intr, "tab:green"), ("外挿 h>0", h > 0, "tab:red")]:
    x = np.sort(ef[msk]); y = np.arange(1, len(x) + 1) / len(x)
    s = slice(None, None, max(1, len(x) // 4000))
    a.plot(x[s], y[s], color=col, label=f"{lab} (n={msk.sum():,})")
gx = np.mean(ef[h > 0] < 5) * 100
a.axvline(5, color="k", ls=":", lw=1)
a.text(5.3, .35, f"外挿の {gx:.0f}% が\n|err|<5ft (良い外挿)", fontsize=10)
a.set(title="③ 良い外挿は実在する: 外挿点の 40.6% が |err_fin|<5ft",
      xlabel="|err_final| (ft)", ylabel="累積割合", xlim=(0, 40))
a.legend(loc="lower right"); a.grid(alpha=.3)

# ---- 右下: テール集中 + 破綻は凸包離脱前 ----
a = ax[1, 1]
n = W["n"].values; sse = (W["rmse_fin"].values ** 2) * n
order = np.argsort(sse)[::-1]
cum = np.cumsum(sse[order]) / sse.sum()
frac_w = np.arange(1, len(W) + 1) / len(W)
a.plot(frac_w * 100, cum * 100, color="tab:red")
for q in (0.05, 0.10, 0.25):
    i = int(q * len(W)) - 1
    a.plot(q * 100, cum[i] * 100, "ko")
    a.annotate(f"worst {int(q*100)}%井\n→ {cum[i]*100:.0f}% のSSE",
               (q * 100, cum[i] * 100), textcoords="offset points", xytext=(8, -20), fontsize=9)
a.plot([0, 100], [0, 100], "k--", lw=.6, alpha=.5)
a.set(title="④ 失敗はテール集中 (worst5%井=~39%SSE)\n+ 破綻の68%は凸包離脱『前』に開始(中央924ft, 全長の~20%)",
      xlabel="井(SSE降順)累積割合 %", ylabel="累積 pooled SSE %")
a.grid(alpha=.3)

fig.suptitle("exp104 — offset-UK(K=4)失敗機序の統合: 効く軸は『凸包内外』でなく『PSからの距離 × 型井信頼度』",
             fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(HERE / "fig_master_summary.png", dpi=115, bbox_inches="tight")
print("[done] fig_master_summary.png")
print(f"  good-extrap(<5ft)={gx:.1f}%  worst5%SSE={cum[int(.05*len(W))-1]*100:.1f}%"
      f"  worst25%SSE={cum[int(.25*len(W))-1]*100:.1f}%")
