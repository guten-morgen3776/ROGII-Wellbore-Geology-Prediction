"""
ROGII - Wellbore Geology Prediction : 総合EDA & 知見の可視化

input/ のデータ概観と、exp001/exp002で得た知見(persistenceが強い / 誤差の正体は
レベルオフセット / TVTは滑らか / GR相関は不発 / dipで考える)を図にする。

出力: EDA/figures/ に PNG を保存し、index(README.md)も生成。
実行: python EDA/eda_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- 日本語フォント ---
for f in ["Hiragino Sans", "YuGothic", "Arial Unicode MS", "AppleGothic"]:
    try:
        plt.rcParams["font.family"] = f
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_KNOWN, C_EVAL, C_PS = "#3fb950", "#f0883e", "#d62728"
C_TW, C_HZ = "#1f77b4", "#2ca02c"


def wells(split="train"):
    return sorted(p.name.split("__")[0] for p in (INPUT / split).glob("*__horizontal_well.csv"))


def load(well, split="train"):
    hw = pd.read_csv(INPUT / split / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / split / f"{well}__typewell.csv")
    return hw, tw


def tw_interp(tw):
    t = tw["TVT"].to_numpy(float); g = tw["GR"].to_numpy(float)
    o = np.argsort(t); t, g = t[o], g[o]
    m = np.isfinite(t) & np.isfinite(g); t, g = t[m], g[m]
    grid = np.arange(t.min(), t.max(), 0.5)
    return grid, np.interp(grid, t, g)


# =====================================================================
# 1) 全wellを1パスして集計統計を作る
# =====================================================================
def collect_stats():
    rows = []
    sq = {k: [] for k in ["persist", "oracle_const", "oracle_linear", "oracle_smooth"]}
    for w in wells():
        hw, tw = load(w)
        md = hw["MD"].to_numpy(float); z = hw["Z"].to_numpy(float)
        gr = hw["GR"].to_numpy(float)
        tvt = hw["TVT"].to_numpy(float); tin = hw["TVT_input"].to_numpy(float)
        X = hw["X"].to_numpy(float); Y = hw["Y"].to_numpy(float)
        em = np.isnan(tin); known = ~em
        if em.sum() < 10 or known.sum() < 50:
            continue
        e_ok = em & np.isfinite(tvt)
        true = tvt[e_ok]; e_md = md[e_ok]
        last = tvt[known][-1]
        # oracle bounds
        sq["persist"].append((true - last) ** 2)
        sq["oracle_const"].append((true - true.mean()) ** 2)
        A = np.polyfit(e_md - e_md[0], true, 1)
        sq["oracle_linear"].append((true - np.polyval(A, e_md - e_md[0])) ** 2)
        k = 201; pad = np.pad(true, (k // 2, k // 2), mode="edge")
        sm = np.convolve(pad, np.ones(k) / k, "valid")[:true.size]
        sq["oracle_smooth"].append((true - sm) ** 2)
        # GR相関(既知ゾーン, Typewell GRを真TVTで内挿)
        grid, twg = tw_interp(tw)
        kt = tvt[known]; kg = gr[known]
        tw_at = np.interp(kt, grid, twg)
        mm = np.isfinite(kg) & np.isfinite(tw_at)
        corr = np.corrcoef(kg[mm], tw_at[mm])[0, 1] if mm.sum() > 20 else np.nan
        # tail slope(PS直前200ft) と offset
        kmd = md[known]; tail = known & (md >= kmd[-1] - 200)
        tail_slope = np.polyfit(md[tail] - md[tail][0], tvt[tail], 1)[0] if tail.sum() > 10 else np.nan
        rows.append(dict(
            well=w, eval_n=int(e_ok.sum()), well_len=md[-1] - md[0],
            gr_nan=float(np.isnan(gr).mean()), gr_corr=corr,
            offset=float(true.mean() - last), persist_rmse=float(np.sqrt(((true - last) ** 2).mean())),
            tail_slope=float(tail_slope), cx=float(np.nanmean(X[e_ok])), cy=float(np.nanmean(Y[e_ok])),
            tvt_level=float(true.mean()),
            eval_drift_rate=float(np.polyfit(e_md - e_md[0], true, 1)[0]),
        ))
    df = pd.DataFrame(rows)
    pooled = {k: float(np.sqrt(np.concatenate(v).mean())) for k, v in sq.items()}
    return df, pooled


# =====================================================================
# 代表well選定
# =====================================================================
def pick_examples(df):
    d = df[df.eval_n > 1000].copy()
    flat = d.loc[d.offset.abs().idxmin(), "well"]
    high = d.loc[d.offset.abs().idxmax(), "well"]
    med = d.iloc[(d.persist_rmse - d.persist_rmse.median()).abs().argsort().iloc[0]]["well"]
    return flat, med, high


# =====================================================================
# 図
# =====================================================================
def fig_well_overview(well, fname, title):
    hw, _ = load(well)
    md = hw["MD"].to_numpy(float); tvt = hw["TVT"].to_numpy(float)
    z = hw["Z"].to_numpy(float); gr = hw["GR"].to_numpy(float)
    tin = hw["TVT_input"].to_numpy(float); em = np.isnan(tin)
    ps_md = md[em][0]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(md, tvt, color="#444", lw=.8)
    ax[0].plot(md[~em], tvt[~em], color=C_KNOWN, lw=1.6, label="既知 TVT (TVT_input)")
    ax[0].plot(md[em], tvt[em], color=C_EVAL, lw=1.6, label="評価ゾーン TVT (予測対象)")
    ax[0].axvline(ps_md, color=C_PS, ls="--", label="PS点")
    ax[0].invert_yaxis(); ax[0].set_ylabel("TVT (ft)"); ax[0].legend(loc="best", fontsize=8)
    ax[0].set_title(f"{title}  well={well}")
    ax[1].plot(md, z, color="#8c564b", lw=.9); ax[1].axvline(ps_md, color=C_PS, ls="--")
    ax[1].invert_yaxis(); ax[1].set_ylabel("Z = TVD (ft)")
    ax[1].text(.01, .1, "縦→横の遷移(ビルド区間)でZが急変", transform=ax[1].transAxes, fontsize=8, color="#8c564b")
    ax[2].plot(md, gr, color="#555", lw=.5); ax[2].axvline(ps_md, color=C_PS, ls="--")
    ax[2].set_ylabel("GR (API)"); ax[2].set_xlabel("MD (ft)")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_gr_on_tvt(well, fname):
    hw, tw = load(well)
    tvt = hw["TVT"].to_numpy(float); gr = hw["GR"].to_numpy(float)
    tin = hw["TVT_input"].to_numpy(float); known = ~np.isnan(tin)
    grid, twg = tw_interp(tw)
    kt = tvt[known]; kg = gr[known]
    tw_at = np.interp(kt, grid, twg); m = np.isfinite(kg) & np.isfinite(tw_at)
    a, b = np.polyfit(kg[m], tw_at[m], 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    ax[0].plot(twg, grid, color=C_TW, lw=1, label="Typewell GR(TVT)")
    ax[0].scatter(a * kg + b, kt, s=3, color=C_HZ, alpha=.4, label="水平GR(キャリブ後)@既知TVT")
    ax[0].invert_yaxis(); ax[0].set_xlabel("GR (API)"); ax[0].set_ylabel("TVT (ft)")
    ax[0].legend(fontsize=8); ax[0].set_title(f"GRをTVT軸に投影 (well={well})")
    ax[1].scatter(a * kg[m] + b, tw_at[m], s=4, alpha=.3, color="#9467bd")
    lim = [min(tw_at[m].min(), (a * kg[m] + b).min()), max(tw_at[m].max(), (a * kg[m] + b).max())]
    ax[1].plot(lim, lim, color="k", ls="--", lw=.8)
    ax[1].set_xlabel("水平GR(キャリブ後)"); ax[1].set_ylabel("Typewell GR(真TVT)")
    ax[1].set_title(f"既知ゾーンのGR一致 corr={np.corrcoef(kg[m], tw_at[m])[0,1]:.2f}")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_map(df, fname):
    fig, ax = plt.subplots(figsize=(9, 8))
    sub = wells()
    import random; random.seed(0)
    for w in random.sample(sub, min(120, len(sub))):
        hw, _ = load(w)
        x = hw["X"].to_numpy(float)[::40]; y = hw["Y"].to_numpy(float)[::40]
        ax.plot(x, y, color="#bbb", lw=.5, alpha=.6)
    sc = ax.scatter(df.cx, df.cy, c=df.tvt_level, s=10, cmap="viridis")
    plt.colorbar(sc, label="評価ゾーン平均TVT (ft)")
    ax.set_xlabel("X = Easting (ft)"); ax.set_ylabel("Y = Northing (ft)")
    ax.set_title("全wellのマップ(軌跡=灰, 点=評価ゾーン重心 / 色=TVTレベル)")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_well_dist(df, fname):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].hist(df.well_len, bins=40, color="#4c72b0"); ax[0, 0].set_title("well長 (MD範囲, ft)")
    ax[0, 1].hist(df.eval_n, bins=40, color="#dd8452"); ax[0, 1].set_title("評価ゾーン点数 / well")
    ax[1, 0].hist(df.gr_nan, bins=40, color="#c44e52"); ax[1, 0].set_title("GR NaN率 / well")
    ax[1, 0].axvline(0.3, color="k", ls="--"); ax[1, 0].text(.31, ax[1,0].get_ylim()[1]*.8, "47%が0.3以上", fontsize=8)
    ax[1, 1].hist(df.gr_corr.dropna(), bins=40, color="#55a868"); ax[1, 1].set_title("既知ゾーンGR相関 / well")
    ax[1, 1].axvline(df.gr_corr.median(), color="k", ls="--")
    ax[1, 1].text(df.gr_corr.median()-.25, ax[1,1].get_ylim()[1]*.8, f"中央値{df.gr_corr.median():.2f}", fontsize=8)
    fig.suptitle("well統計の分布", fontsize=13); fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_oracle(pooled, fname):
    labels = ["persistence\n(現状/LB15.8)", "最適な定数\n(eval平均)", "最適な線形", "移動平均\n(窓201)"]
    vals = [pooled["persist"], pooled["oracle_const"], pooled["oracle_linear"], pooled["oracle_smooth"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + .2, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylabel("pooled RMSE (ft)")
    ax.set_title("オラクル分析: 真値を使った理論下限\n→ 誤差の正体は『レベル』、TVT自体はほぼノイズレス")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_offset(df, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    o = df.offset.to_numpy()
    ax[0].hist(o, bins=60, color="#9467bd")
    ax[0].axvline(0, color="k", ls="--")
    ax[0].set_title(f"オフセット分布 (eval平均 − last_known)\n平均={o.mean():.2f}  std={o.std():.2f}  中央値={np.median(o):.2f}")
    ax[0].set_xlabel("offset (ft)"); ax[0].set_ylabel("well数")
    # 誤差寄与の集中: |offset|でソートし二乗誤差の累積寄与
    contrib = (df.offset.abs().to_numpy()) ** 2 * df.eval_n.to_numpy()
    order = np.argsort(-contrib); cum = np.cumsum(contrib[order]) / contrib.sum()
    frac = np.arange(1, len(cum)+1) / len(cum)
    ax[1].plot(frac * 100, cum * 100, color="#d62728")
    ax[1].set_xlabel("well (|offset|降順, %)"); ax[1].set_ylabel("offset²×n の累積寄与 (%)")
    ax[1].set_title("誤差は少数の高offset wellに集中")
    ax[1].axhline(80, color="k", ls=":"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_perwell_rmse(df, pooled, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].hist(df.persist_rmse, bins=50, color="#4c72b0")
    ax[0].axvline(df.persist_rmse.median(), color="g", ls="--", label=f"per-well中央値={df.persist_rmse.median():.1f}")
    ax[0].axvline(pooled["persist"], color="r", ls="--", label=f"pooled={pooled['persist']:.1f}")
    ax[0].set_xlabel("persistence RMSE / well"); ax[0].set_ylabel("well数")
    ax[0].legend(fontsize=9); ax[0].set_title("per-well RMSE分布: 大半は小さく、長い裾")
    ax[1].scatter(df.eval_n, df.persist_rmse, s=8, alpha=.4, color="#8c564b")
    ax[1].set_xlabel("評価ゾーン点数"); ax[1].set_ylabel("persistence RMSE")
    ax[1].set_title(f"長いwellほど誤差大 (corr={np.corrcoef(df.eval_n, df.persist_rmse)[0,1]:.2f})")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_smoothness(well, fname):
    hw, _ = load(well)
    md = hw["MD"].to_numpy(float); tvt = hw["TVT"].to_numpy(float); gr = hw["GR"].to_numpy(float)
    tin = hw["TVT_input"].to_numpy(float); em = np.isnan(tin)
    emd, etvt, egr = md[em], tvt[em], gr[em]
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(emd, etvt, color=C_EVAL, lw=1.5, label="TVT(真値, 評価ゾーン)")
    ax1.set_xlabel("MD (ft)"); ax1.set_ylabel("TVT (ft)", color=C_EVAL); ax1.invert_yaxis()
    ax2 = ax1.twinx(); ax2.plot(emd, egr, color="#999", lw=.5, alpha=.7, label="GR")
    ax2.set_ylabel("GR (API)", color="#999")
    ax1.set_title(f"評価ゾーン: TVTは極めて滑らか / GRはギザギザ (well={well})\nTVTのwiggleはほぼ無い→誤差はレベル/トレンドのみ")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_build_vs_lateral(well, fname):
    hw, _ = load(well)
    md = hw["MD"].to_numpy(float); tvt = hw["TVT"].to_numpy(float); z = hw["Z"].to_numpy(float)
    tin = hw["TVT_input"].to_numpy(float); em = np.isnan(tin); ps_md = md[em][0]
    incl = np.abs(np.gradient(z, md))  # |dZ/dMD| 縦≈1, 横≈0
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(md, tvt, color="#444", lw=1)
    ax[0].axvline(ps_md, color=C_PS, ls="--", label="PS点")
    lateral = incl < 0.2
    ax[0].fill_between(md, tvt.min(), tvt.max(), where=lateral, color=C_KNOWN, alpha=.12, label="lateral(横坑)")
    ax[0].invert_yaxis(); ax[0].set_ylabel("TVT (ft)"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"ビルド区間 vs lateral (well={well})\nGR相関0.81はTVTが大きく動くビルド区間が主因。lateralはTVTほぼ一定")
    ax[1].plot(md, incl, color="#e377c2", lw=1); ax[1].axhline(0.2, color="k", ls=":")
    ax[1].axvline(ps_md, color=C_PS, ls="--")
    ax[1].set_ylabel("|dZ/dMD| (傾斜)"); ax[1].set_xlabel("MD (ft)")
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_failed_predictors(df, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    m = np.isfinite(df.tail_slope) & np.isfinite(df.offset)
    ax[0].scatter(df.tail_slope[m], df.offset[m], s=8, alpha=.4, color="#1f77b4")
    c = np.corrcoef(df.tail_slope[m], df.offset[m])[0, 1]
    ax[0].set_xlabel("PS直前200ftのTVT勾配 (tail slope)"); ax[0].set_ylabel("offset (eval平均−last_known)")
    ax[0].set_title(f"最良の単一予測子でも弱い corr={c:.3f}"); ax[0].grid(alpha=.3)
    ax[0].set_xlim(np.percentile(df.tail_slope[m], [1, 99]))
    # eval drift rate vs tail slope (両方dipの推定だが一致しない)
    m2 = np.isfinite(df.tail_slope) & np.isfinite(df.eval_drift_rate)
    ax[1].scatter(df.tail_slope[m2], df.eval_drift_rate[m2], s=8, alpha=.4, color="#d62728")
    c2 = np.corrcoef(df.tail_slope[m2], df.eval_drift_rate[m2])[0, 1]
    ax[1].set_xlabel("PS直前のdip (tail slope)"); ax[1].set_ylabel("評価ゾーンの実dip")
    ax[1].set_title(f"PS直前dip → 評価dip も弱い corr={c2:.3f}\n(dipが転移するかは別途要検証)")
    ax[1].set_xlim(np.percentile(df.tail_slope[m2], [1, 99])); ax[1].set_ylim(np.percentile(df.eval_drift_rate[m2], [1, 99]))
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def fig_examples_compare(examples, fname):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["平坦well(offset小)", "典型well", "高dip well(offset大)"]
    for k, (w, t) in enumerate(zip(examples, titles)):
        hw, _ = load(w)
        md = hw["MD"].to_numpy(float); tvt = hw["TVT"].to_numpy(float); tin = hw["TVT_input"].to_numpy(float)
        em = np.isnan(tin); known = ~em
        emd, etvt = md[em], tvt[em]; last = tvt[known][-1]
        A = np.polyfit(emd - emd[0], etvt, 1)
        ax[k].plot(emd, etvt, color=C_EVAL, lw=1.6, label="真値")
        ax[k].axhline(last, color=C_PS, ls="--", label="persistence")
        ax[k].plot(emd, np.polyval(A, emd - emd[0]), color="#1f77b4", ls=":", label="oracle線形")
        ax[k].invert_yaxis(); ax[k].set_title(f"{t}\nwell={w}"); ax[k].set_xlabel("MD (ft)")
        if k == 0: ax[k].set_ylabel("TVT (ft)")
        ax[k].legend(fontsize=8)
    fig.suptitle("評価ゾーン: 真値 vs persistence vs oracle線形", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


def write_index(pooled, df, examples):
    txt = f"""# EDA 図一覧

`eda_analysis.py` が生成。全{len(df)}well集計。

## データ概観
- **01_well_overview_*.png** — 単一well全景(TVT/Z/GR vs MD, PS点)。平坦/典型/高dipの3例。
- **02_gr_on_tvt.png** — GRをTVT軸に投影しTypewellと比較。既知ゾーンのGR一致。
- **03_map.png** — 全wellマップ(X,Y, 軌跡と評価ゾーン重心, 色=TVTレベル)。
- **04_well_dist.png** — well長/評価点数/GR NaN率/GR相関の分布。

## 知見の可視化
- **05_oracle.png** — オラクル分析。persist15.91 / const{pooled['oracle_const']:.2f} / linear{pooled['oracle_linear']:.2f} / smooth{pooled['oracle_smooth']:.2f}。
- **06_offset.png** — オフセット分布(std≈12.7)と、誤差が少数の高offset wellに集中する様子。
- **07_perwell_rmse.png** — per-well RMSE分布(中央値≪pooled)と、長いwellほど誤差大。
- **08_smoothness_*.png** — TVTは滑らか/GRはギザギザ。誤差はレベル/トレンドのみ。
- **09_build_vs_lateral.png** — ビルド区間(TVT大変動)とlateral(ほぼ一定)。GR相関の正体。
- **10_failed_predictors.png** — tail slope→offset(corr弱)、PS直前dip→評価dip(corr弱)。
- **11_examples_compare.png** — 真値 vs persistence vs oracle線形(平坦/典型/高dip)。

代表well: 平坦={examples[0]}, 典型={examples[1]}, 高dip={examples[2]}
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


def main():
    print("集計中(全well 1パス)...")
    df, pooled = collect_stats()
    df.to_csv(OUT / "well_stats.csv", index=False)
    flat, med, high = pick_examples(df)
    examples = (flat, med, high)
    print(f"well={len(df)}  pooled={pooled}")
    print(f"代表well: 平坦={flat} 典型={med} 高dip={high}")

    print("作図中...")
    fig_well_overview(flat, "01_well_overview_flat.png", "平坦well")
    fig_well_overview(high, "01_well_overview_highdip.png", "高dip well")
    fig_gr_on_tvt(med, "02_gr_on_tvt.png")
    fig_map(df, "03_map.png")
    fig_well_dist(df, "04_well_dist.png")
    fig_oracle(pooled, "05_oracle.png")
    fig_offset(df, "06_offset.png")
    fig_perwell_rmse(df, pooled, "07_perwell_rmse.png")
    fig_smoothness(high, "08_smoothness_highdip.png")
    fig_build_vs_lateral(flat, "09_build_vs_lateral.png")
    fig_failed_predictors(df, "10_failed_predictors.png")
    fig_examples_compare(examples, "11_examples_compare.png")
    write_index(pooled, df, examples)
    print(f"完了 -> {OUT}")


if __name__ == "__main__":
    main()
