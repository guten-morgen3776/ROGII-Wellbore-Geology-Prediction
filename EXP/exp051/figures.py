"""
exp051 — エイリアス区間の可視化(6図)。
  fig1  aliasing 直観: typewell GR(TVT) を水平線(観測GR)が多数横切る=多対一
  fig2  per-step 尤度プロファイル L(TVT) のヒートマップ(CBW井 vs easy井)+真TVT軌跡
  fig3  prevalence: 773井のエイリアス区間割合・最長区間・mean modes 分布
  fig4  per-well 検出力: exp051 区間量 vs rmse_pf と exp031 旧スカラの対比(seed_std色)
  fig5  per-point CBW: spread vs |err| 雲 + low-spread帯で danger が誤差を分離するか
  fig6  例示井のエイリアス区間マップ(MD沿い): 区間陰影 + |err|/spread/danger
使い方: EXP/exp008/.venv/bin/python EXP/exp051/figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")
EXP031 = os.path.join(ROOT, "EXP", "exp031")


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1]) if m.sum() > 5 else np.nan


def fig1_intuition():
    w = "efe96181"
    tw = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv")).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    hw = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    tvt, gr = tw["TVT"].values, tw["GR"].values
    kn = hw[hw["TVT_input"].notna()]; anchor = float(kn.iloc[-1]["TVT_input"])
    gr_ev = hw.loc[hw["TVT_input"].isna(), "GR"].astype(float)
    obs = float(np.nanmedian(gr_ev))
    band = (tvt >= anchor - 50) & (tvt <= anchor + 50)
    # 帯内で obs に合致する TVT(±gs=20想定の許容)
    tol = 20.0
    cross = tvt[band][np.abs(gr[band] - obs) < tol]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(gr, tvt, lw=0.8, color="steelblue", label="typewell GR(TVT)")
    ax.axvline(obs, color="crimson", lw=1.5, label=f"観測GR(eval中央値)={obs:.0f}")
    ax.axvspan(obs - tol, obs + tol, color="crimson", alpha=0.10)
    ax.axhspan(anchor - 50, anchor + 50, color="gray", alpha=0.12, label="探索帯 anchor±50ft")
    ax.scatter(np.full(len(cross), obs), cross, color="crimson", zorder=5, s=28,
               label=f"合致TVT候補 {len(cross)}個=多対一(エイリアス)")
    ax.axhline(anchor, color="green", ls="--", lw=1, label=f"anchor(last TVT_input)")
    ax.invert_yaxis()
    ax.set_xlabel("GR [API]"); ax.set_ylabel("TVT [ft]")
    ax.set_title(f"fig1 GRエイリアスの直観 (井 {w})\n1つの観測GR値 → 帯内で複数のTVTに合致 = 逆写像が多値")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_intuition.png"), dpi=110); plt.close(fig)
    print("fig1 ok")


def fig2_likelihood_heatmap():
    ex = np.load(os.path.join(HERE, "examples.npz"), allow_pickle=True)
    wells = [("efe96181", "CBW(自信満々に誤る・最悪)"), ("ed6436d6", "easy(PF≒真値)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (w, tag) in zip(axes, wells):
        if f"{w}__L" not in ex:
            ax.set_visible(False); continue
        L = ex[f"{w}__L"]; grid_b = ex[f"{w}__grid_b"]; d = ex[f"{w}__sub_dist"]; tr = ex[f"{w}__true_sub"]
        im = ax.imshow(L.T, aspect="auto", origin="lower", cmap="magma",
                       extent=[d.min(), d.max(), grid_b.min(), grid_b.max()])
        ax.plot(d, tr, color="cyan", lw=1.3, label="真のTVT軌跡")
        ax.set_xlabel("PSからのMD距離 [ft]"); ax.set_ylabel("TVT [ft]")
        ax.set_title(f"{w}\n{tag}\n尤度 L(TVT|GR) — 横縞=多峰=エイリアス")
        ax.legend(fontsize=8, loc="upper right")
        fig.colorbar(im, ax=ax, shrink=0.8, label="L(TVT)")
    fig.suptitle("fig2 各MDステップの観測尤度プロファイル: 複数の明るい縞=同じGRに整合する複数TVT(エイリアス区間)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_likelihood_heatmap.png"), dpi=110); plt.close(fig)
    print("fig2 ok")


def fig3_prevalence():
    zw = pd.read_csv(os.path.join(HERE, "zone_well.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].hist(zw["frac_in_zone"], bins=40, color="teal", alpha=0.8)
    ax[0].axvline(zw["frac_in_zone"].median(), color="k", ls="--",
                  label=f"中央値 {zw['frac_in_zone'].median():.2f}")
    ax[0].set_xlabel("eval点のうちエイリアス区間(modes>=2)の割合"); ax[0].set_ylabel("井数")
    ax[0].set_title("エイリアス区間は普遍的に存在(右裾に集中)\n中央値13.5%/平均28%/最悪四分位>50%"); ax[0].legend(fontsize=8)
    ax[1].hist(np.clip(zw["longest_zone_ft"], 0, 3000), bins=40, color="indigo", alpha=0.8)
    ax[1].set_xlabel("最長エイリアス区間 [ft]"); ax[1].set_ylabel("井数")
    ax[1].set_title(f"最長連続区間\n中央値 {zw['longest_zone_ft'].median():.0f}ft")
    ax[2].hist(zw["alias_modes_mean"], bins=40, color="darkorange", alpha=0.8)
    ax[2].set_xlabel("平均 alias_modes(同時に整合するTVT帯の数)"); ax[2].set_ylabel("井数")
    ax[2].set_title(f"平均多値度\n中央値 {zw['alias_modes_mean'].median():.2f}")
    fig.suptitle("fig3 エイリアス区間の遍在性(773井) — 「検出はできる/区間も定義できる」が、ほぼ全域で発火する", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_prevalence.png"), dpi=110); plt.close(fig)
    print("fig3 ok")


def fig4_perwell_detect():
    zw = pd.read_csv(os.path.join(HERE, "zone_well.csv")); zw["wid"] = zw["wid"].astype(str)
    feat = pd.read_csv(os.path.join(EXP031, "well_features.csv")); feat["wid"] = feat["wid"].astype(str)
    df = zw.merge(feat[["wid", "rmse_pf", "seed_std_mean", "alias_modes"]], on="wid", how="inner")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [("danger_mean", "exp051: danger_mean(区間合成)"),
              ("frac_in_zone", "exp051: エイリアス区間割合"),
              ("alias_modes", "exp031旧スカラ: alias_modes")]
    for a, (col, title) in zip(ax, panels):
        sc = a.scatter(df[col], df["rmse_pf"], c=np.log1p(df["seed_std_mean"]),
                       cmap="viridis", s=10, alpha=0.6)
        rho = spearman(df[col].values, df["rmse_pf"].values)
        a.set_xlabel(col); a.set_ylabel("rmse_pf (PF誤差)")
        a.set_title(f"{title}\nSpearman ρ={rho:+.3f}")
        a.set_ylim(0, min(60, df["rmse_pf"].max()))
        fig.colorbar(sc, ax=a, shrink=0.8, label="log seed_std_mean")
    fig.suptitle("fig4 per-well 検出力: 区間量も旧スカラも rmse_pf を分離しない(ρ小)。色=seed_std だけが効く本当の信号", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_perwell_detect.png"), dpi=110); plt.close(fig)
    print("fig4 ok")


def _auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(int)
    pos, neg = (label == 1).sum(), (label == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    r = _rank(score)
    return float((r[label == 1].sum() - pos * (pos - 1) / 2.0) / (pos * neg))


def fig5_perpoint_cbw():
    pp = np.load(os.path.join(HERE, "perpoint.npz"), allow_pickle=True)
    err, spread, dg = pp["err"], pp["spread"], pp["danger"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    # A: spread vs |err| — 低spread×高err = CBW雲
    hb = ax[0].hexbin(np.clip(spread, 0, np.percentile(spread, 99)),
                      np.clip(err, 0, np.percentile(err, 99)), gridsize=45, bins="log", cmap="inferno")
    ax[0].set_xlabel("seed-spread (PF内部の自信のなさ・真値不要)"); ax[0].set_ylabel("|誤差| [ft]")
    ax[0].set_title("A: spread vs |err|\n左上(低spread×大err)=confident-but-wrong")
    fig.colorbar(hb, ax=ax[0], label="log 点数")
    # B: low-spread(=PFが自信あり)帯で danger 十分位ごとの平均|err|
    q1 = np.percentile(spread, 33); lowsp = spread <= q1
    d = dg[lowsp]; e = err[lowsp]; tail = e > 8.0
    dec = np.clip((_rank(d) / len(d) * 10).astype(int), 0, 9)
    me = [e[dec == k].mean() for k in range(10)]
    frac8 = [(e[dec == k] > 8).mean() * 100 for k in range(10)]
    ax[1].bar(range(10), me, color="crimson", alpha=0.8)
    ax[1].set_xlabel("danger 十分位(low-spread=PFが自信ありの点のみ)"); ax[1].set_ylabel("平均|誤差| [ft]")
    a_dg = _auc(d, tail); a_sp = _auc(spread[lowsp], tail)
    # 井内demean: pooled の正相関が between-well 産物でないか(=本当の点別局在化)
    bounds = pp["bounds"]; wids = pp["wids"]
    dd = []; ee = []
    for i in range(len(wids)):
        idx = np.arange(bounds[i], bounds[i + 1]); c = lowsp[idx]
        if c.sum() >= 10:
            dd.append(dg[idx[c]] - dg[idx[c]].mean()); ee.append(err[idx[c]] - err[idx[c]].mean())
    wr = spearman(np.concatenate(dd), np.concatenate(ee)) if dd else np.nan
    ax[1].set_title(f"B: 自信あり点で |err|>8 を当てる AUC danger={a_dg:.3f}>spread={a_sp:.3f}\n"
                    f"※井内demeanでは ρ={wr:+.3f} に消失=between-well産物・点別局在化はしない")
    ax2 = ax[1].twinx()
    ax2.plot(range(10), frac8, "o-", color="navy", lw=1.2, label="|err|>8 の割合[%]")
    ax2.set_ylabel("|err|>8 の割合 [%]", color="navy"); ax2.tick_params(axis="y", colors="navy")
    fig.suptitle("fig5 per-point: confident-but-wrong の検証 — spreadが盲目な低spread帯で構造的dangerが誤差を予測できるか", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig5_perpoint_cbw.png"), dpi=110); plt.close(fig)
    print("fig5 ok")


def fig6_interval_map():
    ex = np.load(os.path.join(HERE, "examples.npz"), allow_pickle=True)
    w = "efe96181"
    if f"{w}__dist" not in ex:
        print("fig6 skip (no example)"); return
    d = ex[f"{w}__dist"]; am = ex[f"{w}__alias_modes"]
    err = ex.get(f"{w}__err"); spread = ex.get(f"{w}__spread")
    n = min(len(d), len(am)); d, am = d[:n], am[:n]
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    inzone = am >= 2
    # 区間陰影
    for a in ax:
        a.fill_between(d, 0, 1, where=inzone, transform=a.get_xaxis_transform(),
                       color="orange", alpha=0.12, step="mid")
    if err is not None:
        m = min(n, len(err))
        ax[0].plot(d[:m], err[:m], color="crimson", lw=0.8, label="|誤差| [ft] (真値・採点のみ)")
    if spread is not None:
        m = min(n, len(spread))
        ax[0].plot(d[:m], spread[:m], color="navy", lw=0.8, alpha=0.8, label="seed-spread (真値不要)")
    ax[0].set_ylabel("ft"); ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title(f"fig6 エイリアス区間マップ (井 {w}=CBW最悪)\n橙陰影=エイリアス区間(modes>=2)。"
                    "誤差は区間内で増大するが spread は低いまま=自信満々に誤る")
    ax[1].plot(d, am, color="darkorange", lw=0.8)
    ax[1].axhline(2, color="k", ls=":", lw=0.8)
    ax[1].set_ylabel("alias_modes"); ax[1].set_xlabel("PSからのMD距離 [ft]")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig6_interval_map.png"), dpi=110); plt.close(fig)
    print("fig6 ok")


def main():
    for fn in (fig1_intuition, fig2_likelihood_heatmap, fig3_prevalence,
               fig4_perwell_detect, fig5_perpoint_cbw, fig6_interval_map):
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__} FAILED: {e}")


if __name__ == "__main__":
    main()
