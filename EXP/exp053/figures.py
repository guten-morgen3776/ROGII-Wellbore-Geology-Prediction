"""
exp053 — 「移動が少ないのに PF が不安定」な坑道の特徴(4図)。
  fig1  判別力: 低wander内で 不安定 vs 安定 を分ける特徴の AUC(family色分け, 弱いが一貫)
  fig2  4象限での主要特徴分布(z_range_eval / gs / gr_std_eval / nn5_dist)
  fig3  ★機序例示: 真TVT平坦なのに PF が偽の動きを捏造(Z波打ち×GR不適合) — 代表井
  fig4  実用: 不安定の中で『有害(low-wander)』を leak-free で見分けられない(AUC≈0.5)
使い方: EXP/exp008/.venv/bin/python EXP/exp053/figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))


def fig1_discrim():
    r = pd.read_csv(os.path.join(HERE, "metrics_discrim.csv")).sort_values("abs_auc", ascending=False).head(14)
    famcol = {"Z幾何(leak-free)": "#de2d26", "GR情報量/ノイズ(leak-free)": "#3182bd",
              "既知ゾーン動態(leak-free)": "#756bb1", "typewell被覆(leak-free)": "#31a354",
              "空間孤立(leak-free)": "#e6550d"}
    r = r.iloc[::-1]
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(y, r["auc"] - 0.5, left=0.5, color=[famcol.get(f, "gray") for f in r["family"]])
    ax.axvline(0.5, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(r["feat"], fontsize=9)
    ax.set_xlabel("AUC (不安定 vs 安定, 低wander井内)"); ax.set_xlim(0.40, 0.62)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in famcol.values()]
    ax.legend(h, famcol.keys(), fontsize=8, loc="lower right")
    ax.set_title("fig1 低wanderで不安定化する坑道の特徴(773井判別)\n"
                 "Z幾何(z_range/zdip)・GR不適合(gs/gr_std)・空間孤立が*僅かに*高い(最大AUC0.59=弱い)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_discrim.png"), dpi=110); plt.close(fig)
    print("fig1 ok")


def fig2_quad_dist():
    df = pd.read_csv(os.path.join(HERE, "merged_wells_jag.csv"))
    quads = ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]
    labels = ["低w×安定", "低w×不安定", "高w×安定", "高w×不安定"]
    cols = [("z_range_eval", "Z レンジ(eval) [ft]=幾何の波打ち"),
            ("gs", "gs=typewell-GR残差スケール(不適合)"),
            ("gr_std_eval", "GR std(eval)=GRノイズ"),
            ("nn5_dist", "第5近傍距離 [ft]=空間孤立")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, (c, title) in zip(ax, cols):
        data = [df.loc[df["quad"] == q, c].dropna().values for q in quads]
        bp = a.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
        for i, box in enumerate(bp["boxes"]):
            box.set_facecolor("#de2d26" if "不安定" in labels[i] else "#31a354"); box.set_alpha(0.6)
        a.set_title(title, fontsize=9); a.tick_params(axis="x", labelsize=8)
    fig.suptitle("fig2 4象限の特徴分布: 不安定(赤)は低wanderでも Zレンジ・gs・GRノイズ・孤立が高い(差は小)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_quad_dist.png"), dpi=110); plt.close(fig)
    print("fig2 ok")


def fig3_false_motion():
    ex = np.load(os.path.join(HERE, "example_trace.npz"), allow_pickle=True)
    w = "fa31da94"
    d = ex[f"{w}__dist"]; z = ex[f"{w}__z"]; gr = ex[f"{w}__gr"]
    true = ex[f"{w}__true"]; pers = ex[f"{w}__pers"]; mean = ex[f"{w}__mean"]; seeds = ex[f"{w}__seeds"]
    anchor = pers[0]
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
    # A: TVT(anchor基準) — 真は平坦, PFは偽の動きを捏造
    for k in range(len(seeds)):
        ax[0].plot(d, seeds[k] - anchor, color="gray", lw=0.5, alpha=0.35,
                   label="個々のseed予測(発散)" if k == 0 else None)
    ax[0].plot(d, true - anchor, color="k", lw=2.4, label="真のTVT(ほぼ平坦, 移動1.6ft)")
    ax[0].plot(d, pers - anchor, color="#31a354", lw=1.8, ls="--", label="persistence(=真に近い, rmse5.2)")
    ax[0].plot(d, mean - anchor, color="#de2d26", lw=2.0, label="PFアンサンブル予測(偽の動き, rmse16.9)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("TVT − anchor [ft]"); ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_title(f"fig3 ★機序: 移動が少ないのに PF が不安定=偽の動きを捏造 (井 {w})\n"
                    "真TVTは平坦(persistenceが正解)だが PF seed が発散し ~17ft の架空の移動を作る")
    # B: Z(波打ち=偽動の注入源)
    ax[1].plot(d, z - z[0], color="#3182bd", lw=1.0)
    ax[1].set_ylabel("Z − Z₀ [ft]")
    ax[1].set_title(f"Z(坑跡の縦変動, レンジ {np.ptp(z):.0f}ft): pos=TVT+Z なので Z波打ちが偽の rate を注入", fontsize=9)
    # C: GR(非情報=補正できない)
    ax[2].plot(d, gr, color="#756bb1", lw=0.6)
    ax[2].set_ylabel("GR [API]"); ax[2].set_xlabel("PSからのMD距離 [ft]")
    ax[2].set_title(f"水平GR(gs={float(ex[f'{w}__gs'][0]):.1f}=不適合大): 尤度が弱く偽の動きを補正できない", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_false_motion.png"), dpi=110); plt.close(fig)
    print("fig3 ok")


def fig4_actionable():
    a = pd.read_csv(os.path.join(HERE, "metrics_actionable.csv"))
    a["dev"] = (a["auc_harm"] - 0.5).abs()
    a = a.sort_values("dev", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(a))[::-1]
    ax.barh(y, a["auc_harm"] - 0.5, left=0.5, color="#888")
    ax.axvline(0.5, color="k", lw=1.0)
    ax.axvspan(0.45, 0.55, color="red", alpha=0.08)
    ax.set_yticks(y); ax.set_yticklabels(a["feat"], fontsize=9)
    ax.set_xlabel("AUC(特徴 → 有害な不安定 low-wander を当てる)"); ax.set_xlim(0.40, 0.62)
    ax.set_title("fig4 実用上の壁: 不安定井の中で『有害(low-wander,gain-1.9)』vs『有益(high-wander,gain+7.3)』を\n"
                 "leak-free特徴で見分けられない(全AUC≈0.5の赤帯内)=seed_stdゲートを精緻化して有害だけ避けるのは不可")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_actionable.png"), dpi=110); plt.close(fig)
    print("fig4 ok")


def main():
    for fn in (fig1_discrim, fig2_quad_dist, fig3_false_motion, fig4_actionable):
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__} FAILED: {e}")


if __name__ == "__main__":
    main()
