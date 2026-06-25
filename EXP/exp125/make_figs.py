"""
exp125 — PF の「粒子散布 → 運動モデルの dip 補正」可視化。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp125/make_figs.py

図:
  fig1_one_step_anatomy.png      1ステップの解剖(地図/粒子分布/dip選択)
  fig2_cloud_evolution.png       粒子雲の時間発展(6スナップ)
  fig3_dip_correction.png        dip補正の全体像(pos と dip の MD 推移)
  fig4_examples_compare.png      具体例4井(成功3+発散1)の TVT 予測
  fig5_dip_selection.png         dip選択メカニズム((dip,TVT)平面の時間発展)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import japanize_matplotlib  # noqa: F401

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_instrument as P  # noqa: E402

OUT = ROOT / "EXP" / "exp125"
HERO = "5fb1c15f"
C_PRIOR, C_POST, C_TRUE, C_MOT, C_FLAT = "#9aa0a6", "#1a73e8", "#d93025", "#f9ab00", "#5f6368"


def load_run(wid, seed=0, npart=400, snaps=None):
    hw, tw = pf.load_well(wid)
    S = P.setup(hw, tw)
    gr = P.run(S, n_particles=npart, seed=seed, gr_on=True, snap_steps=snaps)
    mot = P.run(S, n_particles=npart, seed=seed, gr_on=False)
    return S, gr, mot


def smooth(a, w=51):
    if len(a) < w:
        return a
    k = np.ones(w) / w
    return np.convolve(a, k, mode="same")


# ============================================================ FIG 1
def _crossings(x, y, y0):
    """曲線 y(x) が水平線 y0 を横切る x を線形補間で全て返す。"""
    s = np.sign(y - y0)
    idx = np.where(np.diff(s) != 0)[0]
    out = []
    for i in idx:
        if y[i + 1] == y[i]:
            continue
        out.append(x[i] + (y0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return np.array(out)


def fig1(wid=HERO):
    hw, tw = pf.load_well(wid)
    S = P.setup(hw, tw)
    r = P.run(S, n_particles=400, seed=0, gr_on=True, snap_steps=list(range(S["n"])))
    # 「絞り込みが効く」step: resample発生かつ neff が低い(GRが強く効いた)を選ぶ
    cand = np.where(r["resampled"])[0]
    cand = cand[(cand > 40) & (cand < int(S["n"] * 0.7))]
    step = int(cand[np.argmin(r["neff"][cand])])
    sn = r["snaps"][step]

    fig = plt.figure(figsize=(15.5, 6.4))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.3)
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    ptvt = sn["prior_tvt"]; wp = sn["w_post"]
    lo, hi = ptvt.min() - 8, ptvt.max() + 8
    truet, pom = sn["true_tvt"], sn["post_pos_mean"] - sn["z"]
    p_lo, p_hi = np.percentile(ptvt, [5, 95])

    # --- (a) 型井GRマップ + GRの多義性 ---
    ax = fig.add_subplot(gs[0])
    msk = (tw_tvt >= lo - 25) & (tw_tvt <= hi + 25)
    ax.plot(tw_gr[msk], tw_tvt[msk], "-", color="#3c4043", lw=1.6, label="型井 GR 曲線(地図)")
    ax.axvline(sn["gr_obs"], color="#188038", ls="--", lw=1.6, label=f"観測GR={sn['gr_obs']:.0f}")
    cx = _crossings(tw_tvt[msk], tw_gr[msk], sn["gr_obs"])
    ax.scatter([sn["gr_obs"]] * len(cx), cx, color="#f9ab00", s=55, zorder=5,
               edgecolor="k", lw=0.5, label="GRが一致する候補TVT(多義)")
    ax.axhspan(p_lo, p_hi, color=C_PRIOR, alpha=0.25, label="運動の事前(粒子5–95%)")
    ax.axhline(pom, color=C_POST, ls=":", lw=1.6, label="事後平均TVT")
    ax.axhline(truet, color=C_TRUE, ls=":", lw=1.8, label="真のTVT")
    ax.set_ylim(hi, lo)
    ax.set_xlabel("GR [API]"); ax.set_ylabel("TVT [ft] (下ほど深い)")
    ax.set_title("(a) 型井GRマップ — 観測GRは複数TVTに一致(多義)。\n運動の事前が正しい枝を選ぶ", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")

    # --- (b) 粒子TVT分布: 運動の散布 → GRで絞り込み ---
    ax = fig.add_subplot(gs[1], sharey=ax)
    bins = np.linspace(lo, hi, 46)
    ax.hist(ptvt, bins=bins, orientation="horizontal", color=C_PRIOR, alpha=0.5,
            density=True, label="運動が撒いた粒子(事前)")
    ax.hist(ptvt, bins=bins, orientation="horizontal", weights=wp, color=C_POST, alpha=0.6,
            density=True, label="GR尤度で重み付け(事後)")
    order = np.argsort(ptvt)
    lk = sn["lk"][order] / sn["lk"].max()
    ax2 = ax.twiny()
    ax2.plot(lk, ptvt[order], color="#188038", lw=1.4, alpha=0.85)
    ax2.set_xlim(0, 1.05); ax2.set_xticks([])
    ax2.plot([], [], color="#188038", lw=1.4, label="GR尤度(規格化)")
    ax.axhline(pom, color=C_POST, ls=":", lw=1.6)
    ax.axhline(truet, color=C_TRUE, ls=":", lw=1.8)
    ax.set_xlabel("確率密度")
    ax.set_title(f"(b) 運動は広く撒く→GR尤度で絞り込む\n実効粒子 neff: 400→{sn['neff']:.0f}", fontsize=11)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

    # --- (c) (dip, TVT) 平面で GR が選ぶ dip 帯 ---
    ax = fig.add_subplot(gs[2])
    rate = sn["prior_rate"]
    ax.scatter(rate, ptvt, s=8, color=C_PRIOR, alpha=0.3, edgecolor="none")  # 全粒子(事前)
    sz = 10 + 2600 * wp
    sc = ax.scatter(rate, ptvt, c=wp, s=sz, cmap="plasma", edgecolor="none", alpha=0.9)  # 事後重み
    pdm, pdmp = sn["prior_dip_mean"], sn["post_dip_mean"]
    ax.axvline(pdm, color=C_PRIOR, ls="--", lw=1.6, label=f"事前平均dip={pdm:.3f}")
    ax.axvline(pdmp, color=C_POST, ls="--", lw=1.8, label=f"事後平均dip={pdmp:.3f}")
    ax.axhline(truet, color=C_TRUE, ls=":", lw=1.4, label="真TVT")
    ax.set_ylim(hi, lo)
    xr = np.percentile(rate, [1, 99])
    ax.set_xlim(min(xr[0], pdm) - 0.01, max(xr[1], pdmp) + 0.01)
    ax.set_xlabel("各粒子の dip (rate) [ft/ft]"); ax.set_ylabel("粒子のTVT [ft]")
    ax.set_title("(c) (dip, TVT) 平面 — 点の色/大きさ=事後重み\nGRはTVTと同時に dip も選ぶ(平均dipが右へ)", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02); cb.set_label("事後重み", fontsize=8)

    fig.suptitle(f"FIG1  PFの1ステップ解剖 — well {wid}, step {step} (MD≈{sn['md']:.0f}ft, リサンプル発生)\n"
                 f"運動モデルが粒子を撒き(事前)、型井GR尤度で重み付け(事後)→ 位置と dip を同時に補正",
                 fontsize=12.5, y=1.02)
    fig.savefig(OUT / "fig1_one_step_anatomy.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"fig1 done (step {step}, neff {sn['neff']:.0f})")


# ============================================================ FIG 2
def fig2(wid=HERO):
    hw, tw = pf.load_well(wid)
    S = P.setup(hw, tw)
    n = S["n"]
    steps = np.unique(np.linspace(int(n*0.04), n-1, 6).astype(int))
    r = P.run(S, n_particles=400, seed=0, gr_on=True, snap_steps=steps.tolist())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, st in zip(axes.ravel(), steps):
        sn = r["snaps"][st]
        ptvt = sn["prior_tvt"]
        c = np.median(ptvt)
        lo, hi = c - 22, c + 22
        bins = np.linspace(lo, hi, 50)
        ax.hist(ptvt, bins=bins, color=C_PRIOR, alpha=0.55, density=True, label="事前(運動)")
        ax.hist(ptvt, bins=bins, weights=sn["w_post"], color=C_POST, alpha=0.6, density=True, label="事後(GR後)")
        ax.axvline(sn["true_tvt"], color=C_TRUE, lw=1.8, label="真TVT")
        ax.axvline(sn["pred"], color="k", ls="--", lw=1.4, label="PF予測")
        err = sn["pred"] - sn["true_tvt"]
        ax.set_title(f"step {st}  MD≈{sn['md']:.0f}ft  Z={sn['z']:.0f}\n誤差={err:+.1f}ft  neff={sn['neff']:.0f}"
                     + ("  [resamp]" if sn["resampled"] else ""), fontsize=10)
        ax.set_xlabel("TVT [ft]"); ax.set_xlim(lo, hi)
        ax.set_yticks([])
    axes.ravel()[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"FIG2  粒子雲の時間発展 — well {wid}\n"
                 f"運動モデルで散布した雲(灰)を毎step型井GRで絞り込み(青)、真TVT(赤)を追う。"
                 f"雲はdip(と既知Z)に沿って移動", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig2_cloud_evolution.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig2 done")


# ============================================================ FIG 3
def fig3(wid=HERO):
    S, gr, mot = load_run(wid)
    md = gr["md_v"]
    last_pos = S["last_tvt"] + S["last_Z"]; ir = S["ir"]
    true_pos = gr["true_pos"]
    const_dip = last_pos + ir * (md - S["last_MD"])     # 一定dip外挿(運動モデルの初期傾き)
    true_dip = smooth(np.gradient(true_pos, md), 81)

    fig, (axT, axB) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    # --- pos vs MD ---
    axT.plot(md, true_pos, color=C_TRUE, lw=2.2, label="真の pos = TVT+Z(地層の縦位置)")
    axT.fill_between(md, gr["pos_band"][:, 0], gr["pos_band"][:, 4], color=C_POST, alpha=0.15,
                     label="GR-PF 粒子 5–95%")
    axT.plot(md, gr["post_pos_mean"], color=C_POST, lw=1.8, label="GR-PF 予測 pos(補正後)")
    axT.plot(md, mot["prior_pos_mean"], color=C_MOT, lw=1.6, ls="-", label="運動モデル単独 pos(GRなし)")
    axT.plot(md, const_dip, color=C_FLAT, lw=1.4, ls="--", label=f"一定dip外挿 (PS の dip={ir:+.3f})")
    axT.set_ylabel("pos = TVT + Z [ft]")
    axT.set_title(f"(上) 地層の縦位置 pos の追跡。運動モデル単独はdipが減衰し停滞→真からズレる。"
                  f"GR尤度が毎step引き戻し真を追う", fontsize=11)
    axT.legend(fontsize=9, loc="best")

    # --- dip vs MD ---
    axB.axhline(0, color="#cccccc", lw=0.8)
    axB.plot(md, true_dip, color=C_TRUE, lw=2.2, label="真の局所dip d(pos)/d(MD)")
    axB.plot(md, gr["post_dip_mean"], color=C_POST, lw=1.6, label="GR-PF 補正後dip(事後平均)")
    axB.plot(md, mot["prior_dip_mean"], color=C_MOT, lw=1.6, label="運動モデル単独dip(momentumで減衰)")
    axB.axhline(ir, color=C_FLAT, ls="--", lw=1.3, label=f"PSでの初期dip ir={ir:+.3f}")
    axB.set_xlabel("MD [ft]"); axB.set_ylabel("dip (rate) [ft/ft]")
    axB.set_title("(下) dip(=posの傾き)の推移。運動モデル単独はMOM=0.998で0へ減衰(dip喪失)。"
                  "GRはdipを真の値へ補正・維持", fontsize=11)
    axB.legend(fontsize=9, loc="best")
    rg = P.rmse(gr["pred"], gr["tvt_true"]); rm = P.rmse(mot["pred"], gr["tvt_true"])
    fig.suptitle(f"FIG3  dip補正の全体像 — well {wid}  (GR-PF RMSE {rg:.1f}ft vs 運動only {rm:.0f}ft)",
                 fontsize=13, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig3_dip_correction.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"fig3 done (GR {rg:.2f} / motion {rm:.1f})")


# ============================================================ FIG 4
def fig4():
    wells = [("5fb1c15f", "成功例: 上向きdip"), ("807f0298", "成功例: 最大dip(0.07)"),
             ("b977be4a", "成功例: 下向きdip(大井)"), ("b3388334", "発散例: GRが誤誘導(多峰の罠)")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (wid, lab) in zip(axes.ravel(), wells):
        S, gr, mot = load_run(wid)
        md = gr["md_v"]; t = gr["tvt_true"]
        flat = np.full_like(t, S["last_tvt"])
        ax.plot(md, t, color=C_TRUE, lw=2.0, label=f"真TVT")
        ax.plot(md, gr["pred"], color=C_POST, lw=1.5, label=f"GR-PF  {P.rmse(gr['pred'],t):.1f}ft")
        ax.plot(md, mot["pred"], color=C_MOT, lw=1.2, alpha=0.85, label=f"運動only {P.rmse(mot['pred'],t):.0f}ft")
        ax.plot(md, flat, color=C_FLAT, ls="--", lw=1.2, label=f"persistence {P.rmse(flat,t):.1f}ft")
        # 運動onlyが画面外に飛ぶので y を真値中心にクリップ
        lo, hi = t.min() - 25, t.max() + 25
        ax.set_ylim(hi, lo)
        ax.set_title(f"{wid} — {lab}", fontsize=11)
        ax.set_xlabel("MD [ft]"); ax.set_ylabel("TVT [ft]")
        ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("FIG4  具体例4井の評価ゾーンTVT予測 — 運動モデル単独(橙)は破綻、GR補正(青)が真(赤)を追う。\n"
                 "右下は失敗例: 型井GRが多峰で別地層に引き寄せられ persistence より悪化", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig4_examples_compare.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig4 done")


# ============================================================ FIG 5
def fig5(wid=HERO):
    hw, tw = pf.load_well(wid)
    S = P.setup(hw, tw)
    n = S["n"]
    steps = [int(n*0.12), int(n*0.45), int(n*0.85)]
    r = P.run(S, n_particles=400, seed=0, gr_on=True, snap_steps=steps)
    true_dip = smooth(np.gradient(r["true_pos"], r["md_v"]), 81)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    sc = None
    for ax, st in zip(axes, steps):
        sn = r["snaps"][st]
        ptvt = sn["prior_tvt"]; rate = sn["prior_rate"]; wp = sn["w_post"]
        ax.scatter(rate, ptvt, s=8, color=C_PRIOR, alpha=0.3, edgecolor="none")  # 全粒子(事前)
        sz = 10 + 2600 * wp
        sc = ax.scatter(rate, ptvt, c=wp, s=sz, cmap="plasma", edgecolor="none", alpha=0.9)
        ax.axhline(sn["true_tvt"], color=C_TRUE, lw=1.6, ls=":", label="真TVT")
        ax.axvline(true_dip[st], color=C_TRUE, lw=1.6, ls="-", alpha=0.7, label=f"真dip≈{true_dip[st]:.3f}")
        ax.axvline(sn["prior_dip_mean"], color=C_PRIOR, lw=1.5, ls="--", label=f"事前dip={sn['prior_dip_mean']:.3f}")
        ax.axvline(sn["post_dip_mean"], color=C_POST, lw=1.8, ls="--", label=f"事後dip={sn['post_dip_mean']:.3f}")
        c = np.median(ptvt)
        ax.set_ylim(c + 16, c - 16)
        xr = np.percentile(rate, [1, 99])
        ax.set_xlim(min(xr[0], true_dip[st]) - 0.012, max(xr[1], sn["post_dip_mean"]) + 0.012)
        ax.set_xlabel("粒子の dip (rate) [ft/ft]")
        if ax is axes[0]:
            ax.set_ylabel("粒子のTVT [ft]")
        ax.set_title(f"step {st}  MD≈{sn['md']:.0f}ft", fontsize=11)
        ax.legend(fontsize=8, loc="lower left")
    fig.subplots_adjust(top=0.80, bottom=0.12, wspace=0.2)
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02); cb.set_label("事後重み(GR尤度)", fontsize=9)
    fig.suptitle(f"FIG5  dip選択メカニズム — well {wid}。各点=1粒子の(dip, TVT)、色/大きさ=GR事後重み。\n"
                 f"GRは高尤度の(dip,TVT)だけ残し(resampleがrateも複製)、平均dip(青)を運動の提案(灰)から真dip(赤)へ寄せる",
                 fontsize=12.5, y=0.99)
    fig.savefig(OUT / "fig5_dip_selection.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig5 done")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print("ALL DONE")
