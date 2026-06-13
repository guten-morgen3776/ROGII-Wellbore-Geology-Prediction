"""
exp055 — 外挿度合い(ベクトル和 R) と RMSE の関係 解析

入力: exp055_well.pkl, exp055_point.npz (exp055_compute.py 生成)
出力: exp055_report.txt + fig1..fig4 (.png, 日本語ラベル japanize_matplotlib)
実行: EXP/exp008/.venv/bin/python EXP/exp055/exp055_analyze.py

問い:
  Q1 外挿度合いの定式化はあるか/ベクトル和か → 状況整理(README参照)。本スクリプトは
     ベクトル和 R(=|Σ単位ベクトル|/N)を第一級指標にして既存スカラ h と並べて評価。
  Q2 外挿度合い(R) と RMSE の関係:
     A) per-point: R 帯別 MAE / 相関(Pearson+Spearman) / 井内demean(per-point信号か)
     B) R vs h: どちらが誤差をよく説明するか(相関・高誤差検出AUC)
     C) 2D(h×R): R は h を超える追加情報を持つか
     D) per-well: 井平均 R ↔ 井 RMSE
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))


def spearman(x, y):
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))

def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def auc_score(score, label):
    """score 大ほど label(1=高誤差)であるべき、の AUC = P(score|pos > score|neg)。
    Mann-Whitney U / (n_pos n_neg)。大規模なので順位ベースで O(n log n)。"""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    # tie 平均化(近似: 厳密でなくても傾向把握には十分。ここでは厳密化)
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    pos = label == 1
    n_pos = int(pos.sum()); n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    well = pd.read_pickle(HERE / "exp055_well.pkl")
    P = np.load(HERE / "exp055_point.npz", allow_pickle=True)
    h = P["h"]; Rc = P["R_cloud"]; Rw = P["R_well"]; gap = P["gap"]
    aer = P["ae_raw"]; aef = P["ae_fin"]; ael = P["ae_flat"]; wid = P["wid"]
    n = well["n"].values

    def pooled(col, mask=None):
        v = well[col].values; nn = n
        if mask is not None:
            v = v[mask]; nn = nn[mask]
        return float(np.sqrt(np.sum(v ** 2 * nn) / nn.sum()))

    say("=" * 100)
    say("exp055 — 外挿度合い(ベクトル和 R)と RMSE の関係")
    say(f"wells={len(well)}  eval_points={len(h)}  "
        f"flat pooled={pooled('flat'):.4f}(期待15.9099)  "
        f"rawuk={pooled('rawuk'):.4f}  final={pooled('final'):.4f}")
    say("外挿度の2定式化: h=符号付き凸包距離(スカラ) / R=単位ベクトル和の長さ∈[0,1](方向)")
    say(f"  h>0(凸包外=外挿)割合 = {np.mean(h>0)*100:.1f}%  ← スカラはほぼ全点を内挿扱い")
    say(f"  R_cloud: median={np.median(Rc):.3f} p10={np.quantile(Rc,.1):.3f} p90={np.quantile(Rc,.9):.3f}")
    say(f"  R_well : median={np.median(Rw):.3f} p10={np.quantile(Rw,.1):.3f} p90={np.quantile(Rw,.9):.3f}")
    say("=" * 100)

    # ===================================================== A) per-point: R帯別 MAE
    say("\n【A】per-eval-point: ベクトル和 R_cloud の帯別 MAE(全 %d 点)" % len(h))
    Rbins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])
    idx = np.digitize(Rc, Rbins) - 1
    say(f"  {'R_cloud帯':>12} {'点数':>10} {'%':>6} {'MAE_raw':>9} {'MAE_fin':>9} {'MAE_flat':>9} "
        f"{'raw/flat':>8} {'fin/flat':>8}")
    for b in range(len(Rbins) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        mr, mf, ml = aer[m].mean(), aef[m].mean(), ael[m].mean()
        say(f"  {Rbins[b]:.1f}-{Rbins[b+1]:>4.1f}{'':>3} {int(m.sum()):>10} {m.mean()*100:>5.1f} "
            f"{mr:>9.2f} {mf:>9.2f} {ml:>9.2f} {mr/ml:>8.2f} {mf/ml:>8.2f}")
    lo = Rc < 0.3; hi = Rc > 0.7
    say(f"  → 内挿側 R<0.3 MAE_fin={aef[lo].mean():.2f} vs 外挿側 R>0.7 MAE_fin={aef[hi].mean():.2f} "
        f"(×{aef[hi].mean()/aef[lo].mean():.2f}); rawuk は ×{aer[hi].mean()/aer[lo].mean():.2f}")

    # ===================================================== B) R vs h: 相関 & AUC
    say("\n【B】どちらが誤差をよく説明するか(全点 per-point)")
    # サブサンプル(相関は重いので 60万点でも十分安定; ただし AUC は全点)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(h), size=min(600_000, len(h)), replace=False)
    for tag, ae in (("rawuk", aer), ("final", aef)):
        say(f"  -- 対 |誤差|_{tag} --")
        for nm, x in (("h(凸包距離)", h), ("R_cloud(ベクトル和)", Rc),
                      ("R_well(井重心和)", Rw), ("gap(角ギャップ)", gap)):
            pe = pearson(x[sub], ae[sub]); sp = spearman(x[sub], ae[sub])
            say(f"     {nm:22} Pearson={pe:+.3f}  Spearman={sp:+.3f}")
    # 高誤差点検出 AUC(label = |誤差|_final が上位 q の点)
    say("\n  高誤差点(|誤差|_final 上位)の検出 AUC(score大→誤差大であるべき):")
    for q in (0.90, 0.95, 0.99):
        thr = np.quantile(aef, q); lab = (aef > thr).astype(int)
        say(f"   閾値=p{int(q*100)}({thr:.1f}ft, pos={int(lab.sum())}): "
            f"h AUC={auc_score(h, lab):.3f}  R_cloud AUC={auc_score(Rc, lab):.3f}  "
            f"R_well AUC={auc_score(Rw, lab):.3f}  gap AUC={auc_score(gap, lab):.3f}")

    # ----- 井内 demean(between-well 交絡を除いた per-point 信号か) -----
    say("\n  ★井内 demean(各井で R・|誤差| の井平均を引く)= per-point 局在信号の純度")
    df = pd.DataFrame({"wid": wid, "h": h, "Rc": Rc, "Rw": Rw, "aef": aef, "aer": aer})
    g = df.groupby("wid")
    for col in ("h", "Rc", "Rw", "aef", "aer"):
        df[col + "_dm"] = df[col] - g[col].transform("mean")
    s2 = rng.choice(len(df), size=min(600_000, len(df)), replace=False)
    d = df.iloc[s2]
    for tag, ae_raw_col, ae_dm_col in (("final", "aef", "aef_dm"), ("rawuk", "aer", "aer_dm")):
        say(f"   -- {tag} --")
        for nm, raw_col, dm_col in (("h", "h", "h_dm"), ("R_cloud", "Rc", "Rc_dm"),
                                    ("R_well", "Rw", "Rw_dm")):
            r_raw = pearson(d[raw_col].values, d[ae_raw_col].values)
            r_dm = pearson(d[dm_col].values, d[ae_dm_col].values)
            say(f"     {nm:9} corr(生)={r_raw:+.3f}  corr(井内demean)={r_dm:+.3f}  "
                f"{'→between-well主' if abs(r_dm)<abs(r_raw)*0.5 else '→per-point残存'}")

    # ===================================================== C) 2D (h × R): 追加情報?
    say("\n【C】h を固定した中で R はさらに誤差を層別するか(2D MAE_final)")
    hbins = np.array([-1e9, -500, -100, 0, 200, 1e9])
    hlab = ["内挿<-500", "-500:-100", "-100:0", "0:200(外挿浅)", ">200(外挿深)"]
    rqs = np.array([0, 1 / 3, 2 / 3, 1.0])
    hi_idx = np.digitize(h, hbins) - 1
    hr_hdr = "h帯 vs R三分位"
    say(f"  {hr_hdr:>16} {'R低':>10} {'R中':>10} {'R高':>10}   (各セル MAE_final / n)")
    for b in range(len(hlab)):
        mb = hi_idx == b
        if mb.sum() < 100:
            continue
        # この h 帯内で R の三分位を切る
        rb = Rc[mb]; ab = aef[mb]
        qs = np.quantile(rb, rqs)
        cells = []
        for t in range(3):
            mt = (rb >= qs[t]) & ((rb <= qs[t + 1]) if t == 2 else (rb < qs[t + 1]))
            cells.append(f"{ab[mt].mean():.1f}/{int(mt.sum())//1000}k" if mt.sum() else "-")
        say(f"  {hlab[b]:>16} {cells[0]:>10} {cells[1]:>10} {cells[2]:>10}")
    say("  → 同じ h 帯内で R低→R高 で MAE が上がれば R は h を超える情報を持つ")

    # ===================================================== D) per-well
    say("\n【D】per-well: 井平均 外挿度 ↔ 井 RMSE(773井)")
    for nm, col in (("mean_R_cloud", "mean_R_cloud"), ("mean_R_well", "mean_R_well"),
                    ("mean_h", "mean_h"), ("frac_extrap", "frac_extrap"),
                    ("mean_gap", "mean_gap")):
        x = well[col].values
        say(f"  {nm:14}: corr(,final RMSE) P={pearson(x, well['final'].values):+.3f} "
            f"S={spearman(x, well['final'].values):+.3f}   "
            f"corr(,rawuk) P={pearson(x, well['rawuk'].values):+.3f}")
    # excess over flat(persistence を引いた純 UK 害/益)
    excess = well["final"].values - well["flat"].values
    say("  ★ final-flat(>0=UKがpersistenceに負け)との相関(外挿が害の方向か):")
    for nm, col in (("mean_R_cloud", "mean_R_cloud"), ("mean_h", "mean_h"),
                    ("frac_extrap", "frac_extrap")):
        say(f"     {nm:14}: P={pearson(well[col].values, excess):+.3f} "
            f"S={spearman(well[col].values, excess):+.3f}")

    _figs(well, h, Rc, Rw, aer, aef, ael, hbins, hlab)
    (HERE / "exp055_report.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n[done] exp055_report.txt + fig1..fig4")


def _figs(well, h, Rc, Rw, aer, aef, ael, hbins, hlab):
    # fig1: MAE vs R_cloud(raw/final/flat) + 点数
    fig, ax = plt.subplots(figsize=(8, 5))
    Rbins = np.linspace(0, 1, 21); cent = 0.5 * (Rbins[:-1] + Rbins[1:])
    idx = np.digitize(Rc, Rbins) - 1; idx = np.clip(idx, 0, len(cent) - 1)
    def band(ae): return np.array([ae[idx == b].mean() if (idx == b).sum() else np.nan
                                   for b in range(len(cent))])
    ax.plot(cent, band(aer), "o-", color="tab:blue", label="rawUK(素の面)")
    ax.plot(cent, band(aef), "o-", color="tab:green", label="final(damp後)")
    ax.plot(cent, band(ael), "s--", color="gray", label="flat(persistence)")
    ax.set(xlabel="外挿度 R = |Σ単位ベクトル|/N  (0=四方包囲/内挿 → 1=片側/外挿)",
           ylabel="平均 |誤差| (ft)", title="exp055-A: 外挿度(ベクトル和 R)と誤差")
    ax.legend(); ax.grid(alpha=.3)
    cnt = np.array([(idx == b).sum() for b in range(len(cent))])
    ax2 = ax.twinx(); ax2.bar(cent, cnt, width=0.04, alpha=.12, color="tab:blue")
    ax2.set_ylabel("点数", color="tab:blue"); ax2.set_yticks([])
    fig.tight_layout(); fig.savefig(HERE / "fig1_mae_vs_R.png", dpi=120); plt.close(fig)

    # fig2: 2D heatmap MAE_final over (h, R)
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = np.array([-2000, -500, -200, -50, 0, 100, 300, 1000])
    rb = np.linspace(0, 1, 11)
    hi = np.digitize(h, hb) - 1; ri = np.digitize(Rc, rb) - 1
    H = np.full((len(rb) - 1, len(hb) - 1), np.nan)
    Cnt = np.zeros_like(H)
    for i in range(len(hb) - 1):
        for j in range(len(rb) - 1):
            m = (hi == i) & (ri == j)
            if m.sum() >= 200:
                H[j, i] = aef[m].mean(); Cnt[j, i] = m.sum()
    im = ax.imshow(H, origin="lower", aspect="auto", cmap="viridis",
                   extent=[0, len(hb) - 1, 0, len(rb) - 1])
    ax.set_xticks(np.arange(len(hb) - 1) + .5)
    ax.set_xticklabels([f"{hb[i]:.0f}:{hb[i+1]:.0f}" for i in range(len(hb) - 1)], rotation=40, fontsize=8)
    ax.set_yticks(np.arange(len(rb) - 1) + .5)
    ax.set_yticklabels([f"{rb[j]:.1f}" for j in range(len(rb) - 1)], fontsize=8)
    ax.set(xlabel="h: 凸包距離帯(ft, 左=内挿/右=外挿)", ylabel="R: ベクトル和(下=囲/上=片側)",
           title="exp055-C: MAE_final の2D地図(h × R)")
    fig.colorbar(im, ax=ax, label="MAE_final (ft)")
    fig.tight_layout(); fig.savefig(HERE / "fig2_2d_h_R.png", dpi=120); plt.close(fig)

    # fig3: per-well mean_R_cloud vs well final RMSE
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].scatter(well["mean_R_cloud"], well["final"], s=10, alpha=.4, color="tab:green", label="final")
    ax[0].scatter(well["mean_R_cloud"], well["flat"], s=10, alpha=.25, color="gray", label="flat")
    ax[0].set(xlabel="井平均 R_cloud(ベクトル和)", ylabel="井 RMSE (ft)",
              title=f"exp055-D: 井平均ベクトル和 ↔ 井RMSE\n"
                    f"corr(R,final)={np.corrcoef(well['mean_R_cloud'], well['final'])[0,1]:+.2f}")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].scatter(well["frac_extrap"], well["final"], s=10, alpha=.4, color="tab:red")
    ax[1].set(xlabel="frac_extrap(凸包外割合, スカラ定義)", ylabel="井 final RMSE (ft)",
              title=f"参考: スカラ外挿割合 ↔ 井RMSE\n"
                    f"corr={np.corrcoef(well['frac_extrap'], well['final'])[0,1]:+.2f}")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig3_perwell.png", dpi=120); plt.close(fig)

    # fig4: R_cloud vs h hexbin colored by MAE_final(冗長性/直交性)
    fig, ax = plt.subplots(figsize=(8, 6))
    hh = np.clip(h, -1500, 1500)
    hb = ax.hexbin(hh, Rc, C=aef, reduce_C_function=np.mean, gridsize=40, cmap="magma", mincnt=50)
    ax.axvline(0, color="cyan", lw=1, ls=":")
    ax.set(xlabel="h: 符号付き凸包距離 (ft)", ylabel="R: ベクトル和",
           title="exp055: h と R の関係(色=MAE_final). 縦に色が変われば R は h と独立に効く")
    fig.colorbar(hb, ax=ax, label="MAE_final (ft)")
    fig.tight_layout(); fig.savefig(HERE / "fig4_h_vs_R.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
