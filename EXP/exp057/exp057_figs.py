#!/usr/bin/env python3
"""exp057 図 + 難易度相関 + 形成別 GR 比較。"""
import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.join(ROOT, "EXP", "exp057")
SURF6 = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

df = pd.read_csv(os.path.join(OUT, "exp057_well.csv"))

# ---- 難易度キャッシュ結合 ----
rep = []
def join(path, cols, ren):
    global df
    try:
        c = pd.read_csv(os.path.join(ROOT, path))
        c = c.rename(columns=ren)[["wid"] + list(ren.values())]
        df = df.merge(c, on="wid", how="left")
        rep.append(f"joined {path}: {list(ren.values())}")
    except Exception as ex:
        rep.append(f"join FAIL {path}: {ex}")

join("EXP/exp019/cache_well_stats.csv", None, {"seed_std_max": "seed_std_max"})
join("EXP/exp055/exp055_well.csv", None, {"flat": "pers_rmse", "final": "uk_rmse", "rawuk": "rawuk_rmse"})

# ---------- FIG1: ラベル移送恒等式 ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].hist(df.formf_resid_std_max, bins=40, color="steelblue")
ax[0].set_title("(A) 恒等式 form_f = TVT + Z − b_f の残差 std\n(全6列の最大, 単位ft)")
ax[0].set_xlabel("残差 std [ft]"); ax[0].axvline(0.5, color="r", ls="--", label="0.5ft 離散化床")
ax[0].legend()
bf = df.bf_vs_typewell_max.clip(upper=20)
ax[1].hist(bf, bins=40, color="indianred")
ax[1].set_title("(A) 復元 b̂_f と typewell 地層上端の差\n(95%が≤0.5ft=完全一致, 尾は不一致井)")
ax[1].set_xlabel("|b̂_f − typewell top| [ft] (20でクリップ)")
ax[1].axvline(0.5, color="k", ls="--")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig1_label_transfer.png"), dpi=110); plt.close()

# ---------- FIG2: GR 一致分布 ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].hist(df.k_corr.dropna(), bins=40, color="seagreen", alpha=.7, label="known")
ax[0].hist(df.all_corr.dropna(), bins=40, color="orange", alpha=.5, label="known+eval")
ax[0].axvline(df.k_corr.median(), color="seagreen", ls="--")
ax[0].set_title("(C) corr(GR_horizontal, GR_typewell(TVT))\n中央 known=%.2f" % df.k_corr.median())
ax[0].set_xlabel("Pearson corr"); ax[0].legend()
ax[1].hist(df.all_bias.dropna().clip(-8, 8), bins=40, color="purple")
ax[1].set_title("(C) GR レベル差 median(GR_h − GR_tw)\n中央 %.2f GR" % df.all_bias.median())
ax[1].set_xlabel("GR bias")
ax[2].hist(df.all_rmse.dropna().clip(0, 30), bins=40, color="brown")
ax[2].set_title("(C) 深度マッチ GR-RMSE\n中央 %.1f GR (=横不均質+エイリアス残差)" % df.all_rmse.median())
ax[2].set_xlabel("GR RMSE")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_gr_consistency.png"), dpi=110); plt.close()

# ---------- FIG4: 評価ゾーンの地層占有 ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
vc = df.eval_n_form.value_counts().sort_index()
ax[0].bar(vc.index.astype(int).astype(str), vc.values, color="teal")
ax[0].set_title("(D) 評価ゾーンがまたがる地層数\n%.0f%%の井で 1 形成のみ" % (100*(df.eval_n_form<=1).mean()))
ax[0].set_xlabel("eval が含む形成数")
ax[1].hist(df.eval_dom_frac.dropna(), bins=30, color="darkcyan")
ax[1].set_title("(D) 評価ゾーン主要形成の占有率\n中央 %.2f" % df.eval_dom_frac.median())
ax[1].set_xlabel("dominant formation fraction")
ax[2].hist(df.eval_same_as_lastknown.dropna(), bins=30, color="darkgreen")
ax[2].set_title("(D) eval 形成 = 最終known点の形成 の割合\n平均 %.2f → persistenceは“同一層に留まる”" % df.eval_same_as_lastknown.mean())
ax[2].set_xlabel("frac(eval == last-known formation)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig4_eval_occupancy.png"), dpi=110); plt.close()

# ---------- FIG6: 一致度 vs 難易度 ----------
def corr_str(a, b):
    m = np.isfinite(df[a]) & np.isfinite(df[b])
    if m.sum() < 20: return np.nan, np.nan
    r = stats.spearmanr(df[a][m], df[b][m]).correlation
    return r, m.sum()

pairs = [("all_corr", "pers_rmse"), ("all_corr", "uk_rmse"), ("all_corr", "seed_std_max"),
         ("all_rmse", "seed_std_max"), ("eval_same_as_lastknown", "pers_rmse"),
         ("eval_n_form", "pers_rmse")]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
for k, (a, b) in enumerate(pairs):
    r, n = corr_str(a, b)
    axx = ax[k // 3][k % 3]
    if b in df.columns and a in df.columns:
        m = np.isfinite(df[a]) & np.isfinite(df[b])
        axx.scatter(df[a][m], df[b][m], s=8, alpha=.35, color="navy")
        axx.set_xlabel(a); axx.set_ylabel(b)
        axx.set_title(f"Spearman ρ = {r:.3f}  (n={n})")
        if b in ("pers_rmse", "uk_rmse", "seed_std_max"):
            axx.set_ylim(top=np.nanpercentile(df[b], 98))
fig.suptitle("(E) typewell-horizontal 整合性 指標 vs 難易度(seed_std / persistence誤差 / UK誤差)", y=1.0)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig6_consistency_vs_difficulty.png"), dpi=110); plt.close()

# ---------- FIG5: GR_h(TVT) vs GR_tw(TVT) 重ね描き(良い/悪い 各3井) ----------
good = df.dropna(subset=["all_corr"]).nlargest(3, "all_corr").wid.tolist()
bad = df.dropna(subset=["all_corr"]).nsmallest(3, "all_corr").wid.tolist()
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for col, (wid, tag, rr) in enumerate(
        [(w, "高整合", df[df.wid==w].all_corr.iloc[0]) for w in good] +
        [(w, "低整合", df[df.wid==w].all_corr.iloc[0]) for w in bad]):
    r_, c_ = divmod(col, 3); r_ = col // 3; c_ = col % 3
    ax = axes[r_][c_]
    h = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv")).dropna(subset=["TVT","GR"]).sort_values("TVT")
    hh = h.dropna(subset=["TVT","GR"])
    ax.plot(tw.GR, tw.TVT, color="black", lw=1.2, label="typewell GR(TVT)")
    ax.scatter(hh.GR, hh.TVT, s=5, color="crimson", alpha=.4, label="horizontal GR@TVT")
    ax.invert_yaxis()
    ax.set_title(f"{wid}  {tag} corr={rr:.2f}")
    ax.set_xlabel("GR"); ax.set_ylabel("TVT [ft]")
    if col == 0: ax.legend(fontsize=8)
fig.suptitle("(C) 横GR を真TVTで深度合わせ → typewell GR柱状と比較(上=高整合 下=低整合)", y=1.0)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig5_gr_overlay_examples.png"), dpi=110); plt.close()

# ---------- レポート ----------
def q(s): return f"med={s.median():.3f} mean={s.mean():.3f} [{s.quantile(.05):.3f},{s.quantile(.95):.3f}]"
lines = []
lines.append("="*70)
lines.append("exp057: typewell TVT-Geology vs horizontal TVT-Geology  (n=%d 井)" % len(df))
lines.append("="*70)
for r in rep: lines.append("  "+r)
lines.append("")
lines.append("[A] ラベル移送(恒等式 form_f = TVT + Z - b_f)")
lines.append("  恒等式残差 std(6列max): " + q(df.formf_resid_std_max) + "  ft  => 丸め床=完全な代数恒等式")
lines.append("  |b̂_f - typewell地層上端| max: " + q(df.bf_vs_typewell_max) + "  ft")
lines.append("    <=0.5ft(=完全一致): %.1f%%   >10ft(不一致尾): %.1f%%" % (100*(df.bf_vs_typewell_max<=0.5).mean(), 100*(df.bf_vs_typewell_max>10).mean()))
lines.append("  typewell 形成数 n_geol: " + q(df.n_geol) + "  (6列はその地域マーカ部分集合)")
lines.append("  6マーカが typewell に全在: %.1f%%  (5在=%d井, 4在=%d井)" % (100*(df.n_surf6_in_tw==6).mean(),(df.n_surf6_in_tw==5).sum(),(df.n_surf6_in_tw==4).sum()))
lines.append("")
lines.append("[C] GR による独立検証 (horizontal GR vs typewell GR(TVT))")
lines.append("  corr known     : " + q(df.k_corr))
lines.append("  corr known+eval: " + q(df.all_corr))
lines.append("  level bias     : " + q(df.all_bias) + "  GR")
lines.append("  depth-match RMSE: " + q(df.all_rmse) + "  GR  (=横不均質+GRエイリアス残差)")
lines.append("  典型被覆率 all_cov: " + q(df.all_cov))
lines.append("")
lines.append("[D] 評価ゾーンの地層占有")
lines.append("  eval が 1 形成のみ: %.1f%% / dom_frac>=0.9: %.1f%%" % (100*(df.eval_n_form<=1).mean(),100*(df.eval_dom_frac>=0.9).mean()))
lines.append("  eval == 最終known形成 (mean frac): %.3f" % df.eval_same_as_lastknown.mean())
lines.append("  eval が別形成へ移る井(<0.5): %d  (geosteering で層を出る=persistence不利候補)" % (df.eval_same_as_lastknown<0.5).sum())
lines.append("")
lines.append("[E] 整合性 vs 難易度 (Spearman ρ)")
for a, b in pairs:
    r, n = corr_str(a, b)
    lines.append("  %-26s vs %-14s : ρ=%.3f (n=%d)" % (a, b, r, n))
rep_txt = "\n".join(lines)
open(os.path.join(OUT, "exp057_report.txt"), "w").write(rep_txt)
print(rep_txt)
print("\nfigs: fig1_label_transfer, fig2_gr_consistency, fig4_eval_occupancy, fig5_gr_overlay_examples, fig6_consistency_vs_difficulty")
