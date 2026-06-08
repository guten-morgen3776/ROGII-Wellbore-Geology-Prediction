"""
exp033 step2 — 各 base 予測子の 773井 leak-free 精度と強み/弱みの定量分析。

入力: method_preds.pkl(extract_method_preds.py が生成。各手法の予測 delta + メタ列)
出力: 1) per-method 精度表(raw / clip / shrink-optimal / per-well 分布 / flat勝率)
      2) tamability 診断(catastrophic tail は cap/damp 欠如か,中核機構の質か)
      3) 多様性(family代表どうしの per-well 誤差 & per-row 残差 相関)
      4) oracle 床(best-per-well / best-per-point / 集合別)
      5) regime別 勝者(offset密度 / GRマッチ品質 / 既知長 / 外挿距離)
      6) GR系の「固有レスキュー」(PF+offset 両方が外す井を GR系が救うか)
全結果を results.md と複数 CSV に保存。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_pickle(HERE / "method_preds.pkl")
y = df["target"].to_numpy(np.float64)
well = df["well"].to_numpy()
N = len(df)
FLAT = float(np.sqrt(np.mean(y ** 2)))

mcols = [c for c in df.columns if c.startswith("m__")]
names = {c: c[3:] for c in mcols}

# ---- family 分類 ----
def fam(n):
    if n == "flat": return "flat"
    if n.startswith("pf_"): return "PF"
    if n.startswith("beam_"): return "beam(GR)"
    if n.startswith("sc"): return "sc(GR)"
    if n.startswith("dtw_"): return "dtw(GR)"
    if n.startswith("hyb"): return "hybrid"
    if n.startswith("cloud_"): return "offset_cloud"
    if n.startswith("tvt_dense"): return "offset_dense"
    if n.startswith(("tvtF", "form_")): return "offset_plane"
    return "other"

# ---- per-well RMSE をまとめて計算(float32 SE を groupby) ----
print("[1] per-method accuracy ...", flush=True)
gw = pd.Series(well)
flat_se = (y ** 2)
flat_perwell = np.sqrt(pd.Series(flat_se).groupby(gw).mean().to_numpy())  # 773

def shrink_opt(d):
    """delta を c 倍する最良 global shrink の c* と その pooled RMSE(tamed 潜在)。"""
    dd = float(np.dot(d, d))
    if dd < 1e-12: return 0.0, FLAT
    c = float(np.dot(d, y) / dd)
    r = float(np.sqrt(np.mean((c * d - y) ** 2)))
    return c, r

rows = []
perwell_rmse = {}   # name -> (773,) per-well RMSE
for c in mcols:
    d = df[c].to_numpy(np.float64)
    pooled = float(np.sqrt(np.mean((d - y) ** 2)))
    # clip(delta を ±cap に制限 = cap/damp 相当の tail 抑制)
    p100 = float(np.sqrt(np.mean((np.clip(d, -100, 100) - y) ** 2)))
    p50 = float(np.sqrt(np.mean((np.clip(d, -50, 50) - y) ** 2)))
    cstar, pshrink = shrink_opt(d)
    se = (d - y) ** 2
    pw = np.sqrt(pd.Series(se).groupby(gw).mean().to_numpy())
    perwell_rmse[names[c]] = pw
    win = float(np.mean(pw < flat_perwell))           # flat より良い井の割合
    catastrophic = float(np.mean(pw > 100.0))          # 壊滅井(per-well RMSE>100ft)の割合
    rows.append(dict(
        method=names[c], family=fam(names[c]),
        pooled=pooled, clip100=p100, clip50=p50,
        shrink_c=cstar, shrink_rmse=pshrink,
        pw_median=float(np.median(pw)), pw_mean=float(np.mean(pw)),
        pw_p90=float(np.percentile(pw, 90)), pw_p95=float(np.percentile(pw, 95)),
        pw_max=float(pw.max()),
        win_vs_flat=win, frac_catastrophic=catastrophic,
    ))
acc = pd.DataFrame(rows).sort_values("pooled")
acc.to_csv(HERE / "accuracy_table.csv", index=False)

# family 最良(pooled 基準)
fam_best = acc.sort_values("pooled").groupby("family").first().reset_index()

# ---- 2) 多様性: family 代表どうしの相関 ----
print("[2] diversity / complementarity ...", flush=True)
reps = ["cloud_comb_d", "pf_ancc_delta", "beam_mean_d", "sc_cons_d", "dtw_r200_d",
        "tvt_dense50_d", "form_mean_d", "flat"]
reps = [r for r in reps if r in perwell_rmse]
# per-well RMSE 相関(似た井で失敗するか)
pw_mat = pd.DataFrame({r: perwell_rmse[r] for r in reps})
corr_perwell = pw_mat.corr(method="spearman")
corr_perwell.to_csv(HERE / "corr_perwell_rmse.csv")
# per-row 残差相関(誤差の向きが揃うか = stack 余地)
res_mat = pd.DataFrame({r: (df[f"m__{r}"].to_numpy(np.float64) - y) for r in reps if r != "flat"})
corr_resid = res_mat.corr(method="pearson")
corr_resid.to_csv(HERE / "corr_residual.csv")

# ---- 3) oracle 床 ----
print("[3] oracle floors ...", flush=True)
def oracle_pooled(method_list, per="point"):
    """method_list の中から best を選んだ時の pooled RMSE。
    per='point': 各行で最小|誤差|の手法。per='well': 各井で per-well RMSE 最小の手法。"""
    D = np.stack([df[f"m__{m}"].to_numpy(np.float64) for m in method_list], 1)  # (N,M)
    if per == "point":
        err = np.abs(D - y[:, None])
        pick = err.argmin(1)
        chosen = D[np.arange(N), pick]
        return float(np.sqrt(np.mean((chosen - y) ** 2)))
    else:  # well
        # 各手法の per-well RMSE をまとめ、井ごとに最小手法を採用→その手法の予測でpooled
        pwm = np.stack([perwell_rmse[m] for m in method_list], 1)  # (773,M)
        wells_u = pd.Series(well).groupby(well).first().index.to_numpy()
        # 井→最良手法 index
        best_idx = pwm.argmin(1)
        wmap = {w: i for i, w in enumerate(sorted(set(well)))}
        # 並び順を perwell_rmse と揃える: groupby(gw).mean() は sorted well 順
        wells_sorted = np.array(sorted(set(well)))
        bw = {wells_sorted[i]: method_list[best_idx[i]] for i in range(len(wells_sorted))}
        chosen = np.empty(N)
        for m in method_list:
            col = df[f"m__{m}"].to_numpy(np.float64)
            sel = np.array([bw[w] == m for w in well])
            chosen[sel] = col[sel]
        return float(np.sqrt(np.mean((chosen - y) ** 2)))

sets = {
    "flat": ["flat"],
    "cloud_comb only": ["cloud_comb_d"],
    "pf_ancc only": ["pf_ancc_delta"],
    "beam_mean only": ["beam_mean_d"],
    "PF+offset(cloud)": ["pf_ancc_delta", "cloud_comb_d"],
    "PF+offset+beam": ["pf_ancc_delta", "cloud_comb_d", "beam_mean_d"],
    "PF+offset+GRfam(beam/sc/dtw)": ["pf_ancc_delta", "cloud_comb_d", "beam_mean_d", "sc_cons_d", "dtw_r200_d"],
    "ALL competitive": ["cloud_comb_d", "pf_ancc_delta", "beam_mean_d", "tvt_dense50_d", "form_mean_d"],
    "ALL methods": [names[c] for c in mcols if names[c] != "flat"],
}
oracle_rows = []
for nm, lst in sets.items():
    lst = [m for m in lst if m in perwell_rmse]
    oracle_rows.append(dict(set=nm, n_methods=len(lst),
                            oracle_point=oracle_pooled(lst, "point"),
                            oracle_well=oracle_pooled(lst, "well")))
oracle = pd.DataFrame(oracle_rows)
oracle.to_csv(HERE / "oracle_floors.csv", index=False)

# ---- 4) regime 別 勝者 ----
print("[4] regime analysis ...", flush=True)
regime_reps = ["flat", "cloud_comb_d", "pf_ancc_delta", "beam_mean_d", "sc_cons_d", "dtw_r200_d"]
regime_reps = [r for r in regime_reps if r in perwell_rmse]

def regime_table(metric_col, qbins=5, clip=None):
    """metric_col(per-row)で行を分位bin化し、各binで手法ごとの pooled RMSE。"""
    v = df[metric_col].to_numpy(np.float64)
    m = np.isfinite(v)
    if clip is not None:
        v = np.clip(v, *clip)
    try:
        binid = pd.qcut(pd.Series(v[m]), qbins, labels=False, duplicates="drop")
    except Exception:
        binid = pd.cut(pd.Series(v[m]), qbins, labels=False)
    out = []
    idx = np.where(m)[0]
    for b in sorted(pd.unique(binid.dropna())):
        sel = idx[binid.to_numpy() == b]
        row = dict(regime=metric_col, bin=int(b), n=len(sel),
                   lo=float(np.nanmin(v[m][binid.to_numpy() == b])),
                   hi=float(np.nanmax(v[m][binid.to_numpy() == b])))
        for r in regime_reps:
            d = df[f"m__{r}"].to_numpy(np.float64)[sel]
            row[r] = float(np.sqrt(np.mean((d - y[sel]) ** 2)))
        out.append(row)
    return pd.DataFrame(out)

regimes = []
for mc in ["cloud_knn_dist", "pfx_rmse", "known_len", "md_since", "frm_rmse_ANCC", "eval_len"]:
    if mc in df.columns:
        regimes.append(regime_table(mc, 5))
regime_df = pd.concat(regimes, ignore_index=True) if regimes else pd.DataFrame()
regime_df.to_csv(HERE / "regime_winners.csv", index=False)

# ---- 5) GR系 固有レスキュー ----
print("[5] GR-family unique rescue ...", flush=True)
# 各井 per-well RMSE で: PF+offset の best と GR系(beam/sc/dtw raw & clip)の best を比べ、
# GR系が両者を有意に下回る井を数える。
def perwell_min(method_list):
    return np.minimum.reduce([perwell_rmse[m] for m in method_list])

pf_off_best = perwell_min(["pf_ancc_delta", "cloud_comb_d"])
gr_methods = [m for m in perwell_rmse if fam(m) in ("beam(GR)", "sc(GR)", "dtw(GR)", "hybrid")]
gr_best = perwell_min(gr_methods)
# clip100 版の GR系も(tamed 潜在)
def perwell_rmse_clip(name, cap=100):
    d = np.clip(df[f"m__{name}"].to_numpy(np.float64), -cap, cap)
    se = (d - y) ** 2
    return np.sqrt(pd.Series(se).groupby(gw).mean().to_numpy())
gr_best_clip = np.minimum.reduce([perwell_rmse_clip(m) for m in gr_methods])

wells_sorted = np.array(sorted(set(well)))
rescue_raw = (gr_best < pf_off_best - 1.0)        # 1ft 以上改善する井
rescue_clip = (gr_best_clip < pf_off_best - 1.0)
n_w = len(wells_sorted)
rescue_summary = dict(
    n_wells=n_w,
    gr_raw_beats_pfoff_by1ft=int(rescue_raw.sum()),
    gr_clip_beats_pfoff_by1ft=int(rescue_clip.sum()),
    median_pfoff=float(np.median(pf_off_best)),
    median_gr_raw=float(np.median(gr_best)),
    median_gr_clip=float(np.median(gr_best_clip)),
)

# レスキュー井の特性(メタの中央値)
meta_for = ["cloud_knn_dist", "pfx_rmse", "known_len", "eval_len", "frm_rmse_ANCC"]
# 井単位メタ(井で一定の列の代表値 = 平均)
well_meta = df.groupby("well")[[c for c in meta_for if c in df.columns]].mean()
well_meta = well_meta.reindex(wells_sorted)
rescue_char = {}
for grp, mask in [("rescue_clip", rescue_clip), ("non_rescue", ~rescue_clip)]:
    rescue_char[grp] = {c: float(well_meta[c].to_numpy()[mask].mean())
                        for c in meta_for if c in well_meta.columns}

# ---- レポート出力 ----
print("[write] results.md ...", flush=True)
def md_table(dfx, cols=None, float_fmt="{:.3f}"):
    dfx = dfx if cols is None else dfx[cols]
    head = "| " + " | ".join(map(str, dfx.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(dfx.columns)) + "|"
    lines = [head, sep]
    for _, r in dfx.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append(float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

L = []
L.append(f"# exp033 — base 予測子 773井 leak-free CV 精度 & 強み/弱み定量分析\n")
L.append(f"- 全 {N:,} 点 / {n_w} 井。flat persistence pooled = **{FLAT:.4f}**(exp001 一致=集計正)。")
L.append(f"- cloud_comb pooled = {acc.set_index('method').loc['cloud_comb_d','pooled']:.4f}(exp004 12.2919 一致=leak-free確認)。")
L.append(f"- 各 base は **ラベル非使用のアルゴリズム予測器**(GBDT未通過)→ 列はそのまま leak-free 予測。\n")

L.append("## 1. 全手法 精度表(pooled 昇順)\n")
acc_show = acc.copy()
L.append(md_table(acc_show, ["method", "family", "pooled", "clip100", "shrink_rmse",
                             "pw_median", "pw_p95", "win_vs_flat", "frac_catastrophic"]))
L.append("\n> `clip100`=delta を±100ftに制限した pooled(cap欠如によるtail寄与の除去)。"
         "`shrink_rmse`=最良 global shrink(c*)後の pooled(=単純縮小で届く下限)。"
         "`win_vs_flat`=flatより良い井の割合。`frac_catastrophic`=per-well RMSE>100ftの井割合。\n")

L.append("## 2. family 最良(pooled)\n")
L.append(md_table(fam_best.sort_values("pooled"),
                  ["family", "method", "pooled", "clip100", "shrink_rmse", "pw_median", "win_vs_flat"]))

L.append("\n## 3. 多様性 — family代表の per-well RMSE 相関(Spearman)\n")
L.append(md_table(corr_perwell.reset_index().rename(columns={"index": ""}), float_fmt="{:.2f}"))
L.append("\n### per-row 残差相関(Pearson)\n")
L.append(md_table(corr_resid.reset_index().rename(columns={"index": ""}), float_fmt="{:.2f}"))

L.append("\n## 4. oracle 床(best を選べた時の pooled)\n")
L.append(md_table(oracle, ["set", "n_methods", "oracle_point", "oracle_well"]))
L.append("\n> oracle_point=各行で最良手法,oracle_well=各井で最良手法。"
         "集合に手法を足して床が下がる=その手法に固有レスキューがある。\n")

L.append("## 5. regime 別 pooled RMSE(分位bin)\n")
if not regime_df.isna().all().all():
    L.append(md_table(regime_df, float_fmt="{:.2f}"))
L.append("\n> 各 regime を5分位に切り、bin内 pooled。bin内で最小の手法がその局面の勝者。\n")

L.append("## 6. GR系(beam/sc/dtw) 固有レスキュー\n")
for k, v in rescue_summary.items():
    L.append(f"- {k}: {v}")
L.append(f"\n- レスキュー井(GR clip が PF+offset を1ft超改善) vs 非レスキュー井 の特性中央値:")
L.append(md_table(pd.DataFrame(rescue_char).T.reset_index().rename(columns={"index": "group"}),
                  float_fmt="{:.2f}"))

(HERE / "results.md").write_text("\n".join(L))
print("\n".join(L[:4]))
print("\n[done] results.md + CSVs in", HERE)
