"""
exp026 step4: 仮説の利用価値プローブ

確定事項(step2/3):
  - typewell 割り当ては空間テッセレーション(近傍の89.8%が同group, 25x lift)
  - GR形状は群内ほぼ同一・群境界で階段ジャンプ(同group除外すると距離無相関 ~29-30)

ならば「自分の typewell が空間近傍のコンセンサスから外れている井」=
typewell 割り当てが地質的に怪しい井 → PF が外す井 ではないか?
(exp015 の宿題「spatial不一致 gate」を typewell 側で作る)

検証:
  1) 各 well の空間近傍 K の typewell との GR best-align RMSE(min/median)
     + 近傍の多数決 group と自分の group の不一致 (group_outlier)
  2) これらと PF 誤差(rmse_pf, pf-pers, pf-knn)の相関 / 層別
  3) 層厚 variogram の nan 修正版(同group除外で勾配が残るか)
  4) 被覆: eval TVT が assigned typewell の範囲を超える井はどれだけあるか(PF外挿リスク)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_spatial import best_align_rmse, THK_COLS

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main():
    df = pd.read_csv(OUT / "table.csv").reset_index(drop=True)
    tpl = np.load(OUT / "tw_templates.npz")
    cmp = pd.read_csv(ROOT / "EXP" / "exp018" / "compare3_master.csv").rename(columns={"wid": "case"})
    df = df.merge(cmp[["case", "rmse_pers", "rmse_pf", "rmse_knn",
                       "seed_std_max", "nbr_dist_meanK", "true_drift_max"]], on="case", how="left")
    n = len(df)
    cases = df["case"].tolist()
    cx = df["cx"].to_numpy(); cy = df["cy"].to_numpy()
    grp = df["typewell_group"].to_numpy()

    D = np.sqrt((cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)

    # ---- 1) 空間近傍 typewell 整合特徴 ----
    K = 10
    feats = {k: np.full(n, np.nan) for k in
             ["tw_nn_rmse", "tw_med_rmse", "group_outlier", "nn_dist", "nn_same_grp"]}
    for i in range(n):
        nbr = order[i, :K]
        rs = []
        g1 = tpl[cases[i]]
        for j in nbr:
            g2 = tpl[cases[j]]
            r = best_align_rmse(g1[1], g2[1], g1[0], g2[0])
            rs.append(r)
        rs = np.array([x for x in rs if np.isfinite(x)])
        feats["tw_nn_rmse"][i] = rs.min() if rs.size else np.nan
        feats["tw_med_rmse"][i] = np.median(rs) if rs.size else np.nan
        feats["nn_dist"][i] = D[i, nbr[0]]
        feats["nn_same_grp"][i] = float(grp[nbr[0]] == grp[i])
        # 近傍多数決 group と不一致か
        vals, cnts = np.unique(grp[nbr], return_counts=True)
        maj = vals[np.argmax(cnts)]
        feats["group_outlier"][i] = float(maj != grp[i])
    for k, v in feats.items():
        df[k] = v

    print("=" * 70)
    print("1) 空間-typewell 整合特徴 の分布")
    print("=" * 70)
    print(f"近傍多数決 group と不一致 (group_outlier) の井数: {int(df['group_outlier'].sum())}/{n} "
          f"({df['group_outlier'].mean()*100:.1f}%)")
    print(f"最近傍と同group の率: {df['nn_same_grp'].mean():.3f}")
    print(f"tw_nn_rmse(最良近傍とのGR-RMSE)  median={df['tw_nn_rmse'].median():.2f}  "
          f"p90={df['tw_nn_rmse'].quantile(.9):.2f}")

    print("\n" + "=" * 70)
    print("2) typewell 空間整合 と PF 誤差 の関係")
    print("=" * 70)
    pf = df["rmse_pf"]; pers = df["rmse_pers"]; knn = df["rmse_knn"]
    df["pf_minus_pers"] = pf - pers          # 正 = PF が persistence に負け
    df["pf_minus_knn"] = pf - knn
    for col in ["tw_nn_rmse", "tw_med_rmse", "group_outlier"]:
        c = df[[col, "rmse_pf", "pf_minus_pers", "pf_minus_knn"]].dropna()
        from scipy.stats import spearmanr
        r_pf = spearmanr(c[col], c["rmse_pf"]).statistic
        r_pp = spearmanr(c[col], c["pf_minus_pers"]).statistic
        print(f"  {col:14s}: spearman vs rmse_pf={r_pf:+.3f}  vs (pf-pers)={r_pp:+.3f}")

    # 層別: group_outlier の有無で PF 誤差
    print("\n  [group_outlier 層別の pooled RMSE]")
    for name, sub in [("整合 (outlier=0)", df[df.group_outlier == 0]),
                      ("不一致 (outlier=1)", df[df.group_outlier == 1])]:
        # pooled RMSE = sqrt(sum(rmse^2 * n)/sum(n)) を n 重みで(近似に rmse^2*n)
        w = sub["n"] if "n" in sub else 1
        def pooled(col):
            return np.sqrt((sub[col] ** 2 * sub["eval_n"]).sum() / sub["eval_n"].sum()) if "eval_n" in sub else sub[col].mean()
        print(f"    {name:18s} (n={len(sub):3d}): "
              f"PF={pooled('rmse_pf'):6.2f}  KNN={pooled('rmse_knn'):6.2f}  pers={pooled('rmse_pers'):6.2f}")

    # tw_nn_rmse 高い(=空間的に孤立した typewell) 上位 vs 下位
    print("\n  [tw_nn_rmse 五分位ごとの PF pooled RMSE]")
    df["q"] = pd.qcut(df["tw_nn_rmse"], 5, labels=False, duplicates="drop")
    for q in sorted(df["q"].dropna().unique()):
        sub = df[df.q == q]
        pooled = lambda col: np.sqrt((sub[col] ** 2 * sub["eval_n"]).sum() / sub["eval_n"].sum())
        print(f"    Q{int(q)} (tw_nn_rmse {sub.tw_nn_rmse.min():5.1f}-{sub.tw_nn_rmse.max():5.1f}, n={len(sub):3d}): "
              f"PF={pooled('rmse_pf'):6.2f}  pers={pooled('rmse_pers'):6.2f}  pf-pers={pooled('rmse_pf')-pooled('rmse_pers'):+.2f}")

    df.to_csv(OUT / "utility_table.csv", index=False)

    # ---- 3) 層厚 variogram (nan-aware) ----
    print("\n" + "=" * 70)
    print("3) 層厚 variogram (nan-aware, 同group除外で勾配が残るか)")
    print("=" * 70)
    thk = np.abs(df[THK_COLS].to_numpy(float))
    iu = np.triu_indices(n, 1)
    dd = D[iu]
    same = (grp[:, None] == grp[None, :])[iu]
    # nan-aware: 有効層のみで平均二乗 → 次元補正
    diff = thk[iu[0]] - thk[iu[1]]
    valid = np.isfinite(diff)
    msq = np.where(valid, diff ** 2, 0.0).sum(1)
    cntv = valid.sum(1)
    td = np.sqrt(np.where(cntv > 0, msq / np.maximum(cntv, 1) * 5, np.nan))  # 5次元相当
    edges = [0, 1000, 2000, 4000, 8000, 16000, 32000, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dd >= lo) & (dd < hi) & np.isfinite(td)
        if m.sum() < 20:
            continue
        mex = m & (~same)
        print(f"  [{lo:>6.0f},{hi:>7.0f}) ft : mean層厚距離={td[m].mean():6.2f}  "
              f"(同group除外={td[mex].mean() if mex.sum() else float('nan'):6.2f}, n={mex.sum()})")

    # ---- 4) 被覆 ----
    print("\n" + "=" * 70)
    print("4) assigned typewell の eval ゾーン被覆")
    print("=" * 70)
    miss = 0; total = 0; margins = []
    for w in cases:
        hw = pd.read_csv(ROOT / "input" / "train" / f"{w}__horizontal_well.csv")
        tw_lo = df.loc[df.case == w, "tw_tvt_min"].iloc[0]
        tw_hi = df.loc[df.case == w, "tw_tvt_max"].iloc[0]
        tin = hw["TVT_input"].to_numpy(float); tvt = hw["TVT"].to_numpy(float)
        e = np.isnan(tin) & np.isfinite(tvt)
        if e.sum() < 10:
            continue
        total += 1
        elo, ehi = tvt[e].min(), tvt[e].max()
        if elo < tw_lo or ehi > tw_hi:
            miss += 1
        margins.append(min(elo - tw_lo, tw_hi - ehi))  # 余裕(ft); 負=はみ出し
    margins = np.array(margins)
    print(f"eval TVT が assigned typewell 範囲を超える井: {miss}/{total} ({miss/total*100:.1f}%)")
    print(f"被覆余裕 margin(ft): median={np.median(margins):.0f}  p10={np.percentile(margins,10):.0f}  "
          f"min={margins.min():.0f}  (<200ft の井={int((margins<200).sum())})")


if __name__ == "__main__":
    main()
