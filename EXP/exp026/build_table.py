"""
exp026 step1: マスターテーブル構築

仮説「地質的に近い坑道の typewell も元の typewell に似てる」を検証するための土台。
各 well について以下を1パスで抽出する。

  - 空間位置: cx,cy (評価ゾーン平均 X,Y) / psx,psy (PS点) / psz (PS点 Z)
  - eval_n  : 評価ゾーン点数
  - 層厚ベクトル(水平井): 6地層トップ列 ANCC..BUDA の隣接差(井内で完全一定)→ 5次元
  - 層厚ベクトル(typewell): typewell の Geology ラベル境界 TVT の隣接差
  - typewell_group: EDA/typewell_groups.csv
  - typewell GR テンプレート: TVT 0.5ft グリッドに内挿(別ファイル npz)
  - tw 被覆: TVT min/max, 行数

出力:
  EXP/exp026/table.csv         … スカラ特徴
  EXP/exp026/tw_templates.npz  … case -> (grid, gr) の GR テンプレート(可変長)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent

# 水平井に列として入っている6地層トップ
HW_TOPS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
# typewell の Geology ラベル(上→下の堆積順, BUDA が最下)
TW_LAYERS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "LTHL", "LTGT", "LBHL", "MNSS", "BUDA"]


def wells(split="train"):
    return sorted(p.name.split("__")[0] for p in (INPUT / split).glob("*__horizontal_well.csv"))


def tw_template(tw, res=0.5):
    """typewell GR を共通絶対位相グリッド(res丸め格子)に内挿。datum シフトを当てやすくするため
    グリッドは res の倍数に揃える。"""
    t = tw["TVT"].to_numpy(float)
    g = tw["GR"].to_numpy(float)
    m = np.isfinite(t) & np.isfinite(g)
    t, g = t[m], g[m]
    o = np.argsort(t)
    t, g = t[o], g[o]
    lo = np.ceil(t.min() / res) * res
    hi = np.floor(t.max() / res) * res
    grid = np.arange(lo, hi + res / 2, res)
    return grid.astype(np.float32), np.interp(grid, t, g).astype(np.float32)


def tw_layer_tops(tw):
    """typewell の Geology ラベルから各地層の TOP(最小 TVT)を取る。"""
    d = tw.dropna(subset=["Geology"])
    tops = {}
    for lay, sub in d.groupby("Geology"):
        tops[lay] = float(sub["TVT"].min())
    return tops


def main():
    gdf = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    gdf = gdf[gdf["split"] == "train"].drop_duplicates("case")
    groups = gdf.set_index("case")["typewell_group"]
    rows = []
    templates = {}
    for w in wells():
        hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
        tw = pd.read_csv(INPUT / "train" / f"{w}__typewell.csv")
        tin = hw["TVT_input"].to_numpy(float)
        tvt = hw["TVT"].to_numpy(float)
        X = hw["X"].to_numpy(float); Y = hw["Y"].to_numpy(float); Z = hw["Z"].to_numpy(float)
        md = hw["MD"].to_numpy(float)
        em = np.isnan(tin)          # 評価ゾーン
        known = ~em
        e_ok = em & np.isfinite(tvt)
        if e_ok.sum() < 10 or known.sum() < 50:
            continue
        # PS点 = 既知ゾーンの最後の行(評価ゾーン直前)
        ps_i = np.where(known)[0][-1]
        rec = dict(
            case=w,
            typewell_group=int(groups.get(w, -1)),
            eval_n=int(e_ok.sum()),
            cx=float(np.nanmean(X[e_ok])), cy=float(np.nanmean(Y[e_ok])),
            psx=float(X[ps_i]), psy=float(Y[ps_i]), psz=float(Z[ps_i]),
            ps_tvt=float(tin[ps_i]),
            well_len=float(md[-1] - md[0]),
        )
        # 水平井 層厚(井内で一定 → median)
        for a, b in zip(HW_TOPS[:-1], HW_TOPS[1:]):
            rec[f"hwthk_{a}_{b}"] = float(np.nanmedian(hw[b].to_numpy(float) - hw[a].to_numpy(float)))
        # typewell 層境界 TVT と 層厚(隣接ラベル)
        tops = tw_layer_tops(tw)
        for a, b in zip(TW_LAYERS[:-1], TW_LAYERS[1:]):
            if a in tops and b in tops:
                rec[f"twthk_{a}_{b}"] = tops[b] - tops[a]
            else:
                rec[f"twthk_{a}_{b}"] = np.nan
        # typewell 被覆
        rec["tw_tvt_min"] = float(tw["TVT"].min())
        rec["tw_tvt_max"] = float(tw["TVT"].max())
        rec["tw_n"] = int(len(tw))
        rows.append(rec)
        grid, gr = tw_template(tw)
        templates[w] = np.vstack([grid, gr])  # 2 x N
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table.csv", index=False)
    np.savez_compressed(OUT / "tw_templates.npz", **templates)
    print(f"wells={len(df)}  cols={len(df.columns)}")
    print(df[["case", "typewell_group", "eval_n", "cx", "cy",
              "hwthk_ANCC_ASTNU", "twthk_ANCC_ASTNU"]].head().to_string())
    # 水平井厚 vs typewell厚 の整合(同じ地層 ANCC->ASTNU など共通4境界)
    common = [("ANCC", "ASTNU"), ("ASTNU", "ASTNL"), ("ASTNL", "EGFDU"), ("EGFDU", "EGFDL")]
    print("\n[水平井厚 vs typewell厚 の一致度 (共通境界)]")
    for a, b in common:
        h = df[f"hwthk_{a}_{b}"]; t = df[f"twthk_{a}_{b}"]
        m = np.isfinite(h) & np.isfinite(t)
        # 水平井厚は負値(下に向かって減少)なので絶対値で比較
        diff = (h[m].abs() - t[m].abs())
        print(f"  {a}->{b}: n={m.sum()} med|hw|={h[m].abs().median():.1f} "
              f"med|tw|={t[m].abs().median():.1f}  median(|hw|-|tw|)={diff.median():.2f} "
              f"MAD={ (diff-diff.median()).abs().median():.2f}")


if __name__ == "__main__":
    main()
