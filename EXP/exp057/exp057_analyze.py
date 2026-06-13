#!/usr/bin/env python3
"""
exp057: typewell の TVT-Geology 関係 vs horizontal の TVT-Geology 関係

問い(ユーザー依頼):
  typewell には GR, TVT, Geology が対応付けられている。
  この typewell の「TVT->Geology 関係(=地層柱状図)」は、
  horizontal の「TVT->Geology 関係」とどういう関係にあるのか?

データ構造(本スクリプトで利用する事実):
  - train horizontal: MD,X,Y,Z, [ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA](6 地層面), TVT(真値), GR, TVT_input
  - train typewell  : TVT, GR, Geology(0.5ft 毎にラベル, 6〜22 形成)
  - test  horizontal: MD,X,Y,Z,GR,TVT_input のみ(6 地層面・TVT 無し)
  - test  typewell  : TVT,GR のみ(Geology 無し)
  => 「TVT->Geology」両ソース(6列 と Geology)は train-only。test 復元不可。

測る関係:
  (A) ラベル移送(恒等式): form_f = TVT + Z - b_f か? b_f は typewell の地層 f 上端 TVT か?
      => horizontal の地層ラベルは typewell から代数移送された“コピー”か検証。
  (B) 6 vs N: horizontal は 6 地層面(地域マーカ)、typewell は細かい。被覆関係。
  (C) 実質比較(GR): GR_h(TVT) は typewell GR_tw(TVT) と一致するか?
      => これが「地層が TVT 座標で本当に不変か」の唯一の独立検証(GR は test にも在る)。
      per-well corr / level bias / affine slope / 残差 RMSE。
  (D) 評価ゾーンの地層占有: eval は何形成にまたがる? persistence は同一形成に留まる?
  (E) 一致度 vs 難易度(seed_std / persistence誤差 / UK誤差)。

出力: exp057_well.csv, exp057_report.txt, fig1..fig7
"""
import os, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.join(ROOT, "EXP", "exp057")

# horizontal が持つ 6 地層面マーカ(全 773 井で固定・確認済)
SURF6 = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def list_wells():
    hs = glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))
    wids = sorted(os.path.basename(h).split("__")[0] for h in hs)
    return wids


def parse_typewell(wid):
    """typewell の TVT->Geology 柱状図を返す。
    返り値: tw(df), tops{lab:(top,bottom)}, gT(sorted TVT array), gL(label array)
    """
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv"))
    tw = tw.dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)
    tops = {}
    gT = np.array([]); gL = np.array([])
    if "Geology" in tw.columns:
        g = tw.dropna(subset=["Geology"]).sort_values("TVT")
        if len(g):
            gT = g["TVT"].values.astype(float)
            gL = g["Geology"].values.astype(object)
            for lab, sub in g.groupby("Geology"):
                tops[lab] = (float(sub["TVT"].min()), float(sub["TVT"].max()))
    return tw, tops, gT, gL


def labels_at_vec(gT, gL, ts):
    """typewell ラベルを TVT=ts(配列)で最近傍引き(ベクトル化 searchsorted)。"""
    if len(gT) == 0:
        return np.array([None] * len(ts), dtype=object)
    idx = np.searchsorted(gT, ts)
    idx = np.clip(idx, 1, len(gT) - 1)
    left = gT[idx - 1]; right = gT[idx]
    take_left = (ts - left) <= (right - ts)
    j = np.where(take_left, idx - 1, idx)
    return gL[j]


def analyze_well(wid):
    h = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv"))
    tw, tops, gT, gL = parse_typewell(wid)
    n_geol = len(tops)

    rec = dict(wid=wid, n_geol=n_geol, n_h=len(h),
               tw_tvt_lo=tw["TVT"].min(), tw_tvt_hi=tw["TVT"].max())

    # ---- (A) ラベル移送恒等式: form_f = TVT + Z - b_f ----
    # 各 6 列について b_hat = median(TVT + Z - form_f), 残差 std, typewell b_f との差。
    resid_std_max = 0.0
    bdiffs = []
    valid = h.dropna(subset=["TVT", "Z"])
    for f in SURF6:
        if f not in h.columns:
            continue
        sub = valid.dropna(subset=[f])
        if len(sub) < 5:
            continue
        bvec = sub["TVT"].values + sub["Z"].values - sub[f].values
        b_hat = np.median(bvec)
        rstd = np.std(bvec)
        resid_std_max = max(resid_std_max, rstd)
        if f in tops:
            bdiffs.append(abs(b_hat - tops[f][0]))  # typewell 上端 b_f との差
    rec["formf_resid_std_max"] = resid_std_max
    rec["bf_vs_typewell_max"] = (np.nanmax(bdiffs) if bdiffs else np.nan)

    # 6 列のうち typewell に存在するマーカ数(被覆)
    rec["n_surf6_in_tw"] = sum(1 for f in SURF6 if f in tops)

    # ---- known / eval 分割 ----
    known = h[h["TVT_input"].notna()].dropna(subset=["TVT", "GR"])
    eval_ = h[h["TVT_input"].isna()].dropna(subset=["TVT", "GR"])
    rec["n_known"] = len(known)
    rec["n_eval"] = len(eval_)

    # ---- (C) GR 一致: GR_h(TVT) vs typewell GR_tw(TVT) ----
    twT = tw["TVT"].values
    twG = tw["GR"].values

    def gr_consistency(df, tag):
        if len(df) < 10:
            for k in ["corr", "slope", "bias", "rmse", "resid", "cov"]:
                rec[f"{tag}_{k}"] = np.nan
            return
        t = df["TVT"].values
        gh = df["GR"].values
        # typewell 範囲内被覆率
        inrange = (t >= twT.min()) & (t <= twT.max())
        cov = inrange.mean()
        gtw = np.interp(t, twT, twG)  # 範囲外はクリップ補間
        m = np.isfinite(gh) & np.isfinite(gtw)
        gh, gtw = gh[m], gtw[m]
        if len(gh) < 10 or np.std(gtw) < 1e-6 or np.std(gh) < 1e-6:
            corr = slope = bias = rmse = resid = np.nan
        else:
            corr = np.corrcoef(gh, gtw)[0, 1]
            slope, intercept = np.polyfit(gtw, gh, 1)
            bias = np.median(gh - gtw)               # レベルシフト
            rmse = np.sqrt(np.mean((gh - gtw) ** 2))  # 生の深度マッチ誤差
            resid = np.std(gh - (slope * gtw + intercept))  # affine 除去後残差
        rec[f"{tag}_corr"] = corr
        rec[f"{tag}_slope"] = slope
        rec[f"{tag}_bias"] = bias
        rec[f"{tag}_rmse"] = rmse
        rec[f"{tag}_resid"] = resid
        rec[f"{tag}_cov"] = cov

    gr_consistency(known, "k")
    gr_consistency(eval_, "e")
    gr_consistency(pd.concat([known, eval_]), "all")

    # ---- (D) 評価ゾーンの地層占有 ----
    if len(eval_) > 0 and n_geol > 0 and len(gT) > 0:
        labs = labels_at_vec(gT, gL, eval_["TVT"].values.astype(float))
        vc = pd.Series(labs).value_counts()
        rec["eval_n_form"] = len(vc)
        rec["eval_dom_form"] = vc.index[0]
        rec["eval_dom_frac"] = vc.iloc[0] / len(labs)
        rec["eval_tvt_band"] = eval_["TVT"].max() - eval_["TVT"].min()
        df_ = tops.get(vc.index[0])
        rec["eval_dom_form_thick"] = (df_[1] - df_[0]) if df_ else np.nan
        # 最終 known 点の形成と eval の一致率(persistence は同一形成に留まるか)
        if len(known) > 0:
            last_lab = labels_at_vec(gT, gL, np.array([float(known["TVT"].values[-1])]))[0]
            rec["eval_same_as_lastknown"] = float(np.mean(labs == last_lab))
            rec["last_known_form"] = last_lab
    return rec


def main():
    wids = list_wells()
    print(f"wells: {len(wids)}")
    recs = []
    for i, wid in enumerate(wids):
        try:
            recs.append(analyze_well(wid))
        except Exception as ex:
            print(f"  ! {wid}: {ex}")
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(wids)}")
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, "exp057_well.csv"), index=False)
    print(f"saved exp057_well.csv  ({len(df)} wells)")
    print(df[["n_geol", "n_surf6_in_tw", "formf_resid_std_max", "bf_vs_typewell_max",
              "k_corr", "all_corr", "all_bias", "all_rmse",
              "eval_n_form", "eval_dom_frac", "eval_same_as_lastknown"]].describe().T.to_string())


if __name__ == "__main__":
    main()
