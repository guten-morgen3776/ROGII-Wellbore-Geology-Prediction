"""
exp116: dz/dMD と dTVT/dMD の関係検証

仮説:
  - ディップ(地層傾斜)が小さい井: dz と dTVT はほぼ完全な逆相関 corr(dz,dTVT)≈-1
  - ディップが大きい井: その関係がずれる
  - dTVT ≈ a*dz + b で線形フィッティング → a,b の分布を出す

幾何的背景(本スクリプトで実証する恒等式):
  pos = TVT + Z = (地層マーカー EGFDL) + C_well   (per-well 定数, 残差≈0)
  ⇒ TVT = EGFDL - Z + C_well
  ⇒ dTVT = dEGFDL - dz             (厳密分解)
  dEGFDL = 構造ディップ × 水平移動量 なので、
  ディップ小 → dEGFDL≈0 → dTVT=-dz (a=-1,b=0,corr=-1)
  ディップ大 → dEGFDL 項が効いてズレる。

MD は全井 1ft 等間隔なので dz/dMD = ΔZ, dTVT/dMD = ΔTVT。

773 train 井すべてで per-well に
  a, b, corr, R2(fit), 構造ディップ(EGFDL slope, deg), pos恒等式残差
を計算し、full-well と lateral(横引き区間) の双方で集計する。
"""
import os, glob, json
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))


def ols(x, y):
    """OLS y = a*x + b. returns a,b,corr,r2,n"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 5 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return np.nan, np.nan, np.nan, np.nan, n
    a, b = np.polyfit(x, y, 1)
    corr = np.corrcoef(x, y)[0, 1]
    r2 = corr ** 2
    return a, b, corr, r2, n


def lateral_mask(dzdmd):
    """横引き(lateral)区間: |dz/dMD| のローリング中央値が小さくなる最初の点以降を採用。"""
    s = pd.Series(np.abs(dzdmd))
    rm = s.rolling(50, min_periods=10, center=True).median()
    horiz = rm < 0.10
    if horiz.sum() == 0:
        return np.zeros(len(dzdmd), bool)
    start = horiz.idxmax()  # 最初に horizontal になった index
    mask = np.zeros(len(dzdmd), bool)
    mask[start:] = True
    return mask


def process(f):
    well = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f)
    md = df["MD"].values
    Z = df["Z"].values
    TVT = df["TVT"].values
    X = df["X"].values; Y = df["Y"].values

    dmd = np.diff(md)
    dz = np.diff(Z)            # dz/dMD (dMD=1)
    dtvt = np.diff(TVT)        # dTVT/dMD
    dx = np.diff(X); dy = np.diff(Y)
    hstep = np.sqrt(dx**2 + dy**2)  # 水平移動量/step
    valid = dmd > 0

    # 水平移動方向に沿った累積距離
    hd = np.concatenate([[0], np.cumsum(hstep)])

    rec = {"well": well, "n_rows": len(df)}

    # --- pos 恒等式 pos = TVT+Z = EGFDL + C_well の残差 ---
    if "EGFDL" in df and df["EGFDL"].notna().sum() > 10:
        pos = TVT + Z
        eg = df["EGFDL"].values
        mm = np.isfinite(pos) & np.isfinite(eg)
        c = np.median(pos[mm] - eg[mm])
        rec["pos_identity_resid_std"] = float(np.std((pos[mm] - eg[mm]) - 0.0))  # std(pos-EGFDL)
        rec["pos_minus_egfdl_mean"] = float(np.mean(pos[mm] - eg[mm]))
        # 構造ディップ: EGFDL vs 水平距離の傾き → 角度(deg)
        if np.std(hd[mm]) > 1:
            sl = np.polyfit(hd[mm], eg[mm], 1)[0]
            rec["dip_deg"] = float(np.degrees(np.arctan(sl)))
        else:
            rec["dip_deg"] = np.nan
    else:
        rec["pos_identity_resid_std"] = np.nan
        rec["pos_minus_egfdl_mean"] = np.nan
        rec["dip_deg"] = np.nan

    # --- full-well fit ---
    a, b, corr, r2, n = ols(dz[valid], dtvt[valid])
    rec.update({"a_full": a, "b_full": b, "corr_full": corr, "r2_full": r2, "n_full": n})

    # --- lateral fit ---
    lat = lateral_mask(np.where(valid, dz, 0.0)) & valid
    a, b, corr, r2, n = ols(dz[lat], dtvt[lat])
    rec.update({"a_lat": a, "b_lat": b, "corr_lat": corr, "r2_lat": r2, "n_lat": n})
    rec["lat_frac"] = float(lat.mean())

    # 補助: lateral での per-step 分散比 var(dEGFDL)/var(dz)  (corr 偏差の理論量)
    if "EGFDL" in df:
        degfdl = np.diff(df["EGFDL"].values)
        ml = lat & np.isfinite(degfdl) & np.isfinite(dz)
        if ml.sum() > 5 and np.var(dz[ml]) > 1e-12:
            rec["var_ratio_lat"] = float(np.var(degfdl[ml]) / np.var(dz[ml]))
        else:
            rec["var_ratio_lat"] = np.nan
        rec["mean_hstep_lat"] = float(np.nanmean(hstep[lat])) if lat.sum() else np.nan
    return rec


def main():
    files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    print(f"n wells = {len(files)}")
    recs = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(process, files)):
            recs.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(files)}")
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(OUT, "per_well_metrics.csv"), index=False)

    def summ(col):
        s = res[col].dropna()
        return dict(n=int(len(s)), mean=float(s.mean()), median=float(s.median()),
                    std=float(s.std()), p05=float(s.quantile(.05)), p95=float(s.quantile(.95)))

    summary = {c: summ(c) for c in
               ["a_full", "b_full", "corr_full", "r2_full",
                "a_lat", "b_lat", "corr_lat", "r2_lat",
                "dip_deg", "pos_identity_resid_std", "var_ratio_lat"]}
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== pos 恒等式 pos=TVT+Z=EGFDL+C の残差 std (ft) ===")
    print(res["pos_identity_resid_std"].describe().round(4))
    print("\n=== a (dTVT=a*dz+b) ===")
    print("full :", {k: round(v, 4) for k, v in summary["a_full"].items()})
    print("lat  :", {k: round(v, 4) for k, v in summary["a_lat"].items()})
    print("=== b ===")
    print("full :", {k: round(v, 4) for k, v in summary["b_full"].items()})
    print("lat  :", {k: round(v, 4) for k, v in summary["b_lat"].items()})
    print("=== corr(dz,dTVT) ===")
    print("full :", {k: round(v, 4) for k, v in summary["corr_full"].items()})
    print("lat  :", {k: round(v, 4) for k, v in summary["corr_lat"].items()})
    print("=== dip_deg ===")
    print({k: round(v, 4) for k, v in summary["dip_deg"].items()})

    # ディップ層別の corr
    res["absdip"] = res["dip_deg"].abs()
    bins = [0, 0.5, 1, 2, 3, 100]
    res["dipbin"] = pd.cut(res["absdip"], bins)
    print("\n=== |dip| 層別の corr_lat 平均 / a_lat 平均 / |b_lat| 平均 ===")
    g = res.groupby("dipbin", observed=True).agg(
        n=("well", "size"), corr_lat=("corr_lat", "mean"),
        a_lat=("a_lat", "mean"), absb_lat=("b_lat", lambda x: x.abs().mean()))
    print(g.round(4))
    g.to_csv(os.path.join(OUT, "dip_strata.csv"))
    print("\nsaved per_well_metrics.csv, summary.json, dip_strata.csv")


if __name__ == "__main__":
    main()
