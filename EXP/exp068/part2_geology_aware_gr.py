"""
exp068 / Part2 — 地層ラベルを考慮した GR の WHICH 説明力(教師あり GBDT アブレーション)。

ユーザー依頼: (1) 地層ラベルも考慮した GR の説明力、(2) target の地層ラベルは運用で使えないので
近傍井の地層ラベルを使った時の説明力。

honest GroupKFold(typewell 54群)で ΔTVT(=WHICH, PS基準)を回帰し、特徴セットの OOF R² を比較:
  GR              … 純 GR(平滑GR・多スケールΔGR・|ΔGR|・井内ロバスト正規化GR)
  GR+地層(oracle) … + target 自身の地層ラベル + 地層内正規化GR(U異常補正; ドメイン#6)
  GR+地層(近傍)   … + 近傍井トップ内挿で推定した地層ラベル + 地層内正規化GR(=運用可能)
  地層ラベルのみ    … oracle ラベル単体(=地層が与える粗いレベル情報)
  近傍構造(reldepth)… 近傍トップからの相対深度(=幾何チャネル, exp067 の参照)
  GR+近傍構造      … GR は幾何に上乗せできるか

★前提(Part1): 評価ゾーンは 93% 単一地層(EGFDL)→ 地層ラベルは評価ゾーンでほぼ一定。

出力: fig_geo2_which_ablation.png / metrics_geo_which.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_common as G
import loader

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = G.FORMS


def build(wells, per_well=420):
    # 地層別 GR ロバスト統計(global; 正規化変換用)
    gr_by = {fi: [] for fi in range(len(FORMS))}
    for w in wells:
        lab = G.formation_label(w); s = G.smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(FORMS)):
            m = ok & (lab == fi)
            if m.sum():
                gr_by[fi].append(s[m])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in gr_by.items()}
    fiqr = {fi: (np.subtract(*np.percentile(np.concatenate(v), [75, 25])) if v else 30.0) for fi, v in gr_by.items()}
    fiqr = {fi: (x if x > 1 else 30.0) for fi, x in fiqr.items()}

    cloud = G.neighbor_top_cloud(wells, stride=5)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)

    rows_X, y, g, wid = [], [], [], []
    rng = np.random.RandomState(0)
    t0 = time.time()
    for wi, w in enumerate(wells):
        s = G.smooth_gr(w); lab = G.formation_label(w); n = len(w["md"]); ev = w["eval_mask"]
        ii_all = np.where(ev & np.isfinite(s))[0]
        if len(ii_all) < 20:
            continue
        idx = rng.choice(ii_all, min(per_well, len(ii_all)), replace=False)
        last_ti = w["last_ti"]

        def dG(W):
            a = np.full(n, np.nan)
            if n > W:
                a[W:] = s[W:] - s[:-W]
            return a[idx]
        swell = s[idx]
        wmed = np.nanmedian(s[ev]); wiqr = np.subtract(*np.nanpercentile(s[ev], [75, 25])); wiqr = wiqr if wiqr > 1 else 30.0
        labo = lab[idx]
        gr_formnorm_o = (swell - np.array([fmed[l] for l in labo])) / np.array([fiqr[l] for l in labo])
        # oracle 構造(相対深度 from own tops)
        Z = w["Z"][idx]
        reld_o = {f: (Z - w["forms"][f][idx] if f in w["forms"] else np.full(len(idx), np.nan)) for f in FORMS}
        # neighbor formation label + reldepth (operational) + PS アンカー構造ドリフト
        psi = np.where(w["ps_mask"])[0][-1]
        nb = G.neighbor_formation_label(wi, w, idx, cloud, ct, cent)
        nbps = G.neighbor_formation_label(wi, w, np.array([psi]), cloud, ct, cent)
        if nb is None or nbps is None:
            labn = labo.copy(); reld_n = reld_o
            reld_drift = {f: np.zeros(len(idx)) for f in FORMS}
        else:
            labn, topi, reld_full = nb
            reld_n = {f: reld_full[:, fi] for fi, f in enumerate(FORMS)}
            reld_ps = (w["Z"][psi] - nbps[1][0])      # (6,) PS での Z−内挿トップ
            reld_drift = {f: reld_n[f] - reld_ps[fi] for fi, f in enumerate(FORMS)}  # PS基準の構造ドリフト(≈−ΔTVT)
        gr_formnorm_n = (swell - np.array([fmed[l] for l in labn])) / np.array([fiqr[l] for l in labn])

        feat = dict(
            sgr=swell, dgr8=dG(8), dgr16=dG(16), dgr32=dG(32), dgr64=dG(64),
            absdgr16=np.abs(dG(16)), absdgr32=np.abs(dG(32)),
            gr_wnorm=(swell - wmed) / wiqr,
            lab_o=labo.astype(float), gr_formnorm_o=gr_formnorm_o,
            lab_n=labn.astype(float), gr_formnorm_n=gr_formnorm_n,
            reld_EGFDL_o=reld_o["EGFDL"], reld_EGFDU_o=reld_o["EGFDU"], reld_BUDA_o=reld_o["BUDA"],
            reld_EGFDL_n=reld_n["EGFDL"], reld_EGFDU_n=reld_n["EGFDU"], reld_BUDA_n=reld_n["BUDA"],
            sdrift_EGFDL=reld_drift["EGFDL"], sdrift_EGFDU=reld_drift["EGFDU"], sdrift_ANCC=reld_drift["ANCC"],
        )
        rows_X.append(pd.DataFrame(feat))
        y.append(w["tvt"][idx] - last_ti); g.append(np.full(len(idx), w["group"])); wid.append(np.full(len(idx), wi))
        if (wi + 1) % 200 == 0:
            print(f"  build {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")
    X = pd.concat(rows_X, ignore_index=True)
    return X, np.concatenate(y), np.concatenate(g), np.concatenate(wid)


GR = ["sgr", "dgr8", "dgr16", "dgr32", "dgr64", "absdgr16", "absdgr32", "gr_wnorm"]
SETS = {
    "GR(純)": GR,
    "GR+地層(oracle)": GR + ["lab_o", "gr_formnorm_o"],
    "GR+地層(近傍)": GR + ["lab_n", "gr_formnorm_n"],
    "地層ラベルのみ(oracle)": ["lab_o"],
    "近傍構造(幾何, PS基準)": ["sdrift_EGFDL", "sdrift_EGFDU", "sdrift_ANCC"],
    "GR+近傍構造": GR + ["sdrift_EGFDL", "sdrift_EGFDU", "sdrift_ANCC"],
}


def oof_r2(X, y, g, cols):
    pred = np.full(len(y), np.nan)
    for tr, va in GroupKFold(5).split(X, y, groups=g):
        m = HistGradientBoostingRegressor(max_iter=220, max_depth=3, learning_rate=0.06,
                                          l2_regularization=1.0, random_state=0)
        m.fit(X.iloc[tr][cols], y[tr]); pred[va] = m.predict(X.iloc[va][cols])
    return 1 - np.mean((pred - y) ** 2) / np.mean(y ** 2), float(np.sqrt(np.mean((pred - y) ** 2)))


def main():
    wells = loader.load_cached()
    print("=== exp068 Part2: geology-aware GR WHICH ablation ===")
    X, y, g, wid = build(wells)
    print(f"  {len(y)} pts, std(ΔTVT)={np.std(y):.2f}, persistence RMSE={np.sqrt(np.mean(y**2)):.2f}")
    res = {}
    for name, cols in SETS.items():
        r2, rmse = oof_r2(X, y, g, cols); res[name] = dict(r2=r2, rmse=rmse)
        print(f"  {name:24} R²={r2*100:6.1f}%  RMSE={rmse:.3f}")

    persr = float(np.sqrt(np.mean(y ** 2)))
    fig, ax = plt.subplots(figsize=(11, 6))
    names = list(SETS.keys()); r2s = [res[n]["r2"] * 100 for n in names]
    cols = ["#d62728", "#ff7f0e", "#ffbb78", "#c49c94", "#2ca02c", "#1f77b4"]
    ax.bar(range(len(names)), r2s, 0.62, color=cols)
    for i, v in enumerate(r2s):
        ax.text(i, v + 0.3 if v >= 0 else v - 0.8, f"{v:.1f}%", ha="center", fontsize=10)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9, rotation=12, ha="right")
    ax.set_ylabel("WHICH(ΔTVT)OOF R² [%]  (honest GroupKFold)")
    ax.set_title("地層ラベルを考慮しても GR は WHICH を説明しない(oracle でも近傍でも≈0)\n"
                 "WHICH を説明するのは近傍『構造(相対深度)』=幾何 / 地層ラベルは評価ゾーンで一定で無力",
                 fontsize=12)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = os.path.join(HERE, "fig_geo2_which_ablation.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[geo2] -> {p}")

    pd.DataFrame([dict(featureset=n, **res[n]) for n in names]).to_csv(
        os.path.join(HERE, "metrics_geo_which.csv"), index=False)
    print(f"persistence RMSE={persr:.3f}  done part2")


if __name__ == "__main__":
    main()
