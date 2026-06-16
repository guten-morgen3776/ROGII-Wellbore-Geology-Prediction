"""
exp066 — 共通ローダ: 近傍井(オフセット井)による「WHICH(=絶対 TVT レベル)」説明力の分析用。

背景(exp050 からの接続):
  exp050 で「GR の *変化* は地層移動の WHEN を弱く語るが、WHICH WAY(向き)/WHICH(絶対レベル)は
  運用ではコイン」=GR aliasing 壁が示された。WHICH(今いる層序レベル)は予測対象そのもので循環。
  本 exp の仮説(ユーザー): **近傍井は地質的に似通い・坑道形も似る → 近傍井の GR-TVT 関係から
  WHICH をどれだけ説明できるか** を実測する。

このモジュールは 773 井を一括ロードし npz キャッシュする。各井について:
  - 水平坑井: MD, X, Y, Z, GR(欠損内挿), TVT(真値), TVT_input(PSまで既知/評価ゾーンNaN)
  - ps_mask(=既知ゾーン), eval_mask(=評価ゾーン=予測対象)
  - typewell: TVT グリッド上に再標本化した GR(TVT), 勾配 GR'(TVT)
  - 構造場 S = TVT + Z (exp048 の恒等式 form_f = TVT+Z−b_f より, S は XY の滑らかな面)
  - 代表 XY(評価ゾーン重心 / PS点) と typewell_group(リーク監視用)

使い方:
  from loader import load_cached
  wells, meta = load_cached()       # 初回はビルドして cache_v1.npz に保存
"""
import os
import glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "input", "train")
GROUPS_CSV = os.path.join(ROOT, "EDA", "typewell_groups.csv")
CACHE = os.path.join(HERE, "cache_v1.npz")

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
TW_STEP = 0.5          # typewell 再標本化 TVT 刻み [ft]
TW_SMOOTH = 7          # typewell GR 平滑化 [0.5ft 単位] ≒ 3.5ft


def _smooth(x, w):
    if w <= 1:
        return np.asarray(x, float)
    s = pd.Series(np.asarray(x, float))
    return s.rolling(w, center=True, min_periods=1).mean().values


def load_well(sid, group_map):
    hp = os.path.join(DATA_DIR, f"{sid}__horizontal_well.csv")
    tp = os.path.join(DATA_DIR, f"{sid}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp)
    if "TVT" not in h or "TVT_input" not in h:
        return None
    if h["GR"].notna().sum() < 300:
        return None

    md = h["MD"].values.astype(float)
    X = h["X"].values.astype(float)
    Y = h["Y"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    # 地層トップ(subsea, datum-free な global 構造面)
    forms = {f: h[f].values.astype(float) for f in FORMATIONS if f in h.columns}
    gr_raw = h["GR"].values.astype(float)
    grpresent = np.isfinite(gr_raw)
    gr = pd.Series(gr_raw).interpolate(limit_direction="both").values
    ti = h["TVT_input"].values.astype(float)
    ps_mask = np.isfinite(ti)
    eval_mask = ~ps_mask
    if eval_mask.sum() < 50 or ps_mask.sum() < 30:
        return None

    # typewell: 一様 TVT グリッド → GR(TVT), GR'(TVT)
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 30:
        return None
    tvt_t = td["TVT"].values
    gr_t = td["GR"].values
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth(gr_grid, TW_SMOOTH)
    slope_grid = np.gradient(gr_grid_s, grid)

    # 構造場 S = TVT + Z (評価ゾーンでも真値 S は既知=TVT 真値があるため; 運用は neighbor S を内挿)
    S = tvt + Z

    last_ti = float(ti[ps_mask][-1])            # persistence アンカー(PS時点の既知TVT)
    ps_X = float(X[ps_mask][-1]); ps_Y = float(Y[ps_mask][-1]); ps_Z = float(Z[ps_mask][-1])

    return dict(
        sid=sid, group=int(group_map.get(sid, -1)),
        md=md, X=X, Y=Y, Z=Z, tvt=tvt, gr=gr, grpresent=grpresent, S=S, forms=forms,
        ps_mask=ps_mask, eval_mask=eval_mask, last_ti=last_ti,
        ps_X=ps_X, ps_Y=ps_Y, ps_Z=ps_Z,
        evX=float(np.nanmean(X[eval_mask])), evY=float(np.nanmean(Y[eval_mask])),
        tw_grid=grid, tw_gr=gr_grid_s, tw_slope=slope_grid,
        tw_tvt_min=float(grid.min()), tw_tvt_max=float(grid.max()),
    )


def attach_structural_surface(wells):
    """全井から各地層 top の global 平均を取り、de-mean 合成した構造面 Rsurf(subsea, datum-free)と
       ビット高度 h = Z − Rsurf を各井に付与する。ΔTVT = h_ps − h(q) が datum 無依存で成立。"""
    sums = {f: 0.0 for f in FORMATIONS}; cnts = {f: 0 for f in FORMATIONS}
    for w in wells:
        for f, arr in w["forms"].items():
            ok = np.isfinite(arr); sums[f] += arr[ok].sum(); cnts[f] += int(ok.sum())
    gmean = {f: (sums[f] / cnts[f]) if cnts[f] else 0.0 for f in FORMATIONS}
    for w in wells:
        n = len(w["md"]); acc = np.zeros(n); cnt = np.zeros(n)
        for f, arr in w["forms"].items():
            ok = np.isfinite(arr)
            acc[ok] += (arr[ok] - gmean[f]); cnt[ok] += 1
        Rsurf = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)   # 合成構造面(subsea, 平均0付近)
        w["Rsurf"] = Rsurf
        w["h"] = w["Z"] - Rsurf                                        # ビット高度(datum-free)
        ps = w["ps_mask"]
        w["h_ps"] = float(w["h"][ps][-1]) if np.isfinite(w["h"][ps][-1]) else float(np.nanmean(w["h"][ps]))
    return gmean


def build():
    gm = {}
    if os.path.exists(GROUPS_CSV):
        g = pd.read_csv(GROUPS_CSV)
        gm = dict(zip(g["case"], g["typewell_group"]))
    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    wells = []
    for i, sid in enumerate(sids):
        w = load_well(sid, gm)
        if w is not None:
            wells.append(w)
        if (i + 1) % 150 == 0:
            print(f"  loaded {i+1}/{len(sids)} ({len(wells)} usable)")
    print(f"loaded {len(wells)} usable wells")
    return wells


def save_cache(wells):
    # numpy object array で dict をそのまま保存(井ごとに長さが違うため)
    np.savez(CACHE, wells=np.array(wells, dtype=object))


def load_cached(rebuild=False):
    if (not rebuild) and os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        wells = list(d["wells"])
    else:
        wells = build()
        save_cache(wells)
    attach_structural_surface(wells)   # Rsurf/h は軽いので毎回計算(キャッシュ非依存)
    return wells


if __name__ == "__main__":
    import time
    t0 = time.time()
    wells = load_cached(rebuild=True)
    print(f"built {len(wells)} wells in {time.time()-t0:.1f}s -> {CACHE}")
    # 簡易サマリ
    resid_mean = np.array([np.nanmean(w["tvt"][w["eval_mask"]] - w["last_ti"]) for w in wells])
    resid_std = np.array([np.nanstd(w["tvt"][w["eval_mask"]] - w["last_ti"]) for w in wells])
    pers_rmse = np.sqrt(np.mean(np.concatenate(
        [(w["tvt"][w["eval_mask"]] - w["last_ti"])**2 for w in wells])))
    print(f"persistence pooled RMSE = {pers_rmse:.4f} (公式 flat persistence ≈ 15.91)")
    print(f"between-well level offset std = {np.std(resid_mean):.3f} (exp002 ≈ 12.7)")
    print(f"within-well drift std (mean)  = {np.mean(resid_std):.3f}")
    print(f"groups present: {len(set(w['group'] for w in wells))}")
