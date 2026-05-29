"""
comp_stack.py — 公開NBの核「スタッキング」最小再現
=================================================================

公開NBの主張: GBDTは生GR/座標の回帰ではなく、複数の強い base 予測子(物理/相関ベース)を
結合(スタッキング)する meta-learner として使うと flat(15.91) を超える。
我々の自前ML(生GR/座標の直接回帰)は flat と僅差だったのと対比して、これを最小再現する。

ターゲット
---------
  y = ΔTVT = TVT_true - anchor_tvt   (anchor = PS点直前の非NaN TVT_input)
  各評価点(TVT_input が NaN の行)について。最終予測 = anchor + pred(ΔTVT)。

base 信号(全て Δ=対アンカー)
-----------------------------
  1. flat        : 0  (=横引き)。base 単体評価のときは pred=anchor。
  2. gr_delta    : exp003.predict_gr_matching の TVT - anchor。
  3. spat_delta  : 空間オフセット井 formation 予測。
                   TVT = -Z + ANCC_top + b。ANCC_top は「他坑井(self除外)」の
                   formation トップ Z-深度を (X,Y) 上で IDW 補間。b は対象坑井の
                   既知ゾーン(TVT_input非NaN)で校正。delta = TVT_pred - anchor。
  4. slope_delta : PS直前~200点の TVT_input 勾配を md_since 倍に外挿(クランプ)。

追加の軽い特徴(meta用)
----------------------
  md_since (アンカーからのMD距離), frac(評価ゾーン内位置0-1),
  gr 移動平均/std(窓51), anchor近傍 typewell GR との差, known_len, eval_len。

モデル: lightgbm(無ければ HistGradientBoostingRegressor)。
CV: ★坑井単位 GroupKFold(5)★ で OOF。self坑井のTVTは学習に入らない(group分離で保証)。
強正則化(min_child_samples大/葉数控えめ)で過剰外挿を防ぐ。

リーク防止(厳守)
----------------
  - 対象坑井「自身」の評価ゾーン TVT は使わない(スコア計算のみ)。
  - 対象坑井自身の formation トップ列(ANCC..BUDA)・TVT 列は特徴/予測に使わない。
    → spat_delta では self を必ず除外して他坑井のみで IDW。
  - TVT_input は非NaN(PS前)のみ使用。
  - GroupKFold で fold をまたいで同一坑井の行が train/val に混ざらない。

実行: python EXP/_nb_analysis/comp_stack.py [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
sys.path.insert(0, str(ROOT / "EXP" / "exp003"))
from exp003_gr_matching import predict_gr_matching  # noqa: E402

FORM_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
SPAT_FORM = "ANCC"  # 空間 delta に使う代表地層(1地層でも可、の指定)
GR_WIN = 51         # gr 移動平均/std 窓


def list_wells() -> list[str]:
    d = INPUT / "train"
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv"))


def load_hw(well: str) -> pd.DataFrame:
    return pd.read_csv(INPUT / "train" / f"{well}__horizontal_well.csv")


def load_tw(well: str) -> pd.DataFrame:
    return pd.read_csv(INPUT / "train" / f"{well}__typewell.csv")


# =============================================================================
# Phase 1: 全坑井の formation トップ surface サンプルを集める(オフセット参照用)
#   各坑井から (X, Y, ANCC) の点群を間引いて保持。well_id を付与し self 除外に使う。
# =============================================================================
def build_offset_surface(wells: list[str], hw_cache: dict, decim: int = 25):
    xs, ys, zs, wid = [], [], [], []
    for k, w in enumerate(wells):
        hw = hw_cache[w]
        x = hw["X"].to_numpy(float)
        y = hw["Y"].to_numpy(float)
        f = hw[SPAT_FORM].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(f)
        idx = np.flatnonzero(ok)[::decim]
        if idx.size == 0:
            continue
        xs.append(x[idx]); ys.append(y[idx]); zs.append(f[idx])
        wid.append(np.full(idx.size, k, dtype=np.int32))
    P = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
    F = np.concatenate(zs)
    W = np.concatenate(wid)
    tree = cKDTree(P)
    return tree, P, F, W


def idw_offset_form(qx, qy, self_k, tree, P, F, W, k_nn=24, power=2.0):
    """評価点(qx,qy) 群に対し、self坑井(self_k)を除いた近傍井の ANCC を IDW 補間。"""
    Q = np.column_stack([qx, qy])
    kq = min(k_nn + 60, len(F))  # self点を弾くため多めに引く
    dist, idx = tree.query(Q, k=kq)
    if kq == 1:
        dist = dist[:, None]; idx = idx[:, None]
    out = np.full(len(Q), np.nan)
    for r in range(len(Q)):
        di = dist[r]; ii = idx[r]
        mask = W[ii] != self_k          # ★ self 坑井を必ず除外
        di = di[mask]; ii = ii[mask]
        if di.size == 0:
            continue
        di = di[:k_nn]; ii = ii[:k_nn]
        w = 1.0 / np.power(di + 1e-6, power)
        out[r] = np.sum(w * F[ii]) / np.sum(w)
    return out


# =============================================================================
# Phase 2: 1坑井分の評価点について base 信号 + 補助特徴を構築
# =============================================================================
def well_features(well: str, hw: pd.DataFrame, tw: pd.DataFrame, well_k: int,
                  tree, P, F, W):
    md = hw["MD"].to_numpy(float)
    x = hw["X"].to_numpy(float)
    y = hw["Y"].to_numpy(float)
    z = hw["Z"].to_numpy(float)
    gr = hw["GR"].to_numpy(float)
    ti = hw["TVT_input"].to_numpy(float)
    tvt_true = hw["TVT"].to_numpy(float)
    n = len(hw)

    known = ~np.isnan(ti)
    eval_mask = np.isnan(ti)
    eval_idx = np.flatnonzero(eval_mask)
    if eval_idx.size == 0 or known.sum() == 0:
        return None
    anchor_i = np.flatnonzero(known)[-1]
    anchor_tvt = ti[anchor_i]
    anchor_md = md[anchor_i]
    anchor_x, anchor_y = x[anchor_i], y[anchor_i]

    # --- base 1: gr matching delta -------------------------------------------
    g_eidx, g_pred = predict_gr_matching(hw, tw)
    gr_pred_full = np.full(n, anchor_tvt)
    gr_pred_full[g_eidx] = np.where(np.isfinite(g_pred), g_pred, anchor_tvt)
    gr_delta = gr_pred_full - anchor_tvt

    # --- base 2: spatial offset-well formation delta -------------------------
    # ANCC_top を全行(評価+既知)で他坑井 IDW 補間 -> b を既知ゾーンで校正
    anf = idw_offset_form(x, y, well_k, tree, P, F, W)  # 推定 ANCC top (Z系)
    spat_tvt = np.full(n, anchor_tvt)
    with np.errstate(invalid="ignore"):
        raw = -z + anf  # = TVT - b
    cal_ok = known & np.isfinite(raw)
    if cal_ok.sum() >= 5 and np.isfinite(raw[eval_mask]).any():
        b = float(np.median(ti[cal_ok] - raw[cal_ok]))  # b校正(既知のTVT_inputのみ)
        cand = raw + b
        good = np.isfinite(cand)
        spat_tvt[good] = cand[good]
        # 補間先が無い評価点はアンカー横引きのまま
    spat_delta = spat_tvt - anchor_tvt

    # --- base 3: slope extrapolation delta -----------------------------------
    pre = np.flatnonzero(known)
    slope = 0.0
    if pre.size >= 20:
        sel = pre[-200:]
        mm = md[sel]; tt = ti[sel]
        ok = np.isfinite(mm) & np.isfinite(tt)
        if ok.sum() >= 10 and (mm[ok].max() - mm[ok].min()) > 1e-6:
            slope = float(np.polyfit(mm[ok], tt[ok], 1)[0])
    SLOPE_CLAMP = 0.05
    slope = float(np.clip(slope, -SLOPE_CLAMP, SLOPE_CLAMP))
    md_since = md - anchor_md
    slope_tvt = anchor_tvt + slope * md_since
    # 外挿の暴走防止: アンカー±一定幅にクランプ(±30ft)
    slope_tvt = np.clip(slope_tvt, anchor_tvt - 30.0, anchor_tvt + 30.0)
    slope_delta = slope_tvt - anchor_tvt

    # --- 補助特徴 -------------------------------------------------------------
    # gr 移動平均/std(窓51)
    grf = gr.copy()
    fin = np.isfinite(grf)
    if fin.sum() >= 2:
        grf = np.interp(md, md[fin], grf[fin])
    else:
        grf = np.zeros(n)
    ker = np.ones(GR_WIN) / GR_WIN
    gr_ma = np.convolve(grf, ker, mode="same")
    gr_sq = np.convolve(grf * grf, ker, mode="same")
    gr_std = np.sqrt(np.maximum(gr_sq - gr_ma * gr_ma, 0.0))

    # anchor近傍の typewell GR (anchor_tvt 付近) との差
    tw_t = tw["TVT"].to_numpy(float)
    tw_g = tw["GR"].to_numpy(float)
    tok = np.isfinite(tw_t) & np.isfinite(tw_g)
    if tok.sum() >= 2:
        order = np.argsort(tw_t[tok])
        tw_t2 = tw_t[tok][order]; tw_g2 = tw_g[tok][order]
        # 各評価点の「現在推定TVT(spat)」位置の typewell GR を読み、水平GRとの差
        tw_gr_here = np.interp(spat_tvt, tw_t2, tw_g2, left=tw_g2[0], right=tw_g2[-1])
    else:
        tw_gr_here = np.zeros(n)
    gr_vs_tw = gr_ma - tw_gr_here

    known_len = float(known.sum())
    eval_len = float(eval_idx.size)

    # 評価点だけ抜き出し
    e = eval_idx
    md_e = md_since[e]
    frac = (md_e - md_e.min()) / (md_e.max() - md_e.min() + 1e-9) if e.size > 1 else np.zeros(e.size)
    dist_anchor = np.hypot(x[e] - anchor_x, y[e] - anchor_y)

    feat = {
        "flat": np.zeros(e.size),
        "gr_delta": gr_delta[e],
        "spat_delta": spat_delta[e],
        "slope_delta": slope_delta[e],
        "md_since": md_e,
        "frac": frac,
        "gr_ma": gr_ma[e],
        "gr_std": gr_std[e],
        "gr_vs_tw": gr_vs_tw[e],
        "dist_anchor": dist_anchor,
        "known_len": np.full(e.size, known_len),
        "eval_len": np.full(e.size, eval_len),
        "slope": np.full(e.size, slope),
    }
    y_true = tvt_true[e]
    target = y_true - anchor_tvt  # ΔTVT
    valid = np.isfinite(y_true)

    return {
        "feat": feat,
        "target": target,
        "y_true": y_true,
        "anchor": np.full(e.size, anchor_tvt),
        "valid": valid,
        "well_k": np.full(e.size, well_k, dtype=np.int32),
    }


def pooled_rmse(true, pred):
    d = true - pred
    return float(np.sqrt(np.mean(d * d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    wells = list_wells()
    if args.limit:
        wells = wells[:args.limit]
    print(f"[load] wells={len(wells)}", flush=True)

    hw_cache = {w: load_hw(w) for w in wells}
    print(f"[load] done {time.time()-t0:.1f}s", flush=True)

    tree, P, F, W = build_offset_surface(wells, hw_cache)
    print(f"[surface] offset pts={len(F)}  {time.time()-t0:.1f}s", flush=True)

    rows = []
    for k, w in enumerate(wells):
        tw = load_tw(w)
        r = well_features(w, hw_cache[w], tw, k, tree, P, F, W)
        if r is not None:
            rows.append(r)
        if (k + 1) % 100 == 0:
            print(f"[feat] {k+1}/{len(wells)}  {time.time()-t0:.1f}s", flush=True)
    print(f"[feat] done wells_used={len(rows)}  {time.time()-t0:.1f}s", flush=True)

    feat_names = list(rows[0]["feat"].keys())
    X = np.concatenate([np.column_stack([r["feat"][f] for f in feat_names]) for r in rows])
    y = np.concatenate([r["target"] for r in rows])
    ytrue = np.concatenate([r["y_true"] for r in rows])
    anchor = np.concatenate([r["anchor"] for r in rows])
    valid = np.concatenate([r["valid"] for r in rows])
    groups = np.concatenate([r["well_k"] for r in rows])

    # 有効点(真値あり)のみで評価。学習も真値ありのみ(targetが定義できる)。
    X = X[valid]; y = y[valid]; ytrue = ytrue[valid]; anchor = anchor[valid]; groups = groups[valid]
    print(f"[data] eval points (valid) = {len(y)}", flush=True)

    fi = {f: i for i, f in enumerate(feat_names)}

    # ---- base 信号単体の pooled RMSE (学習なし: anchor + base_delta) ----------
    print("\n=== base 信号単体 pooled RMSE (全坑井) ===", flush=True)
    flat_pred = anchor + 0.0
    pooled_flat = pooled_rmse(ytrue, flat_pred)
    print(f"  flat        : {pooled_flat:.4f}")
    base_single = {"flat": pooled_flat}
    for bs in ["gr_delta", "spat_delta", "slope_delta"]:
        pred = anchor + X[:, fi[bs]]
        pr = pooled_rmse(ytrue, pred)
        base_single[bs] = pr
        print(f"  {bs:11s} : {pr:.4f}  (vs flat {pr-pooled_flat:+.4f})")

    # ---- per-well median (flat) も参考 ---------------------------------------
    def per_well_median(pred):
        vals = []
        for g in np.unique(groups):
            m = groups == g
            vals.append(pooled_rmse(ytrue[m], pred[m]))
        return float(np.median(vals)), vals
    pwm_flat, _ = per_well_median(flat_pred)

    # ---- スタッキング: GroupKFold(5) で OOF ----------------------------------
    print(f"\n=== スタッキング (well-GroupKFold {args.folds}) OOF ===", flush=True)
    try:
        import lightgbm as lgb
        USE_LGB = True
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        USE_LGB = False
    print(f"  model = {'lightgbm' if USE_LGB else 'HistGBR'}", flush=True)

    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=args.folds)
    oof = np.zeros(len(y))

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        if USE_LGB:
            dtr = lgb.Dataset(X[tr], y[tr], feature_name=feat_names)
            params = dict(
                objective="regression", metric="rmse",
                num_leaves=31, min_child_samples=200,  # 強正則化
                learning_rate=0.03, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=5.0, verbose=-1,
            )
            m = lgb.train(params, dtr, num_boost_round=500)
            oof[va] = m.predict(X[va])
        else:
            m = HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.03, max_leaf_nodes=31,
                min_samples_leaf=200, l2_regularization=5.0,
            )
            m.fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
        # fold内 確認
        fp = anchor[va] + oof[va]
        print(f"    fold{fold}: n_val={va.size} pooled={pooled_rmse(ytrue[va], fp):.4f}", flush=True)

    stack_pred = anchor + oof
    pooled_stack = pooled_rmse(ytrue, stack_pred)
    pwm_stack, _ = per_well_median(stack_pred)

    # feature importance (lgbm の最終foldで参考表示は省略; gain だけ全fold再学習も重いので最後のm)
    print("\n=== 結果まとめ (全坑井 pooled RMSE) ===", flush=True)
    print(f"  flat baseline      : {pooled_flat:.4f}")
    for bs in ["gr_delta", "spat_delta", "slope_delta"]:
        print(f"  base {bs:11s}   : {base_single[bs]:.4f}")
    print(f"  STACK (OOF, {args.folds}fold) : {pooled_stack:.4f}  (vs flat {pooled_stack-pooled_flat:+.4f}, "
          f"{(1-pooled_stack/pooled_flat)*100:+.2f}%)")
    print(f"\n  per-well median RMSE : flat={pwm_flat:.4f}  stack={pwm_stack:.4f}")
    print(f"  n_wells(used)={len(np.unique(groups))}  n_eval_points={len(y)}")
    print(f"  beats_flat = {pooled_stack < pooled_flat}")

    if USE_LGB:
        imp = m.feature_importance(importance_type="gain")
        order = np.argsort(imp)[::-1]
        print("\n  [feature gain (last fold)]")
        for i in order:
            print(f"    {feat_names[i]:13s} {imp[i]:.0f}")

    print(f"\n[done] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
