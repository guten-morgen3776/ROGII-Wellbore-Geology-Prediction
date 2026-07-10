"""
exp218 — exp202 の単一HGBを LGB / XGB / CB に差し替えて honest CV を測る(モデル移行検証)。

★変更点は **学習器のみ**。特徴量・点集合(exp034 773井 3.78M点)・typewell 5-fold・
  早期停止の well-holdout(同一 default_rng(0) → bit 同一)・後処理 apply_pp(α1/τ85/w_pf.09)・
  blend(exp041)・評価(pooled RMSE + between/within) は exp202/exp071 と完全同一。

学習器のハイパラは HGB から 1:1 で引き継げる部分を引き継ぐ(チューニング無し):
  HGB max_leaf_nodes=63 -> LGB num_leaves=63 / XGB lossguide max_leaves=63 / CB depth=6
  HGB min_samples_leaf=40 -> LGB min_child_samples / XGB min_child_weight / CB min_data_in_leaf =40
  HGB l2_regularization=10 -> LGB/XGB reg_lambda=10 / CB l2_leaf_reg=10
  HGB max_bins=255 -> LGB max_bin=255 / XGB max_bin=256 / CB border_count=255
  learning_rate=0.05 共通、早期停止は native(patience=ES_ROUNDS=150、HGBのpatience 3x50=150に対応)

configs(exp202 と同一の特徴セット):
  base_top30 (HGB 10.4142) / aug_top30 (8.3362) / top50+exp195+pf (8.3354 最良) / aug_top50 (8.3540 deployed→LB8.139)

  EXP/exp008/.venv/bin/python EXP/exp218/exp218_run.py
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS

EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
TOP50_JSON = os.path.join(ROOT, "EXP", "exp072", "feature_sets.json")
SETS75_JSON = os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")
FS202_JSON = os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")
FEATS_NPZ = os.path.join(ROOT, "EXP", "exp202", "exp202_feats.npz")

NEW_UK = ["exp195_d"]
NEW_PF = ["pf_base_d", "pf_lik_s3_d", "pf_lik_s8_d", "pf_lik_s12_d",
          "pf_combined_d", "pf_selector_d", "pf_seedstd"]
NEW_ALL = NEW_UK + NEW_PF

# HGB baseline OOF caches (d_sub1 は apply_pp 済み) — 同一評価パスで再計算し bit-check する
HGB_CACHE = {
    "base_top30": os.path.join(ROOT, "EXP", "exp075", "oof_combined_top30.npz"),
    "aug_top30": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top30.npz"),
    "top50+exp195+pf": os.path.join(ROOT, "EXP", "exp202", "oof_top50+exp195+pf.npz"),
    "aug_top50": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top50.npz"),
}

N_THREADS = 8
LR = 0.05
NUM_LEAVES = 63          # = HGB max_leaf_nodes
MIN_LEAF = 40            # = HGB min_samples_leaf
L2 = 10.0                # = HGB l2_regularization
ES_MAXCAP = 3000         # 木数上限(早期停止が支配)
ES_ROUNDS = 150          # native patience(HGB の 3x50=150 に対応)


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def decomp(residual, well):
    """pooled RMSE^2 = between_MS + within_MS (point-weighted). exp202 と同一。"""
    dfd = pd.DataFrame({"w": well, "r": residual})
    mu = dfd.groupby("w")["r"].transform("mean").values
    within = residual - mu
    bms, wms = np.mean(mu ** 2), np.mean(within ** 2)
    return np.sqrt(bms), np.sqrt(wms), np.sqrt(bms + wms)


# ---------------- fold + ES split(train_hgb_oof と bit 同一) ----------------
def _fold_es_masks(folds, uwell, K=5):
    """全 fold の (te, fit_mask, es_mask) を HGB と同一 rng で生成して返す。"""
    rng = np.random.default_rng(0)
    out = []
    for f in range(K):
        te = folds == f; tr = ~te
        tr_wells = np.unique(uwell[tr])
        es_wells = set(rng.choice(tr_wells, max(1, len(tr_wells) // 10), replace=False))
        es_mask = np.isin(uwell, np.array(list(es_wells))) & tr
        fit_mask = tr & ~es_mask
        out.append((te, fit_mask, es_mask))
    return out


def _fit_predict(lib, Xf, yf, Xe, ye, Xt):
    """1 fold 学習。native 早期停止 → best_iter で test fold を予測。(best_iter, ptest) を返す。"""
    if lib == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(objective="regression", n_estimators=ES_MAXCAP, learning_rate=LR,
                              num_leaves=NUM_LEAVES, max_depth=-1, min_child_samples=MIN_LEAF,
                              reg_lambda=L2, max_bin=255, n_jobs=N_THREADS, random_state=0,
                              verbosity=-1)
        m.fit(Xf, yf, eval_set=[(Xe, ye)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        bi = int(m.best_iteration_)
        return bi, m.predict(Xt, num_iteration=bi)
    if lib == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=ES_MAXCAP, learning_rate=LR,
                             tree_method="hist", grow_policy="lossguide", max_leaves=NUM_LEAVES,
                             max_depth=0, min_child_weight=MIN_LEAF, reg_lambda=L2, max_bin=256,
                             n_jobs=N_THREADS, random_state=0, early_stopping_rounds=ES_ROUNDS,
                             eval_metric="rmse")
        m.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
        bi = int(m.best_iteration)
        return bi, m.predict(Xt, iteration_range=(0, bi + 1))
    if lib == "cb":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(loss_function="RMSE", iterations=ES_MAXCAP, learning_rate=LR,
                              depth=6, min_data_in_leaf=MIN_LEAF, l2_leaf_reg=L2, border_count=255,
                              thread_count=N_THREADS, random_seed=0, od_type="Iter", od_wait=ES_ROUNDS,
                              use_best_model=True, allow_writing_files=False, verbose=False)
        m.fit(Xf, yf, eval_set=(Xe, ye))
        bi = int(m.get_best_iteration())
        return bi, m.predict(Xt)
    raise ValueError(lib)


def train_oof(lib, df, feats, well_arr, fmap_tw):
    """typewell 5-fold OOF(train_hgb_oof と同一 protocol、学習器のみ差替)。"""
    X = df[feats].to_numpy(np.float32)
    y = df["target"].to_numpy(np.float32)
    folds = np.array([fmap_tw[w] for w in well_arr])
    uwell = np.asarray(well_arr)
    masks = _fold_es_masks(folds, uwell)
    pred = np.zeros(len(df), np.float64)
    for f, (te, fit_mask, es_mask) in enumerate(masks):
        t0 = time.time()
        bi, ptest = _fit_predict(lib, X[fit_mask], y[fit_mask], X[es_mask], y[es_mask], X[te])
        pred[te] = ptest
        log(f"  {lib} fold{f}: best_iter={bi:4d}  ({time.time()-t0:.0f}s)")
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    log(f"{lib} OOF delta RMSE (raw booster) = {rmse:.4f}")
    return pred


def main():
    # 1) canonical points + exp041 OOF (blend 用)
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 OOF pooled = {r41:.4f}")

    # 2) base pool (exp202 と同一)
    df = E.load_aligned(well, tgt)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well), "e70 well order mismatch"
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)

    # 3) new features (exp202_feats.npz)
    zf = np.load(FEATS_NPZ, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well), "exp202_feats well order != npz"
    dd = np.abs(zf["target"].astype(np.float64) - tgt)
    assert dd.max() < 0.5, "exp202_feats target misaligned"
    for c in NEW_ALL:
        df[c] = zf[c].astype(np.float32)

    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)
    well_arr = well

    # 4) config feature sets(exp202 と完全同一)
    sets75 = json.load(open(SETS75_JSON))
    fs202 = json.load(open(FS202_JSON))
    top30 = sets75["combined_top30"]; top50c = sets75["combined_top50"]
    CONFIGS = {
        "base_top30": top30,
        "aug_top30": fs202["aug_topK"]["30"],
        "top50+exp195+pf": top50c + NEW_ALL,
        "aug_top50": fs202["aug_topK"]["50"],
    }
    for name, feats in CONFIGS.items():
        miss = [c for c in feats if c not in df.columns]
        assert not miss, f"[{name}] missing cols: {miss}"
    log(f"configs: {[(k, len(v)) for k, v in CONFIGS.items()]}")

    def pooled(x): return float(np.sqrt(np.mean((x - tgt) ** 2)))
    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)

    def evaluate(d_sub1):
        pp = pooled(d_sub1)
        wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
        b, wi, tot = decomp(d_sub1 - tgt, well)
        return dict(pp=pp, between=b, within=wi, best_blend=bb, w_best=wb)

    # 5) HGB baseline を同一評価パスで再計算(bit-check)
    hgb_ref = {}
    for name, cache in HGB_CACHE.items():
        z = np.load(cache)
        d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"])
        ev = evaluate(d_sub1)
        hgb_ref[name] = dict(lib="hgb", set=name, raw=r_raw, **ev)
        log(f"[HGB {name:16}] pp={ev['pp']:.4f} blend={ev['best_blend']:.4f} (raw={r_raw:.4f})")

    # 6) LGB/XGB/CB を全 config で学習(per-(lib,config) キャッシュ)
    rows = list(hgb_ref.values())
    LIBS = ["lgb", "xgb", "cb"]
    for lib in LIBS:
        for name, feats in CONFIGS.items():
            cache = os.path.join(HERE, f"oof_{lib}__{name}.npz")
            if os.path.exists(cache):
                z = np.load(cache); d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"])
                log(f"[{lib} {name}] cached raw={r_raw:.4f}")
            else:
                log(f"=== {lib} / {name} (n={len(feats)}) ===")
                t0 = time.time()
                model_delta = train_oof(lib, df, feats, well_arr, fmap_tw)
                r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
                d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
                np.savez_compressed(cache, d_sub1=d_sub1, r_raw=r_raw, fit_t=time.time() - t0)
            ev = evaluate(d_sub1)
            dhgb = ev["pp"] - hgb_ref[name]["pp"]
            rows.append(dict(lib=lib, set=name, raw=r_raw, delta_vs_hgb=dhgb, **ev))
            log(f"  -> {lib} {name:16} raw={r_raw:.4f} pp={ev['pp']:.4f} "
                f"blend={ev['best_blend']:.4f} Δvs_hgb={dhgb:+.4f}")

    # 7) 結果テーブル
    res = pd.DataFrame(rows)
    # delta_vs_hgb を hgb 行にも付ける(0)
    res["delta_vs_hgb"] = res.apply(
        lambda r: r["pp"] - hgb_ref[r["set"]]["pp"], axis=1)
    res = res[["set", "lib", "raw", "pp", "delta_vs_hgb", "between", "within", "best_blend", "w_best"]]
    order = {"base_top30": 0, "aug_top30": 1, "top50+exp195+pf": 2, "aug_top50": 3}
    liborder = {"hgb": 0, "lgb": 1, "xgb": 2, "cb": 3}
    res = res.sort_values(by=["set", "lib"], key=lambda s: s.map(order) if s.name == "set" else s.map(liborder))
    res.to_csv(os.path.join(HERE, "exp218_results.csv"), index=False)
    print("\n=== exp218 results (HGB vs LGB/XGB/CB, honest tw-fold OOF pooled RMSE) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # best per config
    print("\n=== best library per config (by pp) ===")
    for name in order:
        sub = res[res.set == name]
        best = sub.loc[sub.pp.idxmin()]
        hgbpp = hgb_ref[name]["pp"]
        print(f"  {name:16} best={best.lib} pp={best.pp:.4f} (HGB {hgbpp:.4f}, Δ={best.pp-hgbpp:+.4f})")

    # 8) figure: grouped bars
    fig, ax = plt.subplots(figsize=(12, 6.5))
    cfgs = list(order.keys())
    libs = ["hgb", "lgb", "xgb", "cb"]
    colors = {"hgb": "#888888", "lgb": "#2ca02c", "xgb": "#1f77b4", "cb": "#d1495b"}
    x = np.arange(len(cfgs)); wbar = 0.2
    for j, lib in enumerate(libs):
        vals = [res[(res.set == c) & (res.lib == lib)]["pp"].values[0] for c in cfgs]
        bars = ax.bar(x + (j - 1.5) * wbar, vals, wbar, label=lib.upper(), color=colors[lib])
        for i, v in enumerate(vals):
            ax.text(x[i] + (j - 1.5) * wbar, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=15, ha="right")
    ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
    ax.set_title("exp218: HGB → LGB/XGB/CB(同一特徴・同一学習法)honest CV 比較")
    ax.legend(ncol=4); ax.grid(alpha=0.3, axis="y")
    allpp = res["pp"].values
    ax.set_ylim(min(allpp) - 0.2, max(v for v in allpp if v < 11) + 0.2)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp218_rmse.png"), dpi=130); plt.close(fig)

    # 8b) zoom on the sub-9 configs (aug/top50 — 決定的比較)
    fig, ax = plt.subplots(figsize=(11, 6))
    cfgs2 = ["aug_top30", "top50+exp195+pf", "aug_top50"]
    x = np.arange(len(cfgs2))
    for j, lib in enumerate(libs):
        vals = [res[(res.set == c) & (res.lib == lib)]["pp"].values[0] for c in cfgs2]
        ax.bar(x + (j - 1.5) * wbar, vals, wbar, label=lib.upper(), color=colors[lib])
        for i, v in enumerate(vals):
            ax.text(x[i] + (j - 1.5) * wbar, v + 0.003, f"{v:.3f}", ha="center", fontsize=8, rotation=90)
    hgb_deployed = hgb_ref["aug_top50"]["pp"]
    ax.axhline(hgb_deployed, color="crimson", ls=":", label=f"HGB aug_top50 = {hgb_deployed:.3f} (LB8.139)")
    ax.axhline(hgb_deployed - 0.1, color="green", ls="--", alpha=0.6, label="採用しきい値 (−0.1)")
    ax.set_xticks(x); ax.set_xticklabels(cfgs2)
    ax.set_ylabel("honest OOF pooled RMSE [ft]")
    ax.set_title("exp218: 単一モデル最良 config 群の拡大比較(採用しきい値 = HGB−0.1)")
    ax.legend(ncol=3, fontsize=8); ax.grid(alpha=0.3, axis="y")
    allv = [res[(res.set == c)]["pp"].min() for c in cfgs2] + [res[(res.set == c)]["pp"].max() for c in cfgs2]
    ax.set_ylim(min(allv) - 0.1, max(allv) + 0.1)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp218_zoom.png"), dpi=130); plt.close(fig)

    log("saved exp218_results.csv / fig_exp218_rmse.png / fig_exp218_zoom.png")


if __name__ == "__main__":
    main()
