"""
exp093 — exp059 の sub_1 スタック(LGB×3+CB×2 → Ridge メタ)を **exp075 の combined_top50 特徴**
に差し替えて再学習し、exp041 との最適ブレンド比率を探索する。

  ・アーキテクチャ = exp059「all」と完全同一(LGB_PARAMS×3 + CB_PARAMS×2, typewell 5-fold honest OOF,
    train内10% well-holdout 早停止 → Ridge(positive,α1.66) メタ → apply_pp(α1/τ85/w_pf.09))。
  ・特徴 = exp059 の 195特徴 → **exp075 combined_top50**(parquet 37 + exp070 近傍幾何 e70_* 13本)に差し替え。
  ・blend(w) = w·exp041_out + (1-w)·sub1_out を w スイープ + typewell-group bootstrap で P(gain)/CI 評価。

honest 773井フル / 3,783,989点 / typewell 5-fold(combiner と同一 protocol)。

usage:
  EXP/exp008/.venv/bin/python EXP/exp093/exp093_run.py --models all          # 確定(LGB×3+CB×2+Ridge)
  EXP/exp008/.venv/bin/python EXP/exp093/exp093_run.py --models lgb1         # 高速 smoke(単一LGB)
  EXP/exp008/.venv/bin/python EXP/exp093/exp093_run.py --featset combined_top30  # 別セット
"""
import os, sys, time, argparse, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
import combiner as C  # reuse exp041 OOF machinery (guarded main, safe to import)

PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
FEATSETS_JSON = os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------- exp041 per-point OOF (reconstruct via combiner gate) ----------------
# (exp059_run.build_exp041_oof と verbatim 同一)
def build_exp041_oof():
    st = C.build_stats()
    wf = pd.read_csv(C.WFEAT)[["wid"] + C.WF_LEAKFREE]
    e28 = pd.read_csv(C.E28)[["wid"] + C.E28_LEAKFREE]
    grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
    st = st.merge(wf, left_on="well", right_on="wid", how="left")
    st = st.merge(e28, left_on="well", right_on="wid", how="left", suffixes=("", "_e28"))
    st = st.merge(grp, left_on="well", right_on="wid", how="left", suffixes=("", "_g"))
    group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))
    CONSIST = ["sel_mean", "uk_mean", "sel_absmean", "uk_absmean", "sel_std", "uk_std",
               "seedstd_mean", "seedstd_max", "seedstd_p90", "disagree_rms",
               "sel_uk_corr", "sel_minus_uk_mean"]
    FEATS = CONSIST + C.WF_LEAKFREE + C.E28_LEAKFREE
    for c in FEATS:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st[FEATS] = st[FEATS].fillna(st[FEATS].median())
    ab = np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))])
    st["a_star"] = ab[:, 0]; st["b_star"] = ab[:, 1]
    fmap_tw = C.make_folds(st, group_map, "tw")
    pooled41, sse41, (a_pred, b_pred) = C.eval_combiner(st, FEATS, fmap_tw, 0.5, GBDT_KW)
    log(f"exp041 gated tw-OOF pooled = {pooled41:.4f}  (expect 8.349)")
    aw = dict(zip(st.well, a_pred)); bw = dict(zip(st.well, b_pred))
    return aw, bw, group_map, fmap_tw, pooled41


# ---------------- combined feature matrix (parquet subset + exp070 e70_*) ----------------
def load_combined(npz_well, npz_target, featset):
    """combined_top50 等の特徴を、parquet(必要列のみ)+ exp070_feats.npz から npz点順で構築。"""
    import pyarrow.parquet as pq
    cs = json.load(open(FEATSETS_JSON))[featset]
    e70_feats = [c[4:] for c in cs if c.startswith("e70_")]   # strip 'e70_' prefix for npz keys
    parq_feats = [c for c in cs if not c.startswith("e70_")]
    log(f"featset={featset}: {len(cs)} = parquet({len(parq_feats)}) + e70({len(e70_feats)})")

    # --- parquet: 必要列のみ読込(well/target/last_known_tvt は postprocess 用に追加) ---
    need = list(dict.fromkeys(parq_feats + ["md_since", "pf_ancc_delta", "last_known_tvt",
                                            "well", "target"]))
    log("loading parquet (selected columns) ...")
    df = pq.read_table(PARQUET, columns=need).to_pandas()
    log(f"parquet rows={len(df):,} cols={df.shape[1]}")
    assert len(df) == len(npz_well), f"row count mismatch {len(df)} vs {len(npz_well)}"
    pw = df["well"].to_numpy().astype(str)
    if np.array_equal(pw, npz_well):
        log("alignment: parquet already in npz point order (well arrays identical)")
    else:
        log("alignment: reordering parquet to npz well order (preserve within-well order) ...")
        idx_by_well = {}
        for i, w in enumerate(pw):
            idx_by_well.setdefault(w, []).append(i)
        order = np.empty(len(df), dtype=np.int64); cur = {}; k = 0
        for w in npz_well:
            lst = idx_by_well[w]; j = cur.get(w, 0)
            order[k] = lst[j]; cur[w] = j + 1; k += 1
        df = df.iloc[order].reset_index(drop=True)
    pt = df["target"].to_numpy(np.float64); dd = np.abs(pt - npz_target)
    log(f"target check: max|Δ|={dd.max():.4f} mean|Δ|={dd.mean():.5f} (expect ~0)")
    if dd.max() > 0.5:
        raise SystemExit("ALIGNMENT FAILED: targets differ > 0.5ft — abort.")

    # --- exp070 e70_* features(全点・npz整列, exp075 と同一) ---
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), npz_well), "exp070_feats well order != npz"
    for k in e70_feats:
        col = z70[k].astype(np.float32)
        # exp075 と同様、tw_anom 等の非有限は中央値補完(combined_top50 は対象外だが安全側)
        m = np.isfinite(col)
        if not m.all():
            col = col.copy(); col[~m] = np.nanmedian(col[m])
        df["e70_" + k] = col
    feats = list(cs)  # 学習に使う 50特徴(順序維持)
    missing = [c for c in feats if c not in df.columns]
    assert not missing, f"missing feature columns: {missing}"
    return df, feats


# ---------------- sub_1 OOF training (exp059 と verbatim 同一) ----------------
def sanitize_lgb(p):
    p = dict(p); p.pop("device", None); p.pop("device_type", None); p.pop("gpu_use_dp", None)
    return p

def sanitize_cb(p):
    p = dict(p); p["task_type"] = "CPU"; p.pop("devices", None); return p

LGB_PARAMS = [
    dict(boosting_type="gbdt", num_leaves=255, min_child_samples=15, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0, reg_alpha=0.05,
         objective="regression", verbose=-1, n_jobs=-1, max_bin=255,
         learning_rate=0.030, n_estimators=5000, seed=123),
    dict(n_jobs=-1, verbose=-1, reg_alpha=10.788188919840913, subsample=0.47437582748953966,
         num_leaves=64, reg_lambda=95.75401894533888, n_estimators=10000, random_state=0,
         boosting_type="gbdt", learning_rate=0.00934485794382918,
         colsample_bytree=0.39283351290380497, min_child_weight=0.24081152127177283,
         min_child_samples=40),
    dict(n_jobs=-1, verbose=-1, reg_alpha=10.788188919840913, subsample=0.47437582748953966,
         num_leaves=64, reg_lambda=95.75401894533888, n_estimators=10000, random_state=29,
         boosting_type="gbdt", learning_rate=0.00934485794382918,
         colsample_bytree=0.39283351290380497, min_child_weight=0.24081152127177283,
         min_child_samples=40),
]
CB_PARAMS = [
    dict(iterations=8000, depth=7, l2_leaf_reg=2.0, min_data_in_leaf=15, border_count=254,
         loss_function="RMSE", od_type="Iter", od_wait=300, verbose=0,
         learning_rate=0.020, random_seed=7),
    dict(iterations=8000, depth=7, l2_leaf_reg=2.0, min_data_in_leaf=15, border_count=254,
         loss_function="RMSE", od_type="Iter", od_wait=300, verbose=0,
         learning_rate=0.030, random_seed=123),
]


def train_oof(df, feats, well_arr, fmap_tw, which):
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    from catboost import CatBoostRegressor
    K = 5
    X = df[feats].to_numpy(np.float32)
    y = df["target"].to_numpy(np.float32)
    folds = np.array([fmap_tw[w] for w in well_arr])
    uwell = np.array(well_arr)
    models = []
    if which in ("lgb1", "all"):
        models += [("lgb%d" % (i + 1), "lgb", sanitize_lgb(p)) for i, p in enumerate(LGB_PARAMS[:1 if which == "lgb1" else 3])]
    if which == "all":
        models += [("cb%d" % (i + 1), "cb", sanitize_cb(p)) for i, p in enumerate(CB_PARAMS)]
    oof = {}
    rng = np.random.default_rng(0)
    for name, kind, params in models:
        t0 = time.time()
        pred = np.zeros(len(df), np.float64)
        for f in range(K):
            te = folds == f; tr = ~te
            tr_wells = np.unique(uwell[tr])
            es_wells = set(rng.choice(tr_wells, max(1, len(tr_wells) // 10), replace=False))
            es_mask = np.array([w in es_wells for w in uwell]) & tr
            fit_mask = tr & ~es_mask
            if kind == "lgb":
                m = LGBMRegressor(**params)
                m.fit(X[fit_mask], y[fit_mask], eval_set=[(X[es_mask], y[es_mask])],
                      callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
                pred[te] = m.predict(X[te], num_iteration=m.best_iteration_)
            else:
                m = CatBoostRegressor(**params)
                m.fit(X[fit_mask], y[fit_mask], eval_set=(X[es_mask], y[es_mask]),
                      early_stopping_rounds=300, use_best_model=True, verbose=0)
                pred[te] = m.predict(X[te])
            log(f"  {name} fold{f} done ({time.time()-t0:.0f}s cum)")
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        log(f"{name} OOF delta RMSE (raw booster) = {rmse:.4f}")
        oof[name] = pred
    return pd.DataFrame(oof)


def ridge_meta(oof_df, y):
    from sklearn.linear_model import Ridge
    if oof_df.shape[1] == 1:
        return oof_df.iloc[:, 0].to_numpy(np.float64)
    r = Ridge(alpha=1.6602834637650032, positive=True, fit_intercept=True, random_state=42,
              tol=0.0005030247295617308)
    r.fit(oof_df.values, y)
    log(f"ridge meta weights = {dict(zip(oof_df.columns, np.round(r.coef_,4)))} intercept={r.intercept_:.4f}")
    return r.predict(oof_df.values)


def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha


def sg_per_well(pred_tvt, well_arr, win=17, poly=3):
    from scipy.signal import savgol_filter
    out = pred_tvt.copy()
    wa = np.asarray(well_arr)
    start = 0
    for i in range(1, len(wa) + 1):
        if i == len(wa) or wa[i] != wa[start]:
            v = out[start:i]; n = len(v); wl = min(win, n)
            if wl % 2 == 0: wl -= 1
            if wl >= poly + 2:
                out[start:i] = savgol_filter(v, wl, poly)
            start = i
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", choices=["lgb1", "all"])
    ap.add_argument("--featset", default="combined_top50")
    args = ap.parse_args()
    tag = f"{args.featset}_{args.models}"

    # 1) canonical npz (sel/uk/target/well) + exp041 OOF
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f}")
    aw, bw, group_map, fmap_tw, pooled41 = build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 per-point reconstruct pooled = {r41:.4f} (must match {pooled41:.4f})")

    # 2) sub_1 OOF on combined_top50
    cache = os.path.join(HERE, f"sub1_oof_{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache); d_sub1 = z["d_sub1"]; d_sub1_sg = z["d_sub1_sg"]
        log(f"loaded cached sub_1 OOF: {cache}")
    else:
        df, feats = load_combined(well, tgt, args.featset)
        log(f"sub_1 features = {len(feats)}  (e70={sum(c.startswith('e70_') for c in feats)})")
        well_arr = df["well"].to_numpy().astype(str)
        oof_df = train_oof(df, feats, well_arr, fmap_tw, args.models)
        model_delta = ridge_meta(oof_df, df["target"].to_numpy(np.float64))
        md_since = df["md_since"].to_numpy(np.float64)
        pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)
        d_sub1 = apply_pp(md_since, model_delta, pf_delta, **PP)
        last = df["last_known_tvt"].to_numpy(np.float64)
        d_sub1_sg = sg_per_well(last + d_sub1, well_arr) - last
        np.savez_compressed(cache, d_sub1=d_sub1, d_sub1_sg=d_sub1_sg,
                            oof=oof_df.to_numpy(), oof_cols=np.array(oof_df.columns))
    r_sub1 = float(np.sqrt(np.mean((d_sub1 - tgt) ** 2)))
    r_sub1_sg = float(np.sqrt(np.mean((d_sub1_sg - tgt) ** 2)))
    log(f"sub_1 OOF pooled = {r_sub1:.4f} (apply_pp, no SavGol)  | +SavGol = {r_sub1_sg:.4f}")

    # 3) blend sweep
    groups_arr = np.array([group_map[w] for w in well])

    def pooled(dd):
        return float(np.sqrt(np.mean((dd - tgt) ** 2)))

    log("\n  w(exp041) | blend pooled | +SavGol")
    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    rows = []
    for w in ws:
        b = pooled(w * d41 + (1 - w) * d_sub1)
        bsg = pooled(w * d41 + (1 - w) * d_sub1_sg)
        rows.append((w, b, bsg))
        mark = "  <-- exp041 alone" if abs(w - 1.0) < 1e-9 else ""
        log(f"   {w:4.2f}    | {b:10.4f}  | {bsg:8.4f}{mark}")
    rows = np.array(rows)
    wbest = rows[np.argmin(rows[:, 1]), 0]; bbest = rows[:, 1].min()
    log(f"\nbest blend pooled = {bbest:.4f} at w(exp041)={wbest:.2f}  (exp041 alone = {r41:.4f})")

    # fine sweep around argmin for a sharper optimum
    lo = max(0.0, wbest - 0.05); hi = min(1.0, wbest + 0.05)
    fine = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)
    frows = [(w, pooled(w * d41 + (1 - w) * d_sub1)) for w in fine]
    wfb, bfb = min(frows, key=lambda x: x[1])
    log(f"fine sweep [{lo:.2f},{hi:.2f}] best = {bfb:.4f} @ w={wfb:.2f}")

    # 4) honest typewell-group bootstrap at argmin + pre-registered weights
    def sse_by_well(dd):
        e2 = (dd - tgt) ** 2
        return pd.Series(e2).groupby(well, sort=False).sum().to_numpy()
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(groups_arr).groupby(well, sort=False).first().to_numpy()
    sse_41 = sse_by_well(d41)
    for wfix in sorted(set([round(wbest, 2), round(wfb, 2), 0.80, 0.85, 0.90])):
        dd = wfix * d41 + (1 - wfix) * d_sub1
        sse_b = sse_by_well(dd)
        pg, ci = C.boot_pgain(sse_b, sse_41, n_well, g_well)
        log(f"[boot] w={wfix:.2f}: blend={np.sqrt(sse_b.sum()/n_well.sum()):.4f}  "
            f"P(blend<exp041)={pg:.2f}  Δpooled CI95=[{ci[0]:+.3f},{ci[1]:+.3f}]")

    np.savez_compressed(os.path.join(HERE, f"blend_sweep_{tag}.npz"),
                        ws=rows[:, 0], blend=rows[:, 1], blend_sg=rows[:, 2],
                        r41=r41, r_sub1=r_sub1, r_sub1_sg=r_sub1_sg,
                        wbest=wfb, bbest=bfb, featset=args.featset)
    log(f"saved blend sweep -> blend_sweep_{tag}.npz")


if __name__ == "__main__":
    main()
