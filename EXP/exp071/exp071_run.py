"""
exp071 — exp059 の sub_1(195特徴の GBDT スタック)を **単一 HistGradientBoostingRegressor** に置換して
honest CV を測る移植版。

  exp059 sub_1 = 195特徴 → [LGB×3 + CB×2] tw-fold OOF → Ridge(positive,α1.66) メタ → apply_pp
  exp071 sub_1 = 195特徴 → [HistGradientBoostingRegressor 単一] tw-fold OOF       → apply_pp

★変更点は **モデルのみ**(LGB×3+CB×2+Ridge メタ → 単一 HGB)。特徴量・点集合・fold・後処理・評価は exp059 と完全同一:
  - 特徴 = `sub1_features.parquet` の 195 列(well/id/target 以外)を**そのまま全部**(exp059 と同じ feats)。
  - fold = typewell-group 5-fold(combiner と同一 protocol, leak-free, honest)。
  - 早期停止 = train 内 10% well-holdout(exp059 と同じ leak-free 流儀; HGB は warm_start で必要本数だけ学習)。
  - 後処理 = apply_pp(α1/τ85/w_pf.09)(pf_ancc_delta を 9% 混ぜ md_since で指数ランプ)。SavGol は test時のみ→headline 無し別途併記。
  - 評価 = pooled 773 RMSE。さらに「比率0.1で混ぜてるやつ」= exp041 出力との線形結合 blend(w)=w·exp041+(1−w)·sub_1 を
          w スイープ + w(exp041)=0.90(sub_1 を 10% 混ぜる確定点)で typewell-group bootstrap。

→ exp059 の結果(sub_1 単体 honest 10.633 / best blend 8.305 @ w=0.90 / Δ−0.044)と **同一土俵**で
  「LGB×3+CB×2+Ridge を単一 HGB に替えると honest CV はどうなるか」を読む。

usage:
  python3 EXP/exp071/exp071_run.py
  EXP/exp008/.venv/bin/python EXP/exp071/exp071_run.py   # 重い場合は arm64 venv
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
import combiner as C  # reuse exp041 OOF machinery (guarded main, safe to import)

PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)
# exp041 combiner と同じ HGB 設定群(a,b 回帰用)— ここでは exp041 OOF 復元にのみ使用
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)

# ---- sub_1 を担う単一 HGB(195特徴 → ΔTVT)。LGB×3+CB×2 アンサンブル相当の容量を単一木で確保 ----
HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, max_depth=None,
              min_samples_leaf=40, l2_regularization=10.0, max_bins=255,
              early_stopping=False, random_state=0)
ES_STEP = 50       # warm_start で 50 本ずつ追加し well-holdout で評価
ES_PATIENCE = 3    # 改善が ES_PATIENCE 連続無ければ停止
ES_MAXCAP = 1500   # 安全上限


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------- exp041 per-point OOF (combiner gate で復元; exp059 と同一) ----------------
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
    log(f"exp041 gated tw-OOF pooled = {pooled41:.4f}  (exp059 baseline = 8.349)")
    aw = dict(zip(st.well, a_pred)); bw = dict(zip(st.well, b_pred))
    return aw, bw, group_map, fmap_tw, pooled41


# ---------------- parquet の点を npz の点順に揃える(exp059 と同一) ----------------
def load_aligned(npz_well, npz_target):
    import pyarrow.parquet as pq
    log("loading parquet ...")
    tbl = pq.read_table(PARQUET)
    df = tbl.to_pandas()
    log(f"parquet rows={len(df):,} cols={df.shape[1]}")
    assert len(df) == len(npz_well), f"row count mismatch {len(df)} vs {len(npz_well)}"
    pw = df["well"].to_numpy().astype(str)
    if np.array_equal(pw, npz_well):
        log("alignment: parquet already in npz point order (well arrays identical)")
    else:
        log("alignment: reordering parquet to npz well order ...")
        idx_by_well = {}
        for i, w in enumerate(pw):
            idx_by_well.setdefault(w, []).append(i)
        order = np.empty(len(df), dtype=np.int64)
        cur = {}; k = 0
        for w in npz_well:
            lst = idx_by_well[w]; j = cur.get(w, 0)
            order[k] = lst[j]; cur[w] = j + 1; k += 1
        df = df.iloc[order].reset_index(drop=True)
    pt = df["target"].to_numpy(np.float64)
    dd = np.abs(pt - npz_target)
    log(f"target check: max|Δ|={dd.max():.4f} mean|Δ|={dd.mean():.5f} (expect ~0; both = TVT-last_known)")
    if dd.max() > 0.5:
        raise SystemExit("ALIGNMENT FAILED: targets differ > 0.5ft — point order mismatch, abort.")
    return df


# ---------------- sub_1 を 単一 HGB で tw-fold OOF 学習 ----------------
def train_hgb_oof(df, feats, well_arr, fmap_tw):
    """typewell 5-fold OOF。各 fold: train から 10% well-holdout を切って warm_start 早停止
    (HGB は外部 eval セットを取れないので warm_start で必要本数だけ追加 → well-holdout RMSE で best_iter)。
    test fold は best_iter の staged_predict を採用。test fold の井は train に一切現れない(honest)。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    K = 5
    X = df[feats].to_numpy(np.float32)
    y = df["target"].to_numpy(np.float32)
    folds = np.array([fmap_tw[w] for w in well_arr])
    uwell = np.asarray(well_arr)
    pred = np.zeros(len(df), np.float64)
    rng = np.random.default_rng(0)
    for f in range(K):
        t0 = time.time()
        te = folds == f; tr = ~te
        tr_wells = np.unique(uwell[tr])
        es_wells = set(rng.choice(tr_wells, max(1, len(tr_wells) // 10), replace=False))
        es_mask = np.isin(uwell, np.array(list(es_wells))) & tr
        fit_mask = tr & ~es_mask
        Xf, yf = X[fit_mask], y[fit_mask]
        Xe, ye = X[es_mask], y[es_mask]
        m = HistGradientBoostingRegressor(warm_start=True, max_iter=ES_STEP, **HGB_KW)
        best_rmse, best_it, bad, it = np.inf, ES_STEP, 0, ES_STEP
        while it <= ES_MAXCAP:
            m.max_iter = it
            m.fit(Xf, yf)
            r = float(np.sqrt(np.mean((m.predict(Xe) - ye) ** 2)))
            if r < best_rmse - 1e-4:
                best_rmse, best_it, bad = r, it, 0
            else:
                bad += 1
                if bad >= ES_PATIENCE:
                    break
            it += ES_STEP
        # test fold を best_it の木数で予測
        ptest = None
        for j, p in enumerate(m.staged_predict(X[te]), start=1):
            if j == best_it:
                ptest = p; break
        if ptest is None:
            ptest = m.predict(X[te])
        pred[te] = ptest
        log(f"  HGB fold{f}: best_iter={best_it} es_rmse={best_rmse:.4f}  ({time.time()-t0:.0f}s)")
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    log(f"HGB OOF delta RMSE (raw booster) = {rmse:.4f}")
    return pred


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
    # 1) canonical 点順(npz) + exp041 OOF
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f}  (exp001 flat = 15.9099)")
    aw, bw, group_map, fmap_tw, pooled41 = build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 per-point reconstruct pooled = {r41:.4f} (must match {pooled41:.4f})")

    # 2) sub_1 (単一 HGB) OOF
    cache = os.path.join(HERE, "sub1_oof_hgb.npz")
    if os.path.exists(cache):
        z = np.load(cache); d_sub1 = z["d_sub1"]; d_sub1_sg = z["d_sub1_sg"]; r_raw = float(z["r_raw"])
        log(f"loaded cached sub_1(HGB) OOF: {cache}  (raw delta RMSE={r_raw:.4f})")
    else:
        df = load_aligned(well, tgt)
        feats = [c for c in df.columns if c not in ("well", "id", "target")]
        log(f"sub_1 features = {len(feats)} (exp059 と同一の 195特徴)")
        well_arr = df["well"].to_numpy().astype(str)
        model_delta = train_hgb_oof(df, feats, well_arr, fmap_tw)
        r_raw = float(np.sqrt(np.mean((model_delta - df["target"].to_numpy(np.float64)) ** 2)))
        md_since = df["md_since"].to_numpy(np.float64)
        pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)  # = pf_ancc - last
        d_sub1 = apply_pp(md_since, model_delta, pf_delta, **PP)
        last = df["last_known_tvt"].to_numpy(np.float64)
        d_sub1_sg = sg_per_well(last + d_sub1, well_arr) - last
        np.savez_compressed(cache, d_sub1=d_sub1, d_sub1_sg=d_sub1_sg, r_raw=r_raw)
    r_sub1 = float(np.sqrt(np.mean((d_sub1 - tgt) ** 2)))
    r_sub1_sg = float(np.sqrt(np.mean((d_sub1_sg - tgt) ** 2)))
    log(f"sub_1(HGB) OOF pooled = {r_sub1:.4f} (apply_pp, no SavGol)  | +SavGol = {r_sub1_sg:.4f}")
    log(f"  [比較] exp059 sub_1(LGB×3+CB×2+Ridge) honest tw-fold = 10.633")

    # 3) blend sweep: blend(w) = w·exp041 + (1−w)·sub_1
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

    # 4) honest bootstrap(exp041 寄り固定 w + argmin)
    groups_arr = np.array([group_map[w] for w in well])
    def sse_by_well(dd):
        e2 = (dd - tgt) ** 2
        return pd.Series(e2).groupby(well, sort=False).sum().to_numpy()
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(groups_arr).groupby(well, sort=False).first().to_numpy()
    sse_41 = sse_by_well(d41)
    for wfix in sorted(set([round(float(wbest), 2), 0.80, 0.85, 0.90])):
        dd = wfix * d41 + (1 - wfix) * d_sub1
        sse_b = sse_by_well(dd)
        pg, ci = C.boot_pgain(sse_b, sse_41, n_well, g_well)
        log(f"[boot] w={wfix:.2f}: blend={np.sqrt(sse_b.sum()/n_well.sum()):.4f}  "
            f"P(blend<exp041)={pg:.2f}  Δpooled CI95=[{ci[0]:+.3f},{ci[1]:+.3f}]")

    np.savez_compressed(os.path.join(HERE, "blend_sweep_hgb.npz"),
                        ws=rows[:, 0], blend=rows[:, 1], blend_sg=rows[:, 2],
                        r41=r41, r_sub1=r_sub1, r_sub1_sg=r_sub1_sg, r_raw=r_raw)
    log("saved blend sweep -> blend_sweep_hgb.npz")


if __name__ == "__main__":
    main()
