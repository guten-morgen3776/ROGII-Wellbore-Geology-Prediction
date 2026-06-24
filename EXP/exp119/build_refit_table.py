"""
exp119 / build_refit_table.py
ユーザ指摘「UK出力が変わったのだから gate も新UKで再学習するのが妥当(gate HGBはその場学習・重み保存せず=
保存しているのは exp041_train_table.csv のテーブル)」に応える。

→ 提出 gate が読む `exp041_train_table.csv` を **augment UK で再生成**(= full re-fit の提出版テーブル)。
   恒等的に UK 依存の列だけ変わるので 754 井は旧テーブルと一致・19 井のみ更新するはず、を assert。
   さらに **提出 gate と同じ CONSIST-only(12特徴)honest CV** を baseline/refit 両方で測る
   (これまで報告の 8.1824/8.1512 は full-FEATS。提出は CONSIST-only なので両者を出して誤解を防ぐ)。

出力: exp119_train_table.csv(augment UK), CONSIST-only honest CV
usage: EXP/exp008/.venv/bin/python EXP/exp119/build_refit_table.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import combiner as C
import postproc as PP

BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
COMP034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
UKAUG = os.path.join(HERE, "uk_aug_aligned.npz")
OLD_TABLE = os.path.join(ROOT, "EXP", "exp041", "exp041_train_table.csv")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
OUT = os.path.join(HERE, "exp119_train_table.csv")
W_BLEND = 0.85
CONSIST = ["sel_mean", "uk_mean", "sel_absmean", "uk_absmean", "sel_std", "uk_std",
           "seedstd_mean", "seedstd_max", "seedstd_p90", "disagree_rms",
           "sel_uk_corr", "sel_minus_uk_mean"]
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def per_well_table(sel, uk, ss, tgt, well):
    """combiner.build_stats を array 入力で再現 + oracle a*,b*(submission テーブルの該当列)。"""
    df = pd.DataFrame({"well": well, "s": sel, "u": uk, "t": tgt, "ss": ss})
    df["s2"] = df.s*df.s; df["u2"] = df.u*df.u; df["su"] = df.s*df.u
    df["st"] = df.s*df.t; df["ut"] = df.u*df.t; df["t2"] = df.t*df.t
    g = df.groupby("well", sort=False)
    st = g.agg(Sss=("s2","sum"), Suu=("u2","sum"), Ssu=("su","sum"),
              Sst=("st","sum"), Sut=("ut","sum"), Stt=("t2","sum"),
              n=("t","size"), sel_mean=("s","mean"), uk_mean=("u","mean"),
              sel_absmean=("s", lambda x: np.mean(np.abs(x))),
              uk_absmean=("u", lambda x: np.mean(np.abs(x))),
              sel_std=("s","std"), uk_std=("u","std"),
              seedstd_mean=("ss","mean"), seedstd_max=("ss","max"),
              seedstd_p90=("ss", lambda x: np.percentile(x,90))).reset_index()
    st["disagree_rms"] = np.sqrt(np.maximum((st.Sss-2*st.Ssu+st.Suu)/st.n,0))
    cov = st.Ssu/st.n - st.sel_mean*st.uk_mean
    st["sel_uk_corr"] = cov/(st.sel_std*st.uk_std+1e-9)
    st["sel_minus_uk_mean"] = st.sel_mean - st.uk_mean
    ab = np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))])
    st["a_star"] = ab[:,0]; st["b_star"] = ab[:,1]
    return st.rename(columns={"well":"wid"})


def consist_only_oof_proj(sel, uk, ss, tgt, well, sub75, md_since, dz):
    """提出 gate と同じ CONSIST-only 特徴で honest tw-fold OOF → proj pooled。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    st = per_well_table(sel, uk, ss, tgt, well)
    grp = pd.read_csv(C.GRP)[["wid","typewell_group"]]
    st = st.merge(grp, on="wid", how="left")
    gmap = dict(zip(st.wid, st.typewell_group.fillna(-1).astype(int)))
    st2 = st.rename(columns={"wid":"well"})
    fmap = C.make_folds(st2, gmap, "tw")
    X = st[CONSIST].values; a_star = st.a_star.values; b_star = st.b_star.values
    folds = np.array([fmap[w] for w in st.wid]); a_pred = np.zeros(len(st)); b_pred = np.zeros(len(st))
    for f in range(5):
        tr = folds != f; te = folds == f
        ga, gb = C.global_ab(st2[tr]); wts = st.n.values[tr]
        ma = HistGradientBoostingRegressor(**GBDT_KW).fit(X[tr], a_star[tr], sample_weight=wts)
        mb = HistGradientBoostingRegressor(**GBDT_KW).fit(X[tr], b_star[tr], sample_weight=wts)
        a_pred[te] = ga + 0.5*(ma.predict(X[te])-ga); b_pred[te] = gb + 0.5*(mb.predict(X[te])-gb)
    aw = dict(zip(st.wid, a_pred)); bw = dict(zip(st.wid, b_pred))
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt*sel + b_pt*uk
    blend = W_BLEND*d41 + (1-W_BLEND)*sub75
    proj = PP.projection(blend, well, md_since, dz, deg=4, raw_w=0.45)
    return float(np.sqrt(np.mean((proj-tgt)**2))), float(np.sqrt(np.mean((blend-tgt)**2)))


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str); tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64); uk0 = b["uk"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64)
    ss = np.load(COMP034, allow_pickle=True)["sel_seed_std"].astype(np.float64)
    za = np.load(UKAUG, allow_pickle=True); uk_aug = za["uk_aug"].astype(np.float64)
    changed = set(za["changed_wells"].astype(str));
    pdf = pq.read_table(PARQUET, columns=["well","md_since","dz"]).to_pandas()
    md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)

    old = pd.read_csv(OLD_TABLE)
    new_aug = per_well_table(sel, uk_aug, ss, tgt, well)   # augment UK の per-well stats

    # --- recomputed-with-OLD-uk check: must reproduce exp041_train_table CONSIST+oracle ---
    new_old = per_well_table(sel, uk0, ss, tgt, well)
    m = old.set_index("wid"); chk_cols = CONSIST + ["a_star","b_star","n"]
    no = new_old.set_index("wid")
    worst = {c: float(np.max(np.abs(m[c].astype(float) - no.loc[m.index, c].astype(float)))) for c in chk_cols}
    log("recompute-with-OLD-uk vs exp041_train_table.csv max|Δ| (must ~0):")
    for c in chk_cols: log(f"    {c:>16}: {worst[c]:.2e}")
    assert max(worst.values()) < 1e-4, "recompute path does not reproduce exp041_train_table!"

    # --- build augment table = old table with UK-dependent cols replaced ---
    na = new_aug.set_index("wid")
    refit = old.copy().set_index("wid")
    for c in CONSIST + ["a_star","b_star","n"]:
        refit[c] = na.loc[refit.index, c].values
    refit = refit.reset_index()
    refit.to_csv(OUT, index=False)
    log(f"wrote {OUT}")

    # --- verify locality: UK-indep cols identical for ALL 773; UK-dep differ only on 19 ---
    uk_indep = ["sel_mean","sel_absmean","sel_std","seedstd_mean","seedstd_max","seedstd_p90"]
    uk_dep = ["uk_mean","uk_absmean","uk_std","disagree_rms","sel_uk_corr","sel_minus_uk_mean","a_star","b_star"]
    ro = refit.set_index("wid");
    for c in uk_indep:
        d = float(np.max(np.abs(ro[c].astype(float) - m[c].astype(float))))
        assert d < 1e-9, f"UK-indep col {c} changed (max|Δ|={d})!"
    log(f"UK-independent cols (sel_*/seedstd_*): identical for all 773 (max|Δ|<1e-9) OK")
    diff_wells = []
    for w in ro.index:
        dd = max(abs(float(ro.loc[w,c]) - float(m.loc[w,c])) for c in uk_dep)
        if dd > 1e-9: diff_wells.append(w)
    log(f"UK-dependent cols differ on {len(diff_wells)} wells (expect 19); "
        f"all in changed set: {set(diff_wells)==changed}")
    assert len(diff_wells) == 19 and set(diff_wells) == changed

    # --- CONSIST-only honest CV (submission-faithful) baseline vs refit ---
    log("\n=== CONSIST-only honest CV (= 提出 gate と同じ12特徴, tw-fold λ0.5) ===")
    p0, bl0 = consist_only_oof_proj(sel, uk0, ss, tgt, well, sub75, md_since, dz)
    p1, bl1 = consist_only_oof_proj(sel, uk_aug, ss, tgt, well, sub75, md_since, dz)
    log(f"  baseline(旧UK)  : blend={bl0:.4f}  proj={p0:.4f}")
    log(f"  full re-fit(aug) : blend={bl1:.4f}  proj={p1:.4f}   Δproj={p1-p0:+.4f}")
    log(f"\n(参考 full-FEATS honest CV: baseline 8.1824 / full re-fit 8.1512 / faithful 8.1731)")
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
