"""
exp119 / compute_final.py
FAITHFUL "swap UK only" variant の honest CV を正確に計算し、提出に使う canonical OOF を保存。

設計(= 提出NBが実際に計算するもの):
  - gate モデルは exp94 のまま(exp041_train_table = 旧UK で学習; honest CV では旧UKで per-fold 学習)。
  - 推論時に整合性特徴を各井で再計算 → UK を augment に替えると 19 境界井だけ特徴が変わり weight 再計算。
  - 754 井は UK 不変 → 特徴・weight・予測すべて exp94 と byte 一致。19 井のみ augment UK で更新。
  → gate 再学習(=スピルオーバー churn 8.1512)は持ち込まない。本物の利得(19井)だけを得る。

honest CV(typewell 5-fold, leak-free):
  gate を OLD st(旧UK)で per-fold 学習 → 予測は X_pred(754=旧特徴, 19=augment特徴)。
  d41_v1 = a_pred·sel + b_pred·uk_v1   (uk_v1: 754=uk0, 19=uk_aug)

usage: EXP/exp008/.venv/bin/python EXP/exp119/compute_final.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import combiner as C
import postproc as PP

BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
COMP034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
UKAUG = os.path.join(HERE, "uk_aug_aligned.npz")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
W_BLEND = 0.85
CONSIST = ["sel_mean", "uk_mean", "sel_absmean", "uk_absmean", "sel_std", "uk_std",
           "seedstd_mean", "seedstd_max", "seedstd_p90", "disagree_rms",
           "sel_uk_corr", "sel_minus_uk_mean"]
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_st(sel, uk, ss, tgt, well):
    df = pd.DataFrame({"well": well, "s": sel, "u": uk, "t": tgt, "ss": ss})
    df["s2"] = df.s * df.s; df["u2"] = df.u * df.u; df["su"] = df.s * df.u
    df["st"] = df.s * df.t; df["ut"] = df.u * df.t; df["t2"] = df.t * df.t
    g = df.groupby("well", sort=False)
    st = g.agg(Sss=("s2", "sum"), Suu=("u2", "sum"), Ssu=("su", "sum"),
              Sst=("st", "sum"), Sut=("ut", "sum"), Stt=("t2", "sum"),
              n=("t", "size"), sel_mean=("s", "mean"), uk_mean=("u", "mean"),
              sel_absmean=("s", lambda x: np.mean(np.abs(x))),
              uk_absmean=("u", lambda x: np.mean(np.abs(x))),
              sel_std=("s", "std"), uk_std=("u", "std"),
              seedstd_mean=("ss", "mean"), seedstd_max=("ss", "max"),
              seedstd_p90=("ss", lambda x: np.percentile(x, 90))).reset_index()
    st["disagree_rms"] = np.sqrt(np.maximum((st.Sss - 2 * st.Ssu + st.Suu) / st.n, 0))
    cov = st.Ssu / st.n - st.sel_mean * st.uk_mean
    st["sel_uk_corr"] = cov / (st.sel_std * st.uk_std + 1e-9)
    st["sel_minus_uk_mean"] = st.sel_mean - st.uk_mean
    return st


def merge_feats(st):
    wf = pd.read_csv(C.WFEAT)[["wid"] + C.WF_LEAKFREE]
    e28 = pd.read_csv(C.E28)[["wid"] + C.E28_LEAKFREE]
    grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
    st = st.merge(wf, left_on="well", right_on="wid", how="left")
    st = st.merge(e28, left_on="well", right_on="wid", how="left", suffixes=("", "_e28"))
    st = st.merge(grp, left_on="well", right_on="wid", how="left", suffixes=("", "_g"))
    group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))
    FEATS = CONSIST + C.WF_LEAKFREE + C.E28_LEAKFREE
    for c in FEATS:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st[FEATS] = st[FEATS].fillna(st[FEATS].median())
    return st, FEATS, group_map


def eval_swap(st_old, st_aug, FEATS, fmap, lam=0.5):
    """train gate on OLD st per-fold, predict on X_pred(754=old, 19=aug feats)."""
    a_star = st_old["a_star"].values; b_star = st_old["b_star"].values
    X_old = st_old[FEATS].values
    X_pred = st_aug[FEATS].values   # == X_old except 19 changed wells' CONSIST cols
    nrow = len(st_old)
    a_pred = np.zeros(nrow); b_pred = np.zeros(nrow)
    folds = np.array([fmap[w] for w in st_old.well])
    for f in range(5):
        tr = folds != f; te = folds == f
        ga, gb = C.global_ab(st_old[tr]); wts = st_old.n.values[tr]
        ma = HistGradientBoostingRegressor(**GBDT_KW).fit(X_old[tr], a_star[tr], sample_weight=wts)
        mb = HistGradientBoostingRegressor(**GBDT_KW).fit(X_old[tr], b_star[tr], sample_weight=wts)
        a_pred[te] = ga + lam * (ma.predict(X_pred[te]) - ga)
        b_pred[te] = gb + lam * (mb.predict(X_pred[te]) - gb)
    return a_pred, b_pred


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str); tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64); uk0 = b["uk"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64); group = b["group"].astype(int)
    d41_bundle = b["d41"].astype(np.float64)
    ss = np.load(COMP034, allow_pickle=True)["sel_seed_std"].astype(np.float64)
    za = np.load(UKAUG, allow_pickle=True)
    uk_aug = za["uk_aug"].astype(np.float64)
    changed = set(za["changed_wells"].astype(str).tolist())
    chg_mask = np.array([w in changed for w in well])
    pdf = pq.read_table(PARQUET, columns=["well", "md_since", "dz"]).to_pandas()
    md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))

    # st_old / st_aug
    st_old = build_st(sel, uk0, ss, tgt, well)
    st_aug = build_st(sel, uk_aug, ss, tgt, well)
    st_old, FEATS, gmap = merge_feats(st_old)
    st_aug, _, _ = merge_feats(st_aug)
    ab = np.array([C.oracle_ab(st_old.iloc[i]) for i in range(len(st_old))])
    st_old["a_star"] = ab[:, 0]; st_old["b_star"] = ab[:, 1]
    fmap = C.make_folds(st_old, gmap, "tw")

    # --- baseline (gate old, predict old) — must reproduce 8.1824 ---
    a0, b0 = eval_swap(st_old, st_old, FEATS, fmap)
    a0p = np.array([a0[list(st_old.well).index(w)] for w in well]) if False else None
    # map per-well -> per-point
    aw0 = dict(zip(st_old.well, a0)); bw0 = dict(zip(st_old.well, b0))
    a0_pt = np.array([aw0[w] for w in well]); b0_pt = np.array([bw0[w] for w in well])
    d41_0 = a0_pt * sel + b0_pt * uk0
    blend0 = W_BLEND * d41_0 + (1 - W_BLEND) * sub75
    proj0 = PP.projection(blend0, well, md_since, dz, deg=4, raw_w=0.45)
    log(f"[control] d41={pooled(d41_0):.4f} blend={pooled(blend0):.4f} proj={pooled(proj0):.4f} "
        f"(exp 8.349/8.2582/8.1824) | d41 vs bundle max|Δ|={np.max(np.abs(d41_0-d41_bundle)):.2e}")
    assert abs(pooled(proj0) - 8.1824) < 3e-3, "control proj mismatch"

    # --- variant #1: gate old, predict (754 old / 19 aug feats), uk_v1 (754 uk0 / 19 aug) ---
    a1, b1 = eval_swap(st_old, st_aug, FEATS, fmap)
    aw1 = dict(zip(st_old.well, a1)); bw1 = dict(zip(st_old.well, b1))
    a1_pt = np.array([aw1[w] for w in well]); b1_pt = np.array([bw1[w] for w in well])
    uk_v1 = np.where(chg_mask, uk_aug, uk0)
    d41_1 = a1_pt * sel + b1_pt * uk_v1
    blend1 = W_BLEND * d41_1 + (1 - W_BLEND) * sub75
    proj1 = PP.projection(blend1, well, md_since, dz, deg=4, raw_w=0.45)

    # sanity: 754 unchanged wells must be byte-identical to baseline at every stage
    unchg = ~chg_mask
    log("\n=== FAITHFUL variant #1 (swap UK only, keep exp94 gate) ===")
    log(f"  754井 d41 identical to base : max|Δ|={np.max(np.abs(d41_1[unchg]-d41_0[unchg])):.2e}")
    log(f"  754井 proj identical to base: max|Δ|={np.max(np.abs(proj1[unchg]-proj0[unchg])):.2e}")
    log(f"  d41   : {pooled(d41_0):.4f} -> {pooled(d41_1):.4f}   Δ={pooled(d41_1)-pooled(d41_0):+.4f}")
    log(f"  blend : {pooled(blend0):.4f} -> {pooled(blend1):.4f}   Δ={pooled(blend1)-pooled(blend0):+.4f}")
    log(f"  proj  : {pooled(proj0):.4f} -> {pooled(proj1):.4f}   Δ={pooled(proj1)-pooled(proj0):+.4f}")

    # bootstrap P(gain) at proj level
    def sse_by_well(d):
        return pd.Series((d - tgt) ** 2).groupby(well, sort=False).sum().to_numpy()
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(group).groupby(well, sort=False).first().to_numpy()
    pg, ci = C.boot_pgain(sse_by_well(proj1), sse_by_well(proj0), n_well, g_well)
    log(f"  [boot proj] P(v1<base)={pg:.3f}  Δpooled CI95=[{ci[0]:+.4f},{ci[1]:+.4f}]")

    # over the 19 changed wells only
    e0 = float(np.sqrt(np.mean((proj0[chg_mask] - tgt[chg_mask]) ** 2)))
    e1 = float(np.sqrt(np.mean((proj1[chg_mask] - tgt[chg_mask]) ** 2)))
    log(f"  [19 changed wells proj] {e0:.4f} -> {e1:.4f}  Δ={e1-e0:+.4f}")

    np.savez_compressed(os.path.join(HERE, "exp119_final.npz"),
                        well=well, target=tgt, group=group, chg_mask=chg_mask,
                        proj_base=proj0, proj_v1=proj1, blend_base=blend0, blend_v1=blend1,
                        d41_base=d41_0, d41_v1=d41_1,
                        changed_wells=np.array(sorted(changed)))
    log(f"\nHEADLINE  exp94 = {pooled(proj0):.4f}  ->  exp119 (faithful UK swap) = {pooled(proj1):.4f}  "
        f"(Δ={pooled(proj1)-pooled(proj0):+.4f}, genuine 19-well gain, leak-free, churn無)")
    log(f"(also recorded: full gate re-fit = 8.1512 but churn → 不採用)")
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
