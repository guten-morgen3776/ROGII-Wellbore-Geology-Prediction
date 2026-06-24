"""
exp119 / analysis_robust.py
honest CV の改善 8.1824→8.1512(Δ−0.0312)を分解・頑健性検査する。

問い: augment-UK は 19井しか UK を変えず standalone は −0.0196 なのに、gated blend は −0.0312
      改善した。これは gate(GBDT)を新 UK で再学習した波及(spillover)が大半。これは
      本物の再較正か、再学習のチャーン(fold/seed 依存の偶然)か?

手順:
  1) 分解: only19(19井のみ aug の weight+UK、754井は baseline 完全固定) vs full-aug。
     → spillover(754井) と direct(19井)を切り分け。
  2) 頑健性: fold protocol × GBDT seed を振って base/aug proj を再測。
     augment Δproj が安定して負なら本物、符号が揺れるならチャーン。
  3) placebo: 19井ランダム選択に同規模の UK 摂動を与え gate 再学習 → Δproj 分布(null)。

usage: EXP/exp008/.venv/bin/python EXP/exp119/analysis_robust.py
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
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
W_BLEND = 0.85
CONSIST = ["sel_mean", "uk_mean", "sel_absmean", "uk_absmean", "sel_std", "uk_std",
           "seedstd_mean", "seedstd_max", "seedstd_p90", "disagree_rms",
           "sel_uk_corr", "sel_minus_uk_mean"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_stats_arrays(sel, uk, ss, tgt, well):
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


_AUX = None


def _aux():
    global _AUX
    if _AUX is None:
        wf = pd.read_csv(C.WFEAT)[["wid"] + C.WF_LEAKFREE]
        e28 = pd.read_csv(C.E28)[["wid"] + C.E28_LEAKFREE]
        grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
        _AUX = (wf, e28, grp)
    return _AUX


def gated_weights(sel, uk, ss, tgt, well, fold_kind="tw", fold_seed=0, gbdt_seed=0):
    """return per-well a_pred,b_pred dict for the gated combiner (full FEATS, lam=0.5)."""
    st = build_stats_arrays(sel, uk, ss, tgt, well)
    wf, e28, grp = _aux()
    st = st.merge(wf, left_on="well", right_on="wid", how="left")
    st = st.merge(e28, left_on="well", right_on="wid", how="left", suffixes=("", "_e28"))
    st = st.merge(grp, left_on="well", right_on="wid", how="left", suffixes=("", "_g"))
    group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))
    FEATS = CONSIST + C.WF_LEAKFREE + C.E28_LEAKFREE
    for c in FEATS:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st[FEATS] = st[FEATS].fillna(st[FEATS].median())
    ab = np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))])
    st["a_star"] = ab[:, 0]; st["b_star"] = ab[:, 1]
    fmap = C.make_folds(st, group_map, fold_kind, seed=fold_seed)
    kw = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
              l2_regularization=1.0, min_samples_leaf=25, random_state=gbdt_seed)
    _, _, (a_pred, b_pred) = C.eval_combiner(st, FEATS, fmap, 0.5, kw)
    aw = dict(zip(st.well, a_pred)); bw = dict(zip(st.well, b_pred))
    return aw, bw


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str); tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64); uk0 = b["uk"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64); group = b["group"].astype(int)
    ss = np.load(COMP034, allow_pickle=True)["sel_seed_std"].astype(np.float64)
    za = np.load(UKAUG, allow_pickle=True)
    uk_aug = za["uk_aug"].astype(np.float64)
    changed = set(za["changed_wells"].astype(str).tolist())
    pdf = pq.read_table(PARQUET, columns=["well", "md_since", "dz"]).to_pandas()
    md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)
    chg_mask = np.array([w in changed for w in well])

    def proj_of(a_pt, b_pt, uk):
        d41 = a_pt * sel + b_pt * uk
        blend = W_BLEND * d41 + (1 - W_BLEND) * sub75
        return PP.projection(blend, well, md_since, dz, deg=4, raw_w=0.45)

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))

    # baseline + full augment weights (tw, seed0)
    aw0, bw0 = gated_weights(sel, uk0, ss, tgt, well, "tw", 0, 0)
    aw1, bw1 = gated_weights(sel, uk_aug, ss, tgt, well, "tw", 0, 0)
    a0 = np.array([aw0[w] for w in well]); b0 = np.array([bw0[w] for w in well])
    a1 = np.array([aw1[w] for w in well]); b1 = np.array([bw1[w] for w in well])
    proj_base = proj_of(a0, b0, uk0)
    proj_aug = proj_of(a1, b1, uk_aug)
    log(f"base proj={pooled(proj_base):.4f}  full-aug proj={pooled(proj_aug):.4f}  "
        f"Δ={pooled(proj_aug)-pooled(proj_base):+.4f}")

    # ---- 1) decomposition: only19 (754 frozen to baseline; 19 use aug weights+uk) ----
    a_h = a0.copy(); b_h = b0.copy(); uk_h = uk0.copy()
    a_h[chg_mask] = a1[chg_mask]; b_h[chg_mask] = b1[chg_mask]; uk_h[chg_mask] = uk_aug[chg_mask]
    proj_only19 = proj_of(a_h, b_h, uk_h)
    log("\n=== decomposition ===")
    log(f"  base                = {pooled(proj_base):.4f}")
    log(f"  only19(19井のみ更新)  = {pooled(proj_only19):.4f}   direct19 Δ={pooled(proj_only19)-pooled(proj_base):+.4f}")
    log(f"  full-aug(全井)        = {pooled(proj_aug):.4f}   spillover754 Δ={pooled(proj_aug)-pooled(proj_only19):+.4f}")

    # also: pure UK swap, weights frozen at baseline (754+19 all use a0,b0; only uk->aug on 19)
    proj_ukonly = proj_of(a0, b0, uk_h)  # uk_h = uk0 except 19 wells aug
    log(f"  pure-UK-swap(weights固定) = {pooled(proj_ukonly):.4f}   Δ={pooled(proj_ukonly)-pooled(proj_base):+.4f}")

    # ---- 2) robustness across fold protocol x gbdt seed ----
    log("\n=== robustness: Δproj(aug - base) across fold/seed ===")
    configs = [("tw", 0, s) for s in range(5)] + [("well", s, 0) for s in range(3)]
    rob = []
    for fk, fs, gs in configs:
        aw_b, bw_b = gated_weights(sel, uk0, ss, tgt, well, fk, fs, gs)
        aw_a, bw_a = gated_weights(sel, uk_aug, ss, tgt, well, fk, fs, gs)
        ab = np.array([aw_b[w] for w in well]); bb = np.array([bw_b[w] for w in well])
        aa = np.array([aw_a[w] for w in well]); ba = np.array([bw_a[w] for w in well])
        pb = pooled(proj_of(ab, bb, uk0)); pa = pooled(proj_of(aa, ba, uk_aug))
        rob.append((f"{fk}_fs{fs}_gs{gs}", pb, pa, pa - pb))
        log(f"  {fk:4s} fold_seed={fs} gbdt_seed={gs}:  base={pb:.4f}  aug={pa:.4f}  Δ={pa-pb:+.4f}")
    dd = np.array([r[3] for r in rob])
    log(f"  Δproj mean={dd.mean():+.4f}  std={dd.std():.4f}  min={dd.min():+.4f}  max={dd.max():+.4f}  "
        f"frac_neg={np.mean(dd<0):.2f}")

    # ---- 3) placebo: 19 random wells get same-energy UK perturbation, refit, measure Δproj ----
    log("\n=== placebo null: perturb 19 RANDOM wells' UK (matched energy), refit gate ===")
    # energy = per-perturbed-well RMS of real augment deltas
    delta = uk_aug - uk0
    chg_wells = np.unique(well[chg_mask])
    perwell_rms = []
    for w in chg_wells:
        m = well == w
        perwell_rms.append(float(np.sqrt(np.mean(delta[m] ** 2))))
    energy = float(np.median(perwell_rms))
    log(f"  real augment per-well delta RMS median = {energy:.3f} ft (applied as Gaussian noise to randoms)")
    uwells = np.unique(well)
    rng = np.random.default_rng(0)
    null = []
    for trial in range(20):
        pick = set(rng.choice(uwells, 19, replace=False).tolist())
        pmask = np.array([w in pick for w in well])
        uk_p = uk0.copy()
        uk_p[pmask] = uk0[pmask] + energy * rng.standard_normal(int(pmask.sum()))
        aw_p, bw_p = gated_weights(sel, uk_p, ss, tgt, well, "tw", 0, 0)
        ap = np.array([aw_p[w] for w in well]); bp = np.array([bw_p[w] for w in well])
        pp = pooled(proj_of(ap, bp, uk_p))
        null.append(pp - pooled(proj_base))
    null = np.array(null)
    log(f"  placebo Δproj: mean={null.mean():+.4f}  std={null.std():.4f}  "
        f"min={null.min():+.4f}  max={null.max():+.4f}")
    real = pooled(proj_aug) - pooled(proj_base)
    z = (real - null.mean()) / (null.std() + 1e-9)
    log(f"  real augment Δ={real:+.4f}  vs placebo null → z={z:+.2f}  "
        f"frac_null<=real={np.mean(null <= real):.2f}")
    log(f"\n(done {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
