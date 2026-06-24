"""
exp119 / rebuild_gated.py
exp94(0.85*d41 + 0.15*sub75 + projection)の **UK 部分のみ** を exp117 augment-UK に差し替え、
honest 773井プール RMSE を測る。

UK は exp041 gated combiner の片腕(b腕)。差し替えは d41 の再構成で表現:
  d41_aug = a_w·d_sel + b_w·d_uk_aug
ここで (a_w,b_w) は uk を uk_aug に替えて再計算した整合性特徴 + oracle で per-fold GBDT 学習(λ=0.5)。

検算:
  - 制御(uk=bundle uk)で 8.349/8.2582/8.1824 を再現 → パラメタ化経路が exp93/exp94 と同一。
  - augment(uk=uk_aug)で blend/projection を測り、exp94 baseline(8.1824)との差を group bootstrap で評価。

入力: analysis_bundle.npz(sel/uk/target/well/group/sub75), exp034_components(seed_std),
      uk_aug_aligned.npz(uk_aug), exp059 parquet(md_since/dz)。
usage: EXP/exp008/.venv/bin/python EXP/exp119/rebuild_gated.py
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
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_stats_arrays(sel, uk, ss, tgt, well):
    """combiner.build_stats を array 入力で厳密再現(uk を差し替え可能に)。"""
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


def build_gated_oof(sel, uk, ss, tgt, well, tag=""):
    """exp93 build_exp041_oof を uk 差し替え可能に再現 → (a_pt, b_pt, st, group_map, fmap_tw)。"""
    st = build_stats_arrays(sel, uk, ss, tgt, well)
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
    log(f"[{tag}] exp041 gated tw-OOF pooled = {pooled41:.4f}")
    aw = dict(zip(st.well, a_pred)); bw = dict(zip(st.well, b_pred))
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    return a_pt, b_pt, st, group_map, fmap_tw


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str)
    tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64)
    uk0 = b["uk"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64)
    group = b["group"].astype(int)
    ss = np.load(COMP034, allow_pickle=True)["sel_seed_std"].astype(np.float64)
    za = np.load(UKAUG, allow_pickle=True)
    assert np.array_equal(za["well"].astype(str), well), "uk_aug not aligned to bundle"
    uk_aug = za["uk_aug"].astype(np.float64)
    changed = set(za["changed_wells"].astype(str).tolist())
    log(f"points={len(well):,} wells={len(np.unique(well))} changed_wells={len(changed)}")

    pdf = pq.read_table(PARQUET, columns=["well", "md_since", "dz"]).to_pandas()
    assert np.array_equal(pdf["well"].to_numpy().astype(str), well), "parquet not aligned"
    md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))

    flat = pooled(np.zeros_like(tgt))
    log(f"flat persistence = {flat:.4f} (expect 15.9099)")
    assert abs(flat - 15.9099) < 1e-3

    # ---------- CONTROL: uk = bundle uk → must reproduce 8.349/8.2582/8.1824 ----------
    a0, b0, st0, gm0, fm0 = build_gated_oof(sel, uk0, ss, tgt, well, tag="control")
    d41_0 = a0 * sel + b0 * uk0
    blend0 = W_BLEND * d41_0 + (1 - W_BLEND) * sub75
    proj0 = PP.projection(blend0, well, md_since, dz, deg=4, raw_w=0.45)
    log(f"[control] d41={pooled(d41_0):.4f} (exp8.349) blend={pooled(blend0):.4f} (exp8.2582) "
        f"proj={pooled(proj0):.4f} (exp8.1824)")
    assert abs(pooled(blend0) - 8.2582) < 3e-3, "control blend mismatch — parameterized path bug"
    assert abs(pooled(proj0) - 8.1824) < 3e-3, "control proj mismatch"

    # ---------- AUGMENT: uk = uk_aug ----------
    a1, b1, st1, gm1, fm1 = build_gated_oof(sel, uk_aug, ss, tgt, well, tag="augment")
    d41_1 = a1 * sel + b1 * uk_aug
    blend1 = W_BLEND * d41_1 + (1 - W_BLEND) * sub75
    proj1 = PP.projection(blend1, well, md_since, dz, deg=4, raw_w=0.45)
    log(f"[augment] d41={pooled(d41_1):.4f} blend={pooled(blend1):.4f} proj={pooled(proj1):.4f}")

    # ---------- deltas + group bootstrap P(gain) ----------
    log("\n=== exp119 (augment-UK) vs exp94 baseline ===")
    log(f"  d41    : {pooled(d41_0):.4f} -> {pooled(d41_1):.4f}   Δ={pooled(d41_1)-pooled(d41_0):+.4f}")
    log(f"  blend  : {pooled(blend0):.4f} -> {pooled(blend1):.4f}   Δ={pooled(blend1)-pooled(blend0):+.4f}")
    log(f"  proj   : {pooled(proj0):.4f} -> {pooled(proj1):.4f}   Δ={pooled(proj1)-pooled(proj0):+.4f}")

    # per-well SSE for bootstrap (proj level = the actual exp119 submission target)
    def sse_by_well(d):
        e2 = (d - tgt) ** 2
        return pd.Series(e2).groupby(well, sort=False).sum().to_numpy()
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(group).groupby(well, sort=False).first().to_numpy()
    for name, d0, d1 in [("blend", blend0, blend1), ("proj", proj0, proj1)]:
        sse0 = sse_by_well(d0); sse1 = sse_by_well(d1)
        pg, ci = C.boot_pgain(sse1, sse0, n_well, g_well)
        log(f"  [boot {name}] P(aug<base)={pg:.3f}  Δpooled CI95=[{ci[0]:+.4f},{ci[1]:+.4f}]")

    # restricted to the 19 changed wells (where augment actually does anything)
    chg_mask = np.array([w in changed for w in well])
    chg_wells = np.unique(well[chg_mask])
    for name, d0, d1 in [("proj", proj0, proj1)]:
        e0 = float(np.sqrt(np.mean((d0[chg_mask] - tgt[chg_mask]) ** 2)))
        e1 = float(np.sqrt(np.mean((d1[chg_mask] - tgt[chg_mask]) ** 2)))
        log(f"  [changed-{len(chg_wells)}wells {name}] {e0:.4f} -> {e1:.4f}  Δ={e1-e0:+.4f}")

    # save outputs for plotting / submission table
    np.savez_compressed(os.path.join(HERE, "exp119_oof.npz"),
                        well=well, target=tgt, group=group,
                        d41_base=d41_0, d41_aug=d41_1,
                        blend_base=blend0, blend_aug=blend1,
                        proj_base=proj0, proj_aug=proj1,
                        changed_wells=np.array(sorted(changed)))
    # per-well summary for the 19 changed wells
    rows = []
    for w in chg_wells:
        m = well == w
        rows.append(dict(well=w, n=int(m.sum()),
                         proj_base=float(np.sqrt(np.mean((proj0[m]-tgt[m])**2))),
                         proj_aug=float(np.sqrt(np.mean((proj1[m]-tgt[m])**2))),
                         b_base=float(b0[m][0]), b_aug=float(b1[m][0]),
                         a_base=float(a0[m][0]), a_aug=float(a1[m][0])))
    cw = pd.DataFrame(rows); cw["d_proj"] = cw.proj_aug - cw.proj_base
    cw.sort_values("d_proj").to_csv(os.path.join(HERE, "changed_wells.csv"), index=False)
    log(f"\nsaved exp119_oof.npz + changed_wells.csv  (done {time.time()-t0:.0f}s)")
    # headline
    log(f"\nHEADLINE  exp94 proj = {pooled(proj0):.4f}  ->  exp119 (augment-UK) proj = {pooled(proj1):.4f}  "
        f"(Δ={pooled(proj1)-pooled(proj0):+.4f})")


if __name__ == "__main__":
    main()
