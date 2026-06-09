"""exp041 ablation — which feature families drive the gated-combiner tw-fold win,
and does a MINIMAL robust set capture it (best LB-transfer candidate)?"""
import numpy as np, pandas as pd
import combiner as C  # reuse build_stats / eval_combiner / eval_lin2 / make_folds / boot_pgain

st = C.build_stats()
wf = pd.read_csv(C.WFEAT)[["wid"] + C.WF_LEAKFREE]
e28 = pd.read_csv(C.E28)[["wid"] + C.E28_LEAKFREE]
grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
st = st.merge(wf, left_on="well", right_on="wid", how="left")
st = st.merge(e28, left_on="well", right_on="wid", how="left", suffixes=("", "_e28"))
st = st.merge(grp, left_on="well", right_on="wid", how="left", suffixes=("", "_g"))
group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))

CONSIST = ["sel_mean","uk_mean","sel_absmean","uk_absmean","sel_std","uk_std",
           "seedstd_mean","seedstd_max","seedstd_p90","disagree_rms","sel_uk_corr","sel_minus_uk_mean"]
ALL = CONSIST + C.WF_LEAKFREE + C.E28_LEAKFREE
for c in ALL:
    st[c] = pd.to_numeric(st[c], errors="coerce")
st[ALL] = st[ALL].fillna(st[ALL].median())
ab = np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))])
st["a_star"] = ab[:,0]; st["b_star"] = ab[:,1]

fm = C.make_folds(st, group_map, "tw")
fmw = C.make_folds(st, group_map, "well")
n = st.n.values; groups_arr = np.array([group_map[w] for w in st.well])
_, lin2_sse = C.eval_lin2(st, fm)
lin2_tw = C.pooled_from_sse(lin2_sse, n)
kw = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
          l2_regularization=1.0, min_samples_leaf=25, random_state=0)

SPATIAL_LOC = ["cx","cy","nn1_dist","nn5_dist","n_within_5k","field_dist",
               "cloud_onesided_R","bbox_out_frac","cloud_min_dist","n_cloud"]
GEOL_TW = ["tw_len","tw_tvt_span","tw_gr_range","tw_n_geol","tw_covers_band","tw_margin_lo",
           "tw_margin_hi","tw_grad_band","tw_gr_std_band","n_surf","layer_thick_min","layer_thick_med",
           "surf_prox_med","surf_prox_min","n_surf_crossed_eval","surf_dip","surf_roughness"]
SETS = {
    "ALL (44+12+4)": ALL,
    "wellfeat-only (no preds)": C.WF_LEAKFREE + C.E28_LEAKFREE,
    "NO-SPATIAL (drop x/y/iso/cloud)": [f for f in ALL if f not in SPATIAL_LOC],
    "geology+typewell ONLY": GEOL_TW,
    "GR+PFunc+geom (no spatial,no geol-surf)": [f for f in ALL if f not in SPATIAL_LOC and f not in GEOL_TW],
    "consistency-only": CONSIST,
}
print(f"lin2 tw-OOF baseline = {lin2_tw:.4f}  (lam=0.5 throughout)\n")
print(f"{'feature set':>36} | {'well':>8} {'tw':>8} {'gap':>7} {'Δvs lin2':>9} {'P(gain)':>8}")
for name, feats in SETS.items():
    rw,_,_ = C.eval_combiner(st, feats, fmw, 0.5, kw)
    rt, sse,_ = C.eval_combiner(st, feats, fm, 0.5, kw)
    pg,_ = C.boot_pgain(sse, lin2_sse, n, groups_arr, n_boot=1500)
    print(f"{name:>36} | {rw:>8.4f} {rt:>8.4f} {rw-rt:>+7.4f} {rt-lin2_tw:>+9.4f} {pg:>8.2f}")
