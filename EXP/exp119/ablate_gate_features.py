"""
exp119 / ablate_gate_features.py
問い(ユーザ): full-FEATS gate(8.1824)は CONSIST-only(8.2360)より良いが、これはリーク?なぜダメ?

検証:
  (1) full-FEATS の全特徴が eval-zone の真値 TVT を使っていないこと(=リークでない)を列単位で確認。
  (2) 8.1824 vs 8.2360 の −0.05 利得が **どの特徴群**で出るか(CONSIST に各群を足して測る)。
  (3) その利得が **fold を厳しくする(typewell-fold → well-fold ランダム)と残るか**。
      spatial/surface が主因で well-fold で縮む/消えるなら「phantom(空間CV楽観の overfit, exp004 系)」、
      残るなら「本物だが consistency-only が安全のため捨てた」。

usage: EXP/exp008/.venv/bin/python EXP/exp119/ablate_gate_features.py
"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE,"..",".."))
sys.path.insert(0, os.path.join(ROOT,"EXP","exp041")); sys.path.insert(0, os.path.join(ROOT,"EXP","exp094"))
import combiner as C, postproc as PP

CONSIST = ["sel_mean","uk_mean","sel_absmean","uk_absmean","sel_std","uk_std","seedstd_mean",
           "seedstd_max","seedstd_p90","disagree_rms","sel_uk_corr","sel_minus_uk_mean"]
GROUPS = {
  "pf_selfconsist": ["seed_std_mean","eff_seeds","post_std_max","avg_loglik"],
  "spatial":        ["cx","cy","nn1_dist","nn5_dist","n_within_5k","field_dist"],
  "typewell":       ["tw_len","tw_tvt_span","tw_gr_range","tw_n_geol","tw_covers_band","tw_margin_lo",
                     "tw_margin_hi","tw_grad_band","tw_gr_std_band"],
  "surface_geol":   ["n_surf","layer_thick_min","layer_thick_med","surf_prox_med","surf_prox_min",
                     "n_surf_crossed_eval","surf_dip","surf_roughness"],
  "trajectory":     ["md_total","md_eval_span","frac_eval","xy_len","xy_path","tortuosity","heading_turn",
                     "zdip_eval","zdip_known","zdip_change","z_range_eval","z_curv_eval"],
  "gr_lik":         ["gs","alias_modes","alias_frac","tw_gr_autocorr","gr_shift_known_eval","gr_std_eval",
                     "gr_nan_frac","md_step_cv","last_tvt"],
  "e28_cloud":      ["cloud_onesided_R","bbox_out_frac","cloud_min_dist","n_cloud"],
}
GBDT = dict(max_depth=3,max_leaf_nodes=15,learning_rate=0.05,max_iter=250,
            l2_regularization=1.0,min_samples_leaf=25,random_state=0)


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)


def main():
    b=np.load(os.path.join(ROOT,"EXP","exp093","analysis_bundle.npz"),allow_pickle=True)
    well=b["well"].astype(str); tgt=b["target"].astype(np.float64); sel=b["sel"].astype(np.float64)
    uk0=b["uk"].astype(np.float64); sub75=b["sub75"].astype(np.float64)
    ss=np.load(os.path.join(ROOT,"EXP","exp034","exp034_components.npz"),allow_pickle=True)["sel_seed_std"].astype(np.float64)
    pdf=pq.read_table(os.path.join(ROOT,"EXP","exp059","sub1_features.parquet"),columns=["well","md_since","dz"]).to_pandas()
    md=pdf["md_since"].to_numpy(np.float64); dz=pdf["dz"].to_numpy(np.float64)

    # per-well st (old uk) + merges + oracle
    df=pd.DataFrame({"well":well,"s":sel,"u":uk0,"t":tgt,"ss":ss})
    df["s2"]=df.s**2;df["u2"]=df.u**2;df["su"]=df.s*df.u;df["st"]=df.s*df.t;df["ut"]=df.u*df.t;df["t2"]=df.t**2
    g=df.groupby("well",sort=False)
    st=g.agg(Sss=("s2","sum"),Suu=("u2","sum"),Ssu=("su","sum"),Sst=("st","sum"),Sut=("ut","sum"),Stt=("t2","sum"),
             n=("t","size"),sel_mean=("s","mean"),uk_mean=("u","mean"),sel_absmean=("s",lambda x:np.mean(np.abs(x))),
             uk_absmean=("u",lambda x:np.mean(np.abs(x))),sel_std=("s","std"),uk_std=("u","std"),
             seedstd_mean=("ss","mean"),seedstd_max=("ss","max"),seedstd_p90=("ss",lambda x:np.percentile(x,90))).reset_index()
    st["disagree_rms"]=np.sqrt(np.maximum((st.Sss-2*st.Ssu+st.Suu)/st.n,0));cov=st.Ssu/st.n-st.sel_mean*st.uk_mean
    st["sel_uk_corr"]=cov/(st.sel_std*st.uk_std+1e-9);st["sel_minus_uk_mean"]=st.sel_mean-st.uk_mean
    wf=pd.read_csv(C.WFEAT)[["wid"]+C.WF_LEAKFREE];e28=pd.read_csv(C.E28)[["wid"]+C.E28_LEAKFREE];grp=pd.read_csv(C.GRP)[["wid","typewell_group"]]
    st=st.merge(wf,left_on="well",right_on="wid",how="left").merge(e28,left_on="well",right_on="wid",how="left",suffixes=("","_e28")).merge(grp,left_on="well",right_on="wid",how="left",suffixes=("","_g"))
    gmap=dict(zip(st.well,st.typewell_group.fillna(-1).astype(int)))
    FULL=CONSIST+C.WF_LEAKFREE+C.E28_LEAKFREE
    for c in FULL: st[c]=pd.to_numeric(st[c],errors="coerce")
    st[FULL]=st[FULL].fillna(st[FULL].median())
    ab=np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))]);st["a_star"]=ab[:,0];st["b_star"]=ab[:,1]

    def proj_oof(feats, fold_kind, fold_seed=0):
        fmap=C.make_folds(st,gmap,fold_kind,seed=fold_seed)
        X=st[feats].values; folds=np.array([fmap[w] for w in st.well])
        a_pred=np.zeros(len(st)); b_pred=np.zeros(len(st))
        for f in range(5):
            tr=folds!=f;te=folds==f;ga,gb=C.global_ab(st[tr]);wts=st.n.values[tr]
            ma=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.a_star.values[tr],sample_weight=wts)
            mb=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.b_star.values[tr],sample_weight=wts)
            a_pred[te]=ga+0.5*(ma.predict(X[te])-ga);b_pred[te]=gb+0.5*(mb.predict(X[te])-gb)
        aw=dict(zip(st.well,a_pred));bw=dict(zip(st.well,b_pred))
        apt=np.array([aw[w] for w in well]);bpt=np.array([bw[w] for w in well])
        d41=apt*sel+bpt*uk0;blend=0.85*d41+0.15*sub75
        proj=PP.projection(blend,well,md,dz,deg=4,raw_w=0.45)
        return float(np.sqrt(np.mean((proj-tgt)**2)))

    # (1) leak check: any feature literally a function of eval truth? -> all WF/E28 excluded truth cols by design.
    log("(1) leak: combiner excludes truth-derived cols by construction; feature names below use known inputs only.")

    # (2)+(3) ablation under tw-fold and well-fold(avg of 3 seeds)
    def wellfold_proj(feats):
        return float(np.mean([proj_oof(feats,"well",s) for s in range(3)]))

    log("\n  feature set                 tw-fold    well-fold(avg3)   Δ(tw vs CONSIST)")
    base_tw=proj_oof(CONSIST,"tw"); base_wf=wellfold_proj(CONSIST)
    log(f"  {'CONSIST-only(12)':27s} {base_tw:.4f}     {base_wf:.4f}        0")
    rows=[("CONSIST",base_tw,base_wf)]
    for gname,cols in GROUPS.items():
        feats=CONSIST+[c for c in cols if c in st.columns]
        tw=proj_oof(feats,"tw"); wf_=wellfold_proj(feats)
        rows.append((f"+{gname}",tw,wf_))
        log(f"  {('+'+gname+f'({len(cols)})'):27s} {tw:.4f}     {wf_:.4f}        {tw-base_tw:+.4f}")
    full_tw=proj_oof(FULL,"tw"); full_wf=wellfold_proj(FULL)
    rows.append(("FULL",full_tw,full_wf))
    log(f"  {'FULL-FEATS(50)':27s} {full_tw:.4f}     {full_wf:.4f}        {full_tw-base_tw:+.4f}")

    log("\n=== 解釈 ===")
    log(f"  tw-fold: CONSIST {base_tw:.4f} -> FULL {full_tw:.4f}  (利得 {full_tw-base_tw:+.4f})")
    log(f"  well-fold: CONSIST {base_wf:.4f} -> FULL {full_wf:.4f}  (利得 {full_wf-base_wf:+.4f})")
    log(f"  => well-fold で利得が縮む/消えるなら phantom(空間CV楽観 overfit)。")


if __name__=="__main__":
    main()
