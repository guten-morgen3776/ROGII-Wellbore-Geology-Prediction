"""
exp119 / remeasure_cleancv.py
ゲートブレンド系統の honest CV を **リーク特徴(well_features の surface/geology 群)を除いて**再計測する。

リーク特定(extract_features.py 精読 + exp116 恒等式 + ablation で確定):
  - well_features.csv の surface 群 = hw[FORMS][ev](eval-zone の地層トップ)から算出。
    FORMS は exp116 で TVT+Z=EGFDL+C(eval std 0.005)= 実質 eval-zone TVT。test に FORMS 列は存在しない。
    → 7-8 特徴(n_surf, layer_thick_min/med, surf_prox_med/min, n_surf_crossed_eval, surf_dip, surf_roughness)は
      eval TVT を符号化したリーク。ablation で +surface 群のみ −0.23(well-fold でも残存=リーク署名)。
  - 他の WF(geometry/spatial/typewell/GR/aliasing)+ E28(cloud)+ CONSIST は test 算出可=クリーン。
  - tvt_* 真値列は combiner が元から除外。

系統と汚染:
  - exp034 lin2: gate 無し・WF 無し → クリーン(8.6175)。
  - exp041 combiner.py(解析, full-FEATS): surface 含む=汚染。**deployed predict_gated.py=CONSIST-only=クリーン**(cv_lb 8.396)。
  - exp059/exp075(blend)/exp093/exp094 の honest CV: bundle d41(full-FEATS=汚染)で算出 → **汚染**。
    だが**提出 NB は CONSIST-only gate**(predict_gated)=クリーン → LB は汚染でない。
  - sub_1(HGB arm): FormationPlaneKNN/DenseANCC は self 除外で近傍補間(自井 eval FORMS 不使用)=クリーン。

本スクリプト: d41 を {full-FEATS=汚染, full−surface, CONSIST-only=deployed} の 3 gate で再構成し、
  exp059(0.9), exp075(0.85) blend, exp094(+projection)へ伝播。汚染↔クリーンを並べる。
検算: full-FEATS が 8.349/8.2582/8.1824 を、CONSIST-only d41 が cv_lb の exp041=8.396 を再現。

usage: EXP/exp008/.venv/bin/python EXP/exp119/remeasure_cleancv.py
"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,"..",".."))
sys.path.insert(0,os.path.join(ROOT,"EXP","exp041")); sys.path.insert(0,os.path.join(ROOT,"EXP","exp094"))
import combiner as C, postproc as PP

CONSIST=["sel_mean","uk_mean","sel_absmean","uk_absmean","sel_std","uk_std","seedstd_mean",
         "seedstd_max","seedstd_p90","disagree_rms","sel_uk_corr","sel_minus_uk_mean"]
SURF_LEAK=["n_surf","layer_thick_min","layer_thick_med","surf_prox_med","surf_prox_min",
           "n_surf_crossed_eval","surf_dip","surf_roughness"]
GBDT=dict(max_depth=3,max_leaf_nodes=15,learning_rate=0.05,max_iter=250,
          l2_regularization=1.0,min_samples_leaf=25,random_state=0)


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)


def main():
    b=np.load(os.path.join(ROOT,"EXP","exp093","analysis_bundle.npz"),allow_pickle=True)
    well=b["well"].astype(str); tgt=b["target"].astype(np.float64); sel=b["sel"].astype(np.float64)
    uk=b["uk"].astype(np.float64); sub75=b["sub75"].astype(np.float64); sub59=b["sub59"].astype(np.float64)
    d41_bundle=b["d41"].astype(np.float64)
    ss=np.load(os.path.join(ROOT,"EXP","exp034","exp034_components.npz"),allow_pickle=True)["sel_seed_std"].astype(np.float64)
    pdf=pq.read_table(os.path.join(ROOT,"EXP","exp059","sub1_features.parquet"),columns=["well","md_since","dz"]).to_pandas()
    md=pdf["md_since"].to_numpy(np.float64); dz=pdf["dz"].to_numpy(np.float64)

    def pooled(d): return float(np.sqrt(np.mean((d-tgt)**2)))
    log(f"flat={pooled(np.zeros_like(tgt)):.4f} (15.9099)  bundle d41(full-FEATS)={pooled(d41_bundle):.4f} (8.3492)")
    log(f"sub75 pooled={pooled(sub75):.4f}  sub59 pooled={pooled(sub59):.4f}")

    # per-well st + merges + oracle (uk = original)
    df=pd.DataFrame({"well":well,"s":sel,"u":uk,"t":tgt,"ss":ss})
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
    ALL=CONSIST+C.WF_LEAKFREE+C.E28_LEAKFREE
    for c in ALL: st[c]=pd.to_numeric(st[c],errors="coerce")
    st[ALL]=st[ALL].fillna(st[ALL].median())
    ab=np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))]);st["a_star"]=ab[:,0];st["b_star"]=ab[:,1]
    fmap=C.make_folds(st,gmap,"tw")

    def d41_of(feats):
        X=st[feats].values; folds=np.array([fmap[w] for w in st.well]); a_pred=np.zeros(len(st)); b_pred=np.zeros(len(st))
        for f in range(5):
            tr=folds!=f;te=folds==f;ga,gb=C.global_ab(st[tr]);wts=st.n.values[tr]
            ma=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.a_star.values[tr],sample_weight=wts)
            mb=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.b_star.values[tr],sample_weight=wts)
            a_pred[te]=ga+0.5*(ma.predict(X[te])-ga);b_pred[te]=gb+0.5*(mb.predict(X[te])-gb)
        aw=dict(zip(st.well,a_pred));bw=dict(zip(st.well,b_pred))
        apt=np.array([aw[w] for w in well]);bpt=np.array([bw[w] for w in well])
        return apt*sel+bpt*uk

    FULL=CONSIST+C.WF_LEAKFREE+C.E28_LEAKFREE
    FULL_NOSURF=[c for c in FULL if c not in SURF_LEAK]
    variants={"full-FEATS (汚染/published)":FULL, "full−surface (leak除去)":FULL_NOSURF,
              "CONSIST-only (deployed/clean)":CONSIST}

    log("\n  gate variant                      | d41    | exp059 blend(.9) | exp075 blend(.85) | exp094 +proj")
    res={}
    for name,feats in variants.items():
        d41=d41_of(feats)
        e059=0.9*d41+0.1*sub59
        e075=0.85*d41+0.15*sub75
        e094=PP.projection(e075, well, md, dz, deg=4, raw_w=0.45)
        res[name]=(pooled(d41),pooled(e059),pooled(e075),pooled(e094))
        log(f"  {name:33s} | {pooled(d41):.4f} | {pooled(e059):.10f} | {pooled(e075):.10f} | {pooled(e094):.4f}")

    # cross-checks
    fp=res["full-FEATS (汚染/published)"]
    log(f"\n  [check] full-FEATS d41={fp[0]:.4f}(8.3492) exp075={fp[2]:.4f}(8.2582) exp094={fp[3]:.4f}(8.1824)")
    cp=res["CONSIST-only (deployed/clean)"]
    log(f"  [check] CONSIST-only d41={cp[0]:.4f} (cv_lb_scores exp041=8.396?)")

    # summary table: leak benefit
    log("\n=== リーク影響(published 汚染 → CONSIST-only clean)===")
    names=["d41(exp041)","exp059 blend","exp075 blend","exp094 blend+proj"]
    pub=["8.349(8.396*)","8.305","8.2582","8.1824"]
    for i,nm in enumerate(names):
        f=res["full-FEATS (汚染/published)"][i]; ns=res["full−surface (leak除去)"][i]; co=res["CONSIST-only (deployed/clean)"][i]
        log(f"  {nm:20s}: full-FEATS={f:.4f}  full−surf={ns:.4f}  CONSIST-only={co:.4f}  "
            f"(leak benefit ≈ {co-f:+.4f})")
    log("\n  注: 提出NB は全て CONSIST-only gate=クリーン → LB(exp059 8.729/exp075 8.640/exp094 8.545)は汚染でない。")
    log("      汚染は **報告された honest CV 数値のみ**(full-FEATS d41 を解析に使ったため)。")


if __name__=="__main__":
    main()
