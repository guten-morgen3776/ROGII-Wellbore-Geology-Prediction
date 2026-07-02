# CV-faithfulness: NB-inline test computation of new features vs train parquet (same 3 overlap wells)
import json, os, numpy as np, pandas as pd
ROOT=os.getcwd()
nb=json.load(open('EXP/exp170/submission_aug50_nb.ipynb'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
ns={'__name__':'__faith__'}
# exec ENV(0), engine(3), UK(4) only  [cells: 0 env,1 buildwell,2 e70,3 engine,4 uk,5 cfg,6 train,7 test,8 pred]
for idx in [0,3,4]:
    exec(compile(codes[idx],f'<c{idx}>','exec'), ns)
g=ns
TEST_DIR=g['TEST_DIR']; load_well=g['load_well']; prep_well=g['prep_well']
run_store=g['run_store']; combine=g['combine']; build_setup=g['build_setup']
build_reference=g['build_reference']; build_group_profiles=g['build_group_profiles']
uk_eval=g['uk_eval']; N_SEEDS=g['N_SEEDS']; SPREAD=g['SPREAD']; SCALE=g['SCALE']
import glob
REF,CLOUD=build_reference(sorted(glob.glob(os.path.join(g['TRAIN_DIR'],'*__horizontal_well.csv'))))
GPROF=build_group_profiles(sorted(glob.glob(os.path.join(g['TRAIN_DIR'],'*__horizontal_well.csv'))))
wells=[os.path.basename(p).split('__')[0] for p in sorted(glob.glob(os.path.join(TEST_DIR,'*__horizontal_well.csv')))]
rows=[]
for wid in wells:
    hw,tw=load_well(wid,TEST_DIR); S=prep_well(hw,tw)
    ev=S['ev_index']; last=float(S['last_tvt'])
    pb,lb=run_store(S,'base',n_seeds=N_SEEDS,init_spread=SPREAD); seedstd=pb.std(axis=0)
    bs=build_setup(hw); pc,lc=run_store(S,'combined',n_seeds=N_SEEDS,init_spread=SPREAD,build=bs)
    pfc=combine(pc,lc,SCALE)-last
    u=uk_eval(hw,tw,wid,ev,REF,CLOUD,GPROF); ukd=(np.asarray(u,float)-last) if u is not None else np.full(len(ev),np.nan)
    for k,r in enumerate(ev):
        rows.append({'id':f'{wid}_{int(r)}','uk117_d':ukd[k],'pf_combined_d':pfc[k],'pf_seedstd':seedstd[k]})
nb_df=pd.DataFrame(rows).set_index('id')
# train parquet values for these wells
tp=pd.read_parquet('EXP/exp170/exp170_train_aug50.parquet',columns=['id','uk117_d','pf_combined_d','pf_seedstd']).set_index('id')
common=nb_df.index.intersection(tp.index)
print(f"overlap ids: {len(common)} / nb {len(nb_df)}")
for c in ['uk117_d','pf_combined_d','pf_seedstd']:
    a=nb_df.loc[common,c].to_numpy(float); b=tp.loc[common,c].to_numpy(float)
    m=np.isfinite(a)&np.isfinite(b)
    md=np.max(np.abs(a[m]-b[m])); rmse=np.sqrt(np.mean((a[m]-b[m])**2)); cc=np.corrcoef(a[m],b[m])[0,1]
    print(f"  {c:14} max|Δ|={md:8.4f}  rmse={rmse:8.4f}  corr={cc:.4f}  (n={m.sum()})")
