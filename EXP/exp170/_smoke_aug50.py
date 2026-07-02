import json, os, sys, time, numpy as np, pandas as pd
ROOT=os.getcwd()
nb=json.load(open('EXP/exp170/submission_aug50_nb.ipynb'))
codes=[ ''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
ns={'__name__':'__smoke__'}
t0=time.time()
for i,src in enumerate(codes):
    print(f"\n===== exec code cell {i} ({len(src)} chars) =====",flush=True)
    try:
        exec(compile(src,f'<cell{i}>','exec'), ns)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"CELL {i} FAILED: {e!r}"); sys.exit(1)
print(f"\nALL CELLS OK ({time.time()-t0:.0f}s)")
# verify submission
sub=pd.read_csv('submission.csv'); samp=pd.read_csv('input/sample_submission.csv')
print("submission rows",len(sub),"sample rows",len(samp))
assert len(sub)==len(samp), "row count mismatch"
assert set(sub['id'])==set(samp['id']), "id set mismatch"
assert sub['tvt'].notna().all() and np.isfinite(sub['tvt']).all(), "NaN/inf"
print("id set match:",set(sub['id'])==set(samp['id']))
print("tvt range [%.1f, %.1f] mean %.1f"%(sub['tvt'].min(),sub['tvt'].max(),sub['tvt'].mean()))
os.rename('submission.csv','EXP/exp170/smoke_submission_aug50.csv')
print("saved EXP/exp170/smoke_submission_aug50.csv")
