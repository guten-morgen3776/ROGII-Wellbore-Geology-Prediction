import pandas as pd, numpy as np
import os, itertools

TRAIN='input/train'
m = pd.read_csv('EXP/exp112/master.csv')

# ---- build merged per-group geology profile: TVT(0.5ft grid) -> formation label ----
def build_grp_geo(g):
    rows=[]
    for c in m[m['grp']==g]['case']:
        df = pd.read_csv(f'{TRAIN}/{c}__typewell.csv', usecols=['TVT','GR','Geology'])
        df['TVT_r']=df['TVT'].round(2)
        rows.append(df)
    allr = pd.concat(rows, ignore_index=True)
    merged = allr.drop_duplicates('TVT_r').sort_values('TVT_r').reset_index(drop=True)
    return merged

groups = sorted(m['grp'].unique())
grp_geo = {}
for g in groups:
    mg = build_grp_geo(g)
    geo = mg.dropna(subset=['Geology'])
    # map TVT_r -> formation
    grp_geo[g] = dict(zip(geo['TVT_r'].values, geo['Geology'].values))

# integer key on half-ft grid to avoid float issues: key = round(TVT*2)
def to_grid(d):
    return {int(round(k*2)): v for k,v in d.items()}
grp_grid = {g: to_grid(d) for g,d in grp_geo.items()}

def geo_span(g):
    ks = sorted(grp_grid[g].keys())
    return ks[0], ks[-1], len(ks)

print('=== per-group geology coverage (grid keys = TVT*2) ===')
for g in groups:
    a,b,n = geo_span(g)
    print(f'grp {g:2d}: gridTVT[{a},{b}] = TVT[{a/2:.1f},{b/2:.1f}] nlabels {n} members {(m.grp==g).sum()}')
