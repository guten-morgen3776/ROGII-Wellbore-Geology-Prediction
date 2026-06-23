import pandas as pd, numpy as np
import itertools
from collections import Counter
from scipy.spatial import cKDTree

TRAIN='input/train'
m = pd.read_csv('EXP/exp112/master.csv')

def build_grp_grid(g):
    rows=[pd.read_csv(f'{TRAIN}/{c}__typewell.csv',usecols=['TVT','GR','Geology']) for c in m[m.grp==g].case]
    a=pd.concat(rows); a['k']=(a.TVT*2).round().astype(int); a=a.drop_duplicates('k').sort_values('k').dropna(subset=['Geology'])
    return dict(zip(a.k,a.Geology))

groups=sorted(m.grp.unique())
grid={g:build_grp_grid(g) for g in groups}

def agr(a,b,s):
    mt=tt=0
    for k,v in a.items():
        vb=b.get(k+s)
        if vb is not None: tt+=1; mt+=(v==vb)
    return (mt/tt if tt else np.nan), tt

def formation_tops(grid_g):
    tops={}
    for k,v in sorted(grid_g.items()):
        if v not in tops: tops[v]=k/2.0
    return tops

def coherent_offset(g1,g2):
    t1=formation_tops(grid[g1]); t2=formation_tops(grid[g2])
    # use the 6 major shared formations
    major=['ANCC','ASTNU','ASTNL','EGFDU','EGFDL','BUDA']
    offs=[t2[f]-t1[f] for f in major if f in t1 and f in t2]
    if len(offs)<4: return None
    offs=np.array(offs)
    return offs.mean(), offs.std(), len(offs)

# --- Build spatial adjacency among groups by well midpoints ---
# group centroid
cent=m.groupby('grp')[['x_mid','y_mid']].mean()
big=[g for g in groups if (m.grp==g).sum()>=5]  # restrict to groups with enough wells & geology
cg=cent.loc[big]
tree=cKDTree(cg[['x_mid','y_mid']].values)
# nearest 4 other groups for each group
adj=set()
for i,g in enumerate(big):
    d,idx=tree.query(cg.loc[g].values, k=5)
    for j in idx[1:]:
        adj.add(frozenset((g,big[j])))
adj=[tuple(sorted(p)) for p in adj]

print(f'=== Spatially-adjacent group pairs (nearest-4 centroid graph): {len(adj)} pairs ===')
print(f'{"pair":>9} {"zeroAgr":>7} {"cohOff_ft":>9} {"cohStd":>7} {"class"}')
classes=Counter()
zero_agrs=[]
for g1,g2 in sorted(adj):
    z,_=agr(grid[g1],grid[g2],0)
    co=coherent_offset(g1,g2)
    z = z if z==z else float('nan')
    zero_agrs.append(z)
    if co is None:
        cls='no-shared'; off=std=np.nan
    else:
        off,std,n=co
        ratio=std/(abs(off)+1e-9)
        if abs(off)<=10: cls='SAME-COMPARTMENT'
        elif ratio<=0.20: cls='COHERENT-STRUCT-OFFSET'
        else: cls='INCOHERENT/diff-package'
    classes[cls]+=1
    print(f'{str((g1,g2)):>9} {z:7.3f} {off:9.1f} {std:7.1f}  {cls}')

print()
print('CLASS TALLY (adjacent pairs):', dict(classes))
za=[z for z in zero_agrs if z==z]
print(f'median same-TVT agreement among adjacent pairs: {np.median(za):.3f} mean {np.mean(za):.3f}')
n_distinct=sum(1 for z in za if z<0.70)
print(f'adjacent pairs distinct at same TVT (zeroAgr<0.70): {n_distinct}/{len(za)} = {n_distinct/len(za)*100:.0f}%')

# Among coherent-offset pairs, what is the offset magnitude distribution? (fault throws)
print()
offs=[]
for g1,g2 in sorted(adj):
    co=coherent_offset(g1,g2)
    if co and co[1]/(abs(co[0])+1e-9)<=0.20 and abs(co[0])>10:
        offs.append(abs(co[0]))
if offs:
    print(f'coherent structural offsets among adjacent pairs (ft): n={len(offs)} median {np.median(offs):.0f} range[{min(offs):.0f},{max(offs):.0f}]')
