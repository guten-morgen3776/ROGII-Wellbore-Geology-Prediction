import pandas as pd, numpy as np

TRAIN='input/train'
m = pd.read_csv('EXP/exp112/master.csv')

def build_grp_grid(g):
    rows=[pd.read_csv(f'{TRAIN}/{c}__typewell.csv',usecols=['TVT','GR','Geology']) for c in m[m.grp==g].case]
    a=pd.concat(rows); a['k']=(a.TVT*2).round().astype(int); a=a.drop_duplicates('k').sort_values('k').dropna(subset=['Geology'])
    return dict(zip(a.k,a.Geology))

def formation_tops(grid_g):
    # for each formation, the min TVT (top) where it appears -> gives boundary positions
    tops={}
    for k,v in sorted(grid_g.items()):
        if v not in tops: tops[v]=k/2.0  # ft
    return tops

groups=sorted(m.grp.unique())
grid={g:build_grp_grid(g) for g in groups}

# For a candidate pair, list each formation's TOP TVT in both groups, and the per-formation offset.
# If structural offset is real & coherent, all shared formations have ~same offset (low std).
def analyze(g1,g2,label):
    t1=formation_tops(grid[g1]); t2=formation_tops(grid[g2])
    shared=[f for f in t1 if f in t2]
    print(f'--- {label}: pair {g1},{g2}; shared formations {len(shared)} ---')
    offs=[]
    for f in sorted(shared, key=lambda x:t1[x]):
        off=t2[f]-t1[f]
        offs.append(off)
        print(f'  {f:24s} top g{g1}={t1[f]:8.1f}  top g{g2}={t2[f]:8.1f}  offset={off:+7.1f}ft')
    if offs:
        offs=np.array(offs)
        print(f'  >> offsets: mean {offs.mean():+.1f}ft  median {np.median(offs):+.1f}ft  std {offs.std():.1f}ft  range[{offs.min():+.0f},{offs.max():+.0f}]')
        print(f'  >> COHERENT structural offset? std/|mean|={offs.std()/(abs(offs.mean())+1e-9):.2f} (low=coherent fault throw, high=incoherent)')
    print()

for (g1,g2,lab) in [(3,13,'large-shift'),(9,26,'large-shift'),(13,16,'large-shift'),
                    (3,6,'mod-shift'),(14,37,'mod-shift'),(0,30,'small-shift'),
                    (11,14,'identical'),(28,36,'diff-package'),(1,7,'large/partial')]:
    analyze(g1,g2,lab)
