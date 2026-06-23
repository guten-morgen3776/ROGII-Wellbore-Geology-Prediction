import pandas as pd, numpy as np
from collections import Counter

TRAIN='input/train'
m = pd.read_csv('EXP/exp112/master.csv')

def build_grp_grid(g):
    rows=[]
    for c in m[m['grp']==g]['case']:
        df = pd.read_csv(f'{TRAIN}/{c}__typewell.csv', usecols=['TVT','GR','Geology'])
        df['k']=(df['TVT']*2).round().astype(int)
        rows.append(df)
    allr = pd.concat(rows, ignore_index=True)
    merged = allr.drop_duplicates('k').sort_values('k')
    geo = merged.dropna(subset=['Geology'])
    return dict(zip(geo['k'].values, geo['Geology'].values))

groups = sorted(m['grp'].unique())
grid = {g: build_grp_grid(g) for g in groups}

def agreement(a, b, shift):
    # align a[k] with b[k+shift]
    matches=0; tot=0
    for k,va in a.items():
        bk = k + shift
        vb = b.get(bk)
        if vb is not None:
            tot+=1
            if va==vb: matches+=1
    return (matches/tot if tot>0 else np.nan), tot

def best_shift(a, b, max_shift_ft=400, min_overlap=150):
    max_u = int(max_shift_ft*2)
    best=(-1.0,0,0)
    for s in range(-max_u, max_u+1):
        agr, tot = agreement(a,b,s)
        if tot>=min_overlap and agr>best[0]:
            best=(agr, s, tot)
    return best

# structural depth offset per group: median z at a given TVT? Use master z_mid vs tvt_mid relationship.
# Simpler: each group's geology window center TVT
def win_center(g):
    ks=list(grid[g].keys()); return (min(ks)+max(ks))/2/2.0

pairs = [(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]

print('=== Reciprocal pairs: wide-shift formation comparison (search +/-400ft) ===')
print(f'{"pair":>9} {"dTVTwin":>8} {"zeroAgr":>7} {"zeroOv":>6} {"bestAgr":>7} {"shift_ft":>8} {"bestOv":>6}  verdict')
out=[]
for (g1,g2) in pairs:
    a,b=grid[g1],grid[g2]
    dwin = win_center(g2)-win_center(g1)
    z_agr,z_tot = agreement(a,b,0)
    b_agr,b_s,b_tot = best_shift(a,b)
    sft=b_s*0.5
    z_agr = z_agr if z_agr==z_agr else -1
    if b_agr>=0.85:
        verdict = 'SAME-ALIGNED' if abs(sft)<=5 else 'DATUM-SHIFTED-SAME'
    elif b_agr>=0.70:
        verdict='PARTIAL'
    else:
        verdict='DIFFERENT-PACKAGE'
    out.append((g1,g2,dwin,z_agr,z_tot,b_agr,sft,b_tot,verdict))
    print(f'{str((g1,g2)):>9} {dwin:8.0f} {z_agr:7.3f} {z_tot:6d} {b_agr:7.3f} {sft:8.1f} {b_tot:6d}  {verdict}')

print()
print('VERDICT TALLY:', dict(Counter(r[8] for r in out)))

# Sanity baseline: random non-adjacent group pairs - what's typical best-shift agreement?
print()
print('=== baseline: agreement for ALL group pairs (members>=8) best-shift ===')
big = [g for g in groups if (m.grp==g).sum()>=8]
import itertools
agrs=[]
for g1,g2 in itertools.combinations(big,2):
    ba,bs,bt = best_shift(grid[g1],grid[g2])
    if bt>=150:
        agrs.append((ba,g1,g2,bs*0.5))
agrs.sort(reverse=True)
arr=np.array([a[0] for a in agrs])
print(f'n pairs {len(arr)}, best-shift agreement: mean {arr.mean():.3f} median {np.median(arr):.3f} p90 {np.percentile(arr,90):.3f} max {arr.max():.3f} min {arr.min():.3f}')
print('top 8 most-similar group pairs (best-shift):')
for a in agrs[:8]:
    print(f'  pair {a[1]:2d},{a[2]:2d} agr {a[0]:.3f} shift {a[3]:.1f}ft')
print('these wells co-located reciprocal pairs are subset; how do they rank?')
recip=set(frozenset(p) for p in pairs)
ranks=[i for i,a in enumerate(agrs) if frozenset((a[1],a[2])) in recip]
print('reciprocal pair ranks among all pairs (0=most similar):', ranks)
print('total pairs:', len(agrs))
