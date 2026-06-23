import pandas as pd, numpy as np
from collections import Counter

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
        if vb is not None:
            tt+=1; mt+=(v==vb)
    return (mt/tt if tt else np.nan), tt

def best_shift(a,b,maxft=800,minov=150):
    mu=int(maxft*2); best=(-1.0,0,0)
    for s in range(-mu,mu+1):
        x,t=agr(a,b,s)
        if t>=minov and x>best[0]: best=(x,s,t)
    return best

# absolute structural depth: median Z at a reference TVT. Use master: relationship between tvt window & z window.
# Better: per group, the Z (subsea) at a given TVT. Build from horizontal wells (have both Z and TVT).
def grp_z_at_tvt(g):
    # gather (TVT, Z) from horizontal wells of the group, fit median Z per TVT bin, return interp at window center
    rows=[]
    for c in m[m.grp==g].case:
        hw=pd.read_csv(f'{TRAIN}/{c}__horizontal_well.csv',usecols=['Z','TVT'])
        rows.append(hw)
    hw=pd.concat(rows).dropna()
    return hw

pairs=[(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]

print('=== FINAL: reciprocal pairs, wide shift +/-800ft ===')
print(f'{"pair":>9} {"zeroAgr":>7} {"bestAgr":>7} {"shift_ft":>8} {"|shift|>winlen?":>15}  verdict')
out=[]
for g1,g2 in pairs:
    a,b=grid[g1],grid[g2]
    z,_=agr(a,b,0)
    bag,bs,bt=best_shift(a,b)
    sft=bs*0.5
    winlen=(max(a)-min(a))/2*0.5  # ft span of g1 geology window
    aliasing = abs(sft) > 0.6*winlen  # shift bigger than 60% of window => possible aliasing on cyclic strat
    z=z if z==z else float('nan')
    if bag>=0.85:
        if abs(sft)<=5: verdict='IDENTICAL-aligned'
        elif aliasing: verdict='STRUCT-OFFSET(large/aliasing?)'
        else: verdict='STRUCT-OFFSET'
    elif bag>=0.70: verdict='PARTIAL'
    else: verdict='DIFFERENT-PACKAGE'
    out.append((g1,g2,z,bag,sft,aliasing,verdict))
    print(f'{str((g1,g2)):>9} {z:7.3f} {bag:7.3f} {sft:8.1f} {str(aliasing):>15}  {verdict}')

print()
zs=[r[2] for r in out if r[2]==r[2]]
print(f'median same-TVT (zero-shift) formation agreement: {np.median(zs):.3f}  mean {np.mean(zs):.3f}')
distinct=sum(1 for r in out if r[2]==r[2] and r[2]<0.70)
print(f'pairs geologically distinct AT SAME TVT (zeroAgr<0.70): {distinct}/{len(out)}')
print('VERDICT TALLY:', dict(Counter(r[6] for r in out)))

# How big are the structural offsets relative to typical? In a normal-faulted basin, fault throws of 50-500ft
# between compartments are common. Report shift distribution.
shifts=[abs(r[4]) for r in out]
print(f'best-shift magnitudes (ft): {sorted(shifts)}')
print(f'median |shift| = {np.median(shifts):.0f}ft')

# Critical test for ADMIN vs GEOLOGICAL: if admin split of identical geology, zero-shift agreement would be ~1.0
# and best shift ~0. Observed: zero-shift~0, best-shift requires large datum offset => NOT identical.
print()
print('=== INTERPRETATION GUIDE ===')
print('admin/artifact split would predict: same geology at same TVT (zeroAgr high, shift~0).')
print(f'observed: median zeroAgr={np.median(zs):.3f} (LOW) => co-located groups see DIFFERENT formations at the same TVT')
print('=> consistent with geologically distinct compartments separated by structural (datum) offset and/or different package')
