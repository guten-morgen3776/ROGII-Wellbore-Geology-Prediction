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
    matches=0; tot=0
    for k,va in a.items():
        vb=b.get(k+shift)
        if vb is not None:
            tot+=1
            if va==vb: matches+=1
    return (matches/tot if tot>0 else np.nan), tot

pairs = [(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]

# KEY QUESTION: at the SAME TVT (zero shift), are formations different?
# AND is the difference due to a coherent structural offset (one formation boundary uniformly shifted)
# vs disordered (different stratigraphic package)?
# Test: best shift agreement high AND shift!=0 => coherent structural compartment (DIFFERENT geology at same TVT, but
#   same package offset => this is a fault-bounded compartment, geologically distinct at the well's TVT datum).
# Test: best shift ~0 and high => identical, no compartment distinction (administrative).
# Test: best shift low agreement => different package (strongly distinct geology).

print('=== Same-TVT vs best-shift: what does the typewell SEE differently? ===')
print(f'{"pair":>9} {"zeroAgr":>7} {"bestAgr":>7} {"shift_ft":>8}  interpretation')
results=[]
for g1,g2 in pairs:
    a,b=grid[g1],grid[g2]
    z,_=agreement(a,b,0)
    # search wide
    best=(-1,0,0)
    for s in range(-800,801):
        ag,tot=agreement(a,b,s)
        if tot>=150 and ag>best[0]:
            best=(ag,s,tot)
    z = z if z==z else float('nan')
    bag,bs,bt=best; sft=bs*0.5
    # interpretation
    if bag>=0.85 and abs(sft)<=5:
        interp='IDENTICAL (same TVT same geology -> admin-like)'
    elif bag>=0.85 and abs(sft)>5:
        interp=f'STRUCT-OFFSET compartment (same package, {sft:+.0f}ft datum shift; DIFFERENT geology at same TVT)'
    elif bag>=0.70:
        interp=f'PARTIAL offset ({sft:+.0f}ft)'
    else:
        interp='DIFFERENT PACKAGE (distinct stratigraphy)'
    results.append((g1,g2,z,bag,sft,interp))
    print(f'{str((g1,g2)):>9} {z:7.3f} {bag:7.3f} {sft:8.1f}  {interp}')

print()
# Count how many reciprocal pairs are geologically DISTINCT *at the same TVT* (zeroAgr<0.7)
distinct_same_tvt = sum(1 for r in results if (r[2]==r[2] and r[2]<0.70))
identical_aligned = sum(1 for r in results if 'IDENTICAL' in r[5])
struct_offset = sum(1 for r in results if 'STRUCT-OFFSET' in r[5])
diff_package = sum(1 for r in results if 'DIFFERENT PACKAGE' in r[5])
print(f'Reciprocal pairs distinct AT SAME TVT (zeroAgr<0.70): {distinct_same_tvt}/{len(results)}')
print(f'  of which: STRUCT-OFFSET (same package, shifted datum): {struct_offset}')
print(f'            DIFFERENT PACKAGE (distinct stratigraphy): {diff_package}')
print(f'  IDENTICAL/aligned (admin-like): {identical_aligned}')

# Now: does the typewell actually get USED at the same TVT? The horizontal well's TVT (geological pos) is what the
# typewell GR(TVT) is indexed by. So at a given well's eval TVT, self-group typewell gives one formation/GR, partner
# gives DIFFERENT one (per zeroAgr). That difference is what matters for the GR-match claim.
# Print median zero-shift agreement.
zs=[r[2] for r in results if r[2]==r[2]]
print()
print(f'median zero-shift (same-TVT) formation agreement across reciprocal pairs: {np.median(zs):.3f}')
print(f'mean: {np.mean(zs):.3f}')
