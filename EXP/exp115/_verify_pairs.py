import pandas as pd, numpy as np
import itertools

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
    """fraction of overlapping grid points where formation labels match, shifting b by `shift` grid units (0.5ft each).
       compare a[k] vs b[k+shift]."""
    ka = set(a.keys())
    matches=0; tot=0
    for k,va in a.items():
        kb = k - shift  # we shift b's coords: b at grid k-shift corresponds to a at k means b key = k-shift? define below
        # Define: align a[k] with b[k+shift]. So look up b at key k+shift.
        bk = k + shift
        if bk in b:
            tot+=1
            if va==b[bk]:
                matches+=1
    return (matches/tot if tot>0 else np.nan), tot

def best_shift(a, b, max_shift_ft=80):
    # shift in grid units; 1 unit = 0.5 ft
    max_u = int(max_shift_ft*2)
    best=(-1,0,0)  # agr, shift_u, overlap
    results=[]
    for s in range(-max_u, max_u+1):
        agr, tot = agreement(a,b,s)
        if not np.isnan(agr):
            results.append((s, agr, tot))
            # require reasonable overlap to count
            if tot>=200 and agr>best[0]:
                best=(agr, s, tot)
    return best, results

pairs = [(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]

print('=== Reciprocal pair formation-sequence comparison ===')
print(f'{"pair":>10} {"zeroAgr":>8} {"zeroOv":>7} {"bestAgr":>8} {"bestShift_ft":>12} {"bestOv":>7} {"gain":>6}  verdict')
rows_out=[]
for (g1,g2) in pairs:
    a=grid[g1]; b=grid[g2]
    z_agr, z_tot = agreement(a,b,0)
    (b_agr,b_s,b_tot), res = best_shift(a,b)
    shift_ft = b_s*0.5
    z_agr = z_agr if not np.isnan(z_agr) else float('nan')
    gain = (b_agr - z_agr) if (z_agr==z_agr) else float('nan')
    # verdict
    if b_agr >= 0.85:
        if abs(shift_ft) <= 5:
            verdict='SAME-PACKAGE-aligned'
        else:
            verdict='DATUM-SHIFTED-SAME'
    else:
        verdict='DIFFERENT-PACKAGE'
    rows_out.append((g1,g2,z_agr,z_tot,b_agr,shift_ft,b_tot,verdict))
    print(f'{str((g1,g2)):>10} {z_agr:8.3f} {z_tot:7d} {b_agr:8.3f} {shift_ft:12.1f} {b_tot:7d} {gain:6.3f}  {verdict}')

# Summary tally
print()
from collections import Counter
cnt = Counter(r[7] for r in rows_out)
print('VERDICT TALLY:', dict(cnt))

# Also: list formations present in each group geology window (top labels) to see package identity
def top_formations(g, n=8):
    vals=list(grid[g].values())
    return Counter(vals).most_common(n)

print()
print('=== formation inventory per group in each pair ===')
seen=set()
for (g1,g2) in pairs:
    for g in (g1,g2):
        if g in seen: continue
        seen.add(g)
        fl=top_formations(g)
        a,bk=min(grid[g]),max(grid[g])
        print(f'grp {g:2d} TVT[{a/2:.0f},{bk/2:.0f}]: ' + ', '.join(f'{f}:{c}' for f,c in fl))
