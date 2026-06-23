"""
Rule out the 'typewell is derived from the group's own horizontal GR' artifact.
If the typewell were just the horizontal GR re-indexed by TVT, it could only have
GR where some horizontal well penetrated that TVT. Test: does each group's
typewell cover TVT *shallower than* every group member's horizontal well (i.e.
formations the laterals never reached)? A vertical reference well does; a
horizontal-derived pseudo-log cannot.
"""
import pandas as pd, numpy as np, pickle
m=pd.read_csv('EXP/exp112/master.csv')
with open('EXP/exp114/profiles.pkl','rb') as f:
    well_prof,grp_prof=pickle.load(f)
members={g:m[m['grp']==g]['case'].tolist() for g in m['grp'].unique()}
RECIP=[(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]
recip_groups=sorted(set([x for p in RECIP for x in p]))

print("group | tw_tvt_min | min(horiz_tvt_min over members) | tw extends above lateral by (ft)")
for g in recip_groups:
    gt,gg=grp_prof[g]
    tw_min=gt.min()
    horiz_mins=[]
    for c in members[g]:
        if c in well_prof:
            wt,_=well_prof[c]; horiz_mins.append(wt.min())
    hmin=min(horiz_mins) if horiz_mins else np.nan
    print(f"  {g:2d} | {tw_min:9.1f} | {hmin:9.1f} | extends_above={hmin-tw_min:8.1f}")
print("\n(positive 'extends_above' => typewell has GR shallower than ANY lateral in the")
print(" group => cannot be a re-indexing of horizontal GR => independent vertical log)")
