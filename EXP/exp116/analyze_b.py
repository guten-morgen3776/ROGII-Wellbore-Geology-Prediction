import numpy as np
import pandas as pd

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp116/well_features.csv')
n = len(df)
print("N wells:", n)

az = df['azimuth'].values  # degrees, 0=North, clockwise (east-positive)
b = df['b_full'].values

# ---------- 1. corr(azimuth, b_full) ----------
# linear (azimuth as raw degrees)
corr_az_b_lin = np.corrcoef(az, b)[0, 1]
az_rad = np.deg2rad(az)
corr_sin = np.corrcoef(np.sin(az_rad), b)[0, 1]
corr_cos = np.corrcoef(np.cos(az_rad), b)[0, 1]
print("\n=== 1. corr(azimuth, b_full) ===")
print("corr raw-degrees:", round(corr_az_b_lin, 4))
print("corr sin(az):    ", round(corr_sin, 4))
print("corr cos(az):    ", round(corr_cos, 4))

# does b sign correspond to the azimuth bimodality (drilling direction)?
# Azimuth bimodality: two opposing directions ~180 apart.
print("\nazimuth distribution:")
print("  az min/max:", round(az.min(),1), round(az.max(),1))
# fold azimuth to [0,360); cluster into two opposing modes
# Use mean azimuth direction via vector sum to find dominant axis
mean_vec_x = np.mean(np.sin(az_rad)); mean_vec_y = np.mean(np.cos(az_rad))
print("  resultant len (axial coherence):", round(np.hypot(mean_vec_x, mean_vec_y),3))
# axial: double the angle to detect bimodal opposing axis
az2 = 2*az_rad
axis_x = np.mean(np.sin(az2)); axis_y = np.mean(np.cos(az2))
axis_ang = np.rad2deg(np.arctan2(axis_x, axis_y))/2 % 180
print("  dominant drilling axis (deg, 0-180):", round(axis_ang,1), " axial coherence:", round(np.hypot(axis_x,axis_y),3))

# classify each well as forward (along axis) vs backward (axis+180)
# project azimuth onto axis direction
axis_rad = np.deg2rad(axis_ang)
proj = np.cos(az_rad - axis_rad)  # +1 if along axis, -1 if opposite
along = proj >= 0
print("  wells along axis:", along.sum(), " opposite:", (~along).sum())
# cross-tab b sign vs drilling direction (along vs opposite)
bpos = b > 0
import pandas as pd2
ct = pd.crosstab(pd.Series(np.where(along,'along','opp'), name='dir'),
                 pd.Series(np.where(bpos,'b>0','b<0'), name='bsign'))
print("\n  crosstab drilling-direction (axis) vs b-sign:")
print(ct)
# agreement: does b-sign track drilling direction?
agree = (along == bpos)
print("  frac where (along axis)==(b>0):", round(agree.mean(),3))
agree2 = (along == (~bpos))
print("  frac where (along axis)==(b<0):", round(agree2.mean(),3))
match_axis = max(agree.mean(), agree2.mean())
print("  best b-sign~drilling-direction match (axis):", round(match_axis,3))

# ---------- 2. within-group both signs ----------
print("\n=== 2. within-group b signs ===")
grp_both = []
for g, sub in df.groupby('grp'):
    has_pos = (sub['b_full'] > 0).any()
    has_neg = (sub['b_full'] < 0).any()
    grp_both.append((g, len(sub), has_pos, has_neg, has_pos and has_neg))
gb = pd.DataFrame(grp_both, columns=['grp','n','has_pos','has_neg','both'])
frac_groups_both = gb['both'].mean()
print("n groups:", len(gb))
print("frac_groups_both_signs:", round(frac_groups_both,4))
# restrict to groups with n>=2 (single-well groups trivially one-sign)
gb_multi = gb[gb['n']>=2]
print("among groups n>=2:", len(gb_multi), " frac both:", round(gb_multi['both'].mean(),4))

# within-group bimodality of b: check groups with both signs, gap near 0
# overall: is b bimodal within groups? Use groups that have both signs and check
# distribution. We test if within-group b is bimodal (two clusters) using a simple
# dip-style: for multi-well groups, fraction of wells far from group mean on both sides.
both_grps = gb[gb['both']]['grp'].values
print("groups with both signs:", list(both_grps))
# For groups with both signs, look at b values
within_bimodal_votes = []
for g in gb_multi['grp']:
    vals = df[df['grp']==g]['b_full'].values
    if len(vals) < 4:
        continue
    # bimodal if there are values clearly on both sides of zero with a gap
    pos = vals[vals>0]; neg = vals[vals<0]
    if len(pos)>0 and len(neg)>0:
        # gap between max neg and min pos
        gap = pos.min() - neg.max()
        within_bimodal_votes.append((g, len(vals), len(neg), len(pos), round(gap,4)))
print("\n  multi-well groups (n>=4) with both signs (grp,n,nneg,npos,gap@0):")
for row in within_bimodal_votes:
    print("   ", row)

# global bimodality reminder
print("\n  b_full global: mean", round(b.mean(),4), "std", round(b.std(),4),
      "frac>0", round((b>0).mean(),3))

# ---------- 3. regional dip from z_mid plane regression ----------
print("\n=== 3. regional dip plane ===")
from numpy.linalg import lstsq
X = df['x_mid'].values; Y = df['y_mid'].values; Z = df['z_mid'].values
A = np.column_stack([X - X.mean(), Y - Y.mean(), np.ones(n)])
coef, *_ = lstsq(A, Z, rcond=None)
gx, gy, c0 = coef  # dZ/dX, dZ/dY
print("plane fit: dZ/dX =", gx, " dZ/dY =", gy, " intercept(centered) =", c0)
pred = A @ coef
ss_res = np.sum((Z-pred)**2); ss_tot = np.sum((Z-Z.mean())**2)
print("plane R2:", round(1-ss_res/ss_tot,4))
# gradient (dZ/dX, dZ/dY): direction of steepest INCREASE in Z (up since Z=elevation, less negative = up)
# Dip DOWN direction = direction Z decreases = -gradient
# azimuth convention: 0=North(+Y), clockwise to East(+X) => az = atan2(dx, dy)
down_x = -gx; down_y = -gy
dip_down_az = np.rad2deg(np.arctan2(down_x, down_y)) % 360
print("regional_dip_direction_deg (downdip, 0=N,E-clockwise):", round(dip_down_az,2))
# also updip
updip_az = np.rad2deg(np.arctan2(gx, gy)) % 360
print("updip azimuth:", round(updip_az,2))
grad_mag = np.hypot(gx, gy)
print("gradient magnitude (ft/ft):", grad_mag, " => dip angle deg:", round(np.rad2deg(np.arctan(grad_mag)),3))

# Does b-sign = drilling direction relative to dip?
# If a well drills DOWNDIP, TVT increases along path... b≈mean(dEGFDL). Test:
# dot product of well drilling direction with downdip direction.
# well drilling direction unit vector from azimuth:
wdx = np.sin(az_rad); wdy = np.cos(az_rad)
down_unit_x = down_x/grad_mag; down_unit_y = down_y/grad_mag
dot_down = wdx*down_unit_x + wdy*down_unit_y  # +1 drilling downdip
# but drilling direction is ambiguous (heel->toe). Use heel->toe vector actually:
htx = df['x_toe'].values - df['x_heel'].values
hty = df['y_toe'].values - df['y_heel'].values
hnorm = np.hypot(htx,hty)
htx_u = htx/hnorm; hty_u = hty/hnorm
dot_down_ht = htx_u*down_unit_x + hty_u*down_unit_y
print("\n  heel->toe vs azimuth consistency (corr of unit vecs):",
      round(np.corrcoef(htx_u, wdx)[0,1],3), round(np.corrcoef(hty_u, wdy)[0,1],3))
# sign agreement b vs drilling downdip
drill_downdip = dot_down_ht > 0
agree_dip = (drill_downdip == (b>0))
print("  frac (drill downdip)==(b>0):", round(agree_dip.mean(),3))
print("  frac (drill downdip)==(b<0):", round((1-agree_dip).mean(),3))
match_dip = max(agree_dip.mean(), 1-agree_dip.mean())
print("  best b-sign ~ drilling-vs-regional-dip match:", round(match_dip,3))
# correlation of continuous dot_down_ht with b
corr_dot_b = np.corrcoef(dot_down_ht, b)[0,1]
print("  corr(dot[drill,downdip], b_full):", round(corr_dot_b,4))

# Compare regional-dip explanation to local dip_deg (per-well true dip)
# dip_deg per well exists; sign of b should match dip projected on azimuth.
# corr of b with a_full? a_full~slope. and dip_deg
print("\n  corr(b_full, dip_deg):", round(np.corrcoef(b, df['dip_deg'])[0,1],4))

# ---------- 4. b vs regional (x,y) position ----------
print("\n=== 4. b vs (x,y) position ===")
corr_bx = np.corrcoef(b, X)[0,1]
corr_by = np.corrcoef(b, Y)[0,1]
print("corr(b, x_mid):", round(corr_bx,4))
print("corr(b, y_mid):", round(corr_by,4))
# plane regression b ~ x,y
Ab = np.column_stack([X-X.mean(), Y-Y.mean(), np.ones(n)])
cb,*_ = lstsq(Ab, b, rcond=None)
predb = Ab@cb
r2b = 1 - np.sum((b-predb)**2)/np.sum((b-b.mean())**2)
print("b~plane(x,y) R2:", round(r2b,4), " grad:", cb[0], cb[1])
# trend direction of b
btr_az = np.rad2deg(np.arctan2(cb[0],cb[1]))%360
print("b increasing-direction azimuth:", round(btr_az,2))

# ---------- 5. group stats csv ----------
print("\n=== 5. group stats ===")
rows = []
for g, sub in df.groupby('grp'):
    bb = sub['b_full'].values
    azs = np.deg2rad(sub['azimuth'].values)
    az_mean = np.rad2deg(np.arctan2(np.mean(np.sin(azs)), np.mean(np.cos(azs))))%360
    rows.append({'grp':g,'n':len(sub),'b_mean':bb.mean(),
                 'b_frac_pos':(bb>0).mean(),'az_mean':az_mean})
gstats = pd.DataFrame(rows).sort_values('grp')
gstats.to_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp116/b_group_stats.csv', index=False)
print(gstats.to_string(index=False))

# summary dict
print("\n=== SUMMARY ===")
print("corr_b_azimuth (raw deg):", round(corr_az_b_lin,4))
print("frac_groups_both_signs:", round(frac_groups_both,4))
print("regional_dip_direction_deg:", round(dip_down_az,2))
print("match b-sign~drilling-vs-dip:", round(match_dip,3))
print("match b-sign~drilling-axis:", round(match_axis,3))
