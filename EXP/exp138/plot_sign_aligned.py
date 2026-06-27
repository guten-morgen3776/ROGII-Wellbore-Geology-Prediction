import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

files = sorted(glob.glob('input/train/*__horizontal_well.csv'))
DZ, DT, KN = [], [], []
for f in files:
    df = pd.read_csv(f).sort_values('MD').reset_index(drop=True)
    dmd = np.diff(df['MD'].to_numpy())
    dz = np.diff(df['Z'].to_numpy()); dt = np.diff(df['TVT'].to_numpy())
    ok = np.isclose(dmd,1.0,atol=1e-6)&np.isfinite(dz)&np.isfinite(dt)
    kn = df['TVT_input'].notna().to_numpy()[1:]
    DZ.append(dz[ok]); DT.append(dt[ok]); KN.append(kn[ok])
dz=np.concatenate(DZ); dt=np.concatenate(DT); kn=np.concatenate(KN)
r = dt+dz   # = ΔTVT-(-ΔZ) 符号を揃えた残差 = ΔEGFDL

ev = ~kn; bd = kn
fig, ax = plt.subplots(2,2, figsize=(13,10))

# (1) histogram of sign-aligned residual by zone (zoom, log y)
b=np.linspace(-0.5,0.5,201)
ax[0,0].hist(r[ev],bins=b,density=True,alpha=0.6,color='tab:green',label=f'評価ゾーン (RMS={np.sqrt(np.mean(r[ev]**2)):.3f})')
ax[0,0].hist(r[bd],bins=b,density=True,alpha=0.55,color='tab:orange',label=f'既知pre-PS (RMS={np.sqrt(np.mean(r[bd]**2)):.3f})')
ax[0,0].set_yscale('log'); ax[0,0].axvline(0,color='k',lw=0.6)
ax[0,0].set_xlabel('符号を揃えた残差  ΔTVT−(−ΔZ)=ΔTVT+ΔZ  (ft/step)')
ax[0,0].set_title('1stepあたりの変化幅のずれ（log密度, ±0.5ft拡大）'); ax[0,0].legend()

# (2) ECDF of |residual| by zone
for m,c,nm in [(ev,'tab:green','評価ゾーン'),(bd,'tab:orange','既知pre-PS')]:
    a=np.sort(np.abs(r[m]))
    y=np.linspace(0,1,a.size)
    ax[0,1].plot(a,y,c,label=f'{nm} (med={np.median(a):.3f}, p99={np.percentile(a,99):.3f})')
ax[0,1].set_xlim(0,0.5); ax[0,1].set_ylim(0,1)
ax[0,1].axhline(0.5,color='gray',lw=0.5,ls=':'); ax[0,1].axhline(0.99,color='gray',lw=0.5,ls=':')
ax[0,1].set_xlabel('|ΔTVT+ΔZ| (ft/step)'); ax[0,1].set_ylabel('累積割合')
ax[0,1].set_title('ずれの累積分布（step単位）'); ax[0,1].legend(); ax[0,1].grid(alpha=0.3)

# (3) percentile curve (tail focus) per zone
qs=np.array([50,75,90,95,99,99.9,99.99])
for m,c,nm in [(ev,'tab:green','評価ゾーン'),(bd,'tab:orange','既知pre-PS')]:
    v=np.percentile(np.abs(r[m]),qs)
    ax[1,0].plot(qs,v,'o-',color=c,label=nm)
ax[1,0].set_xlabel('パーセンタイル'); ax[1,0].set_ylabel('|ΔTVT+ΔZ| (ft/step)')
ax[1,0].set_yscale('log'); ax[1,0].set_title('ずれの裾（パーセンタイル別, log）')
for x,vy in zip(qs,np.percentile(np.abs(r[ev]),qs)): ax[1,0].annotate(f'{vy:.2f}',(x,vy),color='tab:green',fontsize=7,ha='right')
for x,vy in zip(qs,np.percentile(np.abs(r[bd]),qs)): ax[1,0].annotate(f'{vy:.2f}',(x,vy),color='tab:orange',fontsize=7,ha='left')
ax[1,0].legend(); ax[1,0].grid(alpha=0.3,which='both')

# (4) |ΔZ| vs |ΔTVT| sign-aligned agreement (subsample), eval zone
rs=np.random.RandomState(0)
for m,c,nm,off in [(ev,'tab:green','評価ゾーン',0)]:
    idx=rs.choice(np.where(m)[0], 40000, replace=False)
    ax[1,1].scatter(np.abs(dz[idx]),np.abs(dt[idx]),s=3,alpha=0.12,color=c)
idxb=rs.choice(np.where(bd)[0], 40000, replace=False)
ax[1,1].scatter(np.abs(dz[idxb]),np.abs(dt[idxb]),s=3,alpha=0.10,color='tab:orange')
lim=1.0; ax[1,1].plot([0,lim],[0,lim],'r--',lw=1,label='|ΔTVT|=|ΔZ| (完全一致)')
ax[1,1].set_xlim(0,lim); ax[1,1].set_ylim(0,lim)
ax[1,1].set_xlabel('|ΔZ| (ft/step)'); ax[1,1].set_ylabel('|ΔTVT| (ft/step)')
ax[1,1].set_title('変化幅の一致（緑=評価, 橙=pre-PS）\n対角=完全一致、ばらつき幅がstepずれ'); ax[1,1].legend(loc='lower right')

plt.tight_layout(); plt.savefig('EXP/exp138/sign_aligned_step.png',dpi=110)
print('saved EXP/exp138/sign_aligned_step.png')
