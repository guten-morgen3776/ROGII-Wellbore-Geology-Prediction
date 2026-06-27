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
diff = dt-dz

fig, ax = plt.subplots(2,2, figsize=(13,10))

# (1) hist of ΔZ and ΔTVT
b=np.linspace(-1.2,1.2,160)
ax[0,0].hist(dz,bins=b,alpha=0.55,label='ΔZ/step',color='tab:blue',density=True)
ax[0,0].hist(dt,bins=b,alpha=0.55,label='ΔTVT/step',color='tab:red',density=True)
ax[0,0].set_yscale('log'); ax[0,0].legend(); ax[0,0].set_xlabel('ft / 1ft step')
ax[0,0].set_title('1step あたりの ΔZ と ΔTVT 分布（全ゾーン, log密度）')

# (2) divergence hist
ax[0,1].hist(diff,bins=np.linspace(-2.5,2.5,200),color='tab:purple',density=True)
ax[0,1].set_yscale('log'); ax[0,1].set_xlabel('ΔTVT − ΔZ  (ft/step)')
ax[0,1].set_title(f'ずれ ΔTVT−ΔZ  RMS={np.sqrt(np.mean(diff**2)):.3f}ft / 中央|.|={np.median(np.abs(diff)):.3f}ft')
ax[0,1].axvline(0,color='k',lw=0.7)

# (3) scatter ΔZ vs ΔTVT (subsample)
idx = np.random.RandomState(0).choice(dz.size, 60000, replace=False)
ax[1,0].scatter(dz[idx],dt[idx],s=2,alpha=0.15,c=np.where(kn[idx],'tab:orange','tab:green'))
lim=1.2; ax[1,0].plot([-lim,lim],[lim,-lim],'r--',lw=1,label='ΔTVT=−ΔZ (完全反相関)')
ax[1,0].plot([-lim,lim],[lim,-lim*1+0,],'',)  # noop
ax[1,0].set_xlim(-lim,lim); ax[1,0].set_ylim(-lim,lim)
ax[1,0].set_xlabel('ΔZ/step'); ax[1,0].set_ylabel('ΔTVT/step')
ax[1,0].set_title(f'ΔZ vs ΔTVT  corr={np.corrcoef(dz,dt)[0,1]:+.3f}\n橙=既知(pre-PS) 緑=評価ゾーン')
ax[1,0].legend(loc='upper right')

# (4) by zone: |ΔTVT-ΔZ| ecdf
for m,c,nm in [(kn,'tab:orange','既知 pre-PS'),(~kn,'tab:green','評価ゾーン')]:
    a=np.sort(np.abs(diff[m]))
    ax[1,1].plot(a, np.linspace(0,1,a.size), c, label=f'{nm} (med={np.median(a):.3f}ft)')
ax[1,1].set_xlim(0,1.5); ax[1,1].set_xlabel('|ΔTVT − ΔZ| (ft/step)'); ax[1,1].set_ylabel('累積割合')
ax[1,1].set_title('ゾーン別 1step ずれの累積分布'); ax[1,1].legend(); ax[1,1].grid(alpha=0.3)

plt.tight_layout(); plt.savefig('EXP/exp138/dz_dtvt_step.png',dpi=110)
print('saved EXP/exp138/dz_dtvt_step.png')
