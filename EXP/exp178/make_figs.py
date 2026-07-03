"""exp178 — 図: (1) calibrated Pareto(public vs private, exp152基準)(2) アーム CV↔LB 2軸
(3) 操作点の CV/public/private raw vs +projection。calib178/finalize178 の CSV を読む。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
grid = pd.read_csv(os.path.join(HERE, 'calib_grid.csv'))
par = pd.read_csv(os.path.join(HERE, 'calib_pareto.csv'))
ops = pd.read_csv(os.path.join(HERE, 'ops_final.csv'))
EXP152 = 8.160

ARM_TBL = pd.DataFrame([
    dict(arm='exp169C (PF)', cv=9.778, lb=8.593),
    dict(arm='exp170 (HGB)', cv=8.428, lb=8.853),
    dict(arm='exp176 (CNN)', cv=9.259, lb=9.158),
])

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))

# Panel 1: calibrated Pareto public vs private
ax[0].scatter(grid['pub'], grid['priv'], s=5, c='lightgray', label='全ブレンド(grid)')
ax[0].plot(par['pub'], par['priv'], '-o', c='tab:blue', ms=4, label='Pareto (public↔private)')
ax[0].axvline(EXP152, ls='--', c='crimson', lw=1.2, label=f'exp152 public {EXP152}')
mk = {'public_max': '*', 'balanced': 'P', 'private_safe': 'D', 'min_CV': 's'}
for _, r in ops.iterrows():
    ax[0].scatter([r['pub']], [r['priv']], marker=mk.get(r['op'], 'o'), s=150, zorder=5, label=r['op'])
    ax[0].scatter([r['pub_proj']], [r['priv_proj']], marker=mk.get(r['op'], 'o'), s=70,
                  facecolors='none', edgecolors='k', zorder=6)
ax[0].set_xlabel('推定 public LB (anchored-corr)')
ax[0].set_ylabel('推定 private LB (2軸)')
ax[0].set_title('Pareto: public vs private\n(小=raw, 白抜=+projection)')
ax[0].legend(fontsize=7, loc='best'); ax[0].grid(alpha=0.3)

# Panel 2: arm two-axis
ax[1].plot([8, 16], [8, 16], ls=':', c='gray', label='LB=CV')
for _, r in ARM_TBL.iterrows():
    ax[1].scatter([r['cv']], [r['lb']], s=90)
    ax[1].annotate(r['arm'], (r['cv'], r['lb']), fontsize=8, xytext=(5, 4), textcoords='offset points')
ax[1].scatter([15.910], [15.883], s=60, c='gray'); ax[1].annotate('persist', (15.91, 15.88), fontsize=8)
ax[1].set_xlabel('773 honest CV'); ax[1].set_ylabel('観測 public LB')
ax[1].set_title('アームの CV↔LB 2軸\n(PF=favorable / HGB=UK楽観)')
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

# Panel 3: operating points bars
x = np.arange(len(ops)); w = 0.26
ax[2].bar(x - w, ops['cv_proj'], w, label='CV+proj', color='tab:blue')
ax[2].bar(x,     ops['pub_proj'], w, label='public+proj', color='tab:green')
ax[2].bar(x + w, ops['priv_proj'], w, label='private+proj', color='tab:orange')
ax[2].axhline(EXP152, ls='--', c='crimson', lw=1.2, label=f'exp152 {EXP152}')
ax[2].set_xticks(x); ax[2].set_xticklabels(ops['op'], rotation=15, fontsize=8)
ax[2].set_ylabel('RMSE (+projection)'); ax[2].set_title('操作点: CV / public / private (+proj)')
ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3, axis='y')
ax[2].set_ylim(7.4, 8.7)

plt.tight_layout()
out = os.path.join(HERE, 'fig_exp178_blend.png')
plt.savefig(out, dpi=130)
print('saved', out)
