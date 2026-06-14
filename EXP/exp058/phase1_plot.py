"""exp058 Phase 1 plot: per-point vs per-well headroom + within-well arm flips."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

d = np.load('../exp034/exp034_components.npz', allow_pickle=True)
s = d['sel_delta'].astype(np.float64); u = d['uk_delta'].astype(np.float64); t = d['target'].astype(np.float64)
pw = np.load('phase1_perwell.npz')
mean_uk_win = pw['mean_uk_win']

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# (a) ladder of pooled RMSE
labels = ['flat\npersist', 'selPF', 'UK', 'lin2\nglobal', 'per-well\noracle\nconvex',
          'per-POINT\noracle\nconvex', 'per-well\noracle\n2-weight']
vals = [15.9099, 10.5862, 10.6414, 8.5676, 6.8998, 6.2169, 3.9876]
colors = ['gray', 'steelblue', 'darkorange', 'black', 'seagreen', 'crimson', 'purple']
ax[0].bar(range(len(vals)), vals, color=colors)
for i, v in enumerate(vals):
    ax[0].text(i, v + 0.15, f'{v:.2f}', ha='center', fontsize=9)
ax[0].set_xticks(range(len(vals))); ax[0].set_xticklabels(labels, fontsize=8)
ax[0].set_ylabel('pooled RMSE (ft)')
ax[0].set_title('per-point oracle 6.22 vs per-well convex 6.90\n(+0.68 ft per-point-only headroom; but unrealizable — Phase 2)')
ax[0].annotate('', xy=(5, 6.2169), xytext=(4, 6.8998),
               arrowprops=dict(arrowstyle='->', color='red'))

# (b) within-well arm-flip distribution
ax[1].hist(mean_uk_win, bins=30, color='slateblue', edgecolor='k', alpha=0.8)
ax[1].axvspan(0.3, 0.7, color='orange', alpha=0.2, label='mixed (per-point matters): 45% of wells')
ax[1].set_xlabel('fraction of points in a well where UK beats selPF')
ax[1].set_ylabel('# wells')
ax[1].set_title('better arm flips WITHIN wells\n(structural basis for per-point idea)')
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('phase1_headroom.png', dpi=110)
print('saved phase1_headroom.png')
