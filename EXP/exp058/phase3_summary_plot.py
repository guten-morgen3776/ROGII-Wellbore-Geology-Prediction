"""exp058 combined Phase 3/3b summary: stack RMSE vs corr-with-UK (orthogonality
collapse), and the body-harm/tail-help tradeoff across all injection variants."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
uk = c34['uk_delta'].astype(np.float64); t = c34['target'].astype(np.float64)
well = c34['well']; uw, inv = np.unique(well, return_inverse=True); n = np.bincount(inv)
import pandas as pd
grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
groups = sorted(set(gmap.get(w, -1) for w in uw)); gfold = {g: i % 5 for i, g in enumerate(groups)}
pt_fold = np.array([gfold[gmap.get(w, -1)] for w in well])
def rmse(e): return float(np.sqrt(np.mean(e**2)))
def refit(sd, ud):
    oof = np.zeros(len(t))
    for f in range(5):
        tr = pt_fold != f; te = pt_fold == f
        A = np.array([[np.dot(sd[tr], sd[tr]), np.dot(sd[tr], ud[tr])],
                      [np.dot(sd[tr], ud[tr]), np.dot(ud[tr], ud[tr])]])
        rhs = np.array([np.dot(sd[tr], t[tr]), np.dot(ud[tr], t[tr])])
        a, b = np.linalg.solve(A, rhs); oof[te] = a*sd[te] + b*ud[te]
    return rmse(oof - t)

pts = []   # (name, corrUK, stack, standalone, group)
for fn, grp_name in [('phase3_cfg.npz', 'fixed'), ('phase3b_cfg.npz', 'adaptive')]:
    z = np.load(fn)
    for name in z.files:
        sd = z[name].astype(np.float64)
        if name == 'control' and pts:
            continue
        pts.append((name, float(np.corrcoef(sd, uk)[0, 1]), refit(sd, uk), rmse(sd - t), grp_name))

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
cmap = {'fixed': 'crimson', 'adaptive': 'darkorange', 'ctrl': 'black'}
for name, cuk, st, sa, g in pts:
    c = 'black' if name == 'control' else cmap[g]
    mk = '*' if name == 'control' else ('o' if g == 'fixed' else 's')
    sz = 230 if name == 'control' else 90
    ax[0].scatter(cuk, st, c=c, marker=mk, s=sz, zorder=3)
    ax[0].annotate(name, (cuk, st), fontsize=7, xytext=(4, 3), textcoords='offset points')
ax[0].axhline(8.5676, ls='--', c='green', lw=1, label='cached selector lin2 stack 8.57')
ax[0].set_xlabel('corr(selPF_modified, UK)  — orthogonality lost →')
ax[0].set_ylabel('refit-lin2 stack pooled RMSE (ft)')
ax[0].set_title('ANY UK-injection raises corr-with-UK and WORSENS the stack\n(control=no injection is best; exp038 diversity collapse)')
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

# body/tail bars for the representative strong variants
labels = ['D_k1.0', 'L_l0.08', 'GA1_0.2', 'GA2_0.3']
dtail = [-9.935, -11.827, -11.984, -10.992]
dbody = [+2.241, +1.823, +1.778, +1.374]
x = np.arange(len(labels))
ax[1].bar(x - 0.2, dtail, 0.4, label='Δtail (worst 10% wells)', color='tomato')
ax[1].bar(x + 0.2, dbody, 0.4, label='Δbody (rest, 95% of mass)', color='seagreen')
ax[1].axhline(0, c='k', lw=0.8)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels)
ax[1].set_ylabel('Δ pooled RMSE vs control (ft)')
ax[1].set_title('same exp039 tradeoff: rescue tail (−10ft) / harm body (+2ft)\nSSE-weighted body harm dominates → net worse')
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('phase3_summary.png', dpi=110)
print('saved phase3_summary.png')
print('\nstack ranking (lower=better):')
for name, cuk, st, sa, g in sorted(pts, key=lambda r: r[2]):
    print(f'  {name:>10} ({g:>8}) stack={st:.4f} corrUK={cuk:.3f} standalone={sa:.3f}')
