import numpy as np

d = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = d['target'].astype(np.float64)
d41 = d['d41'].astype(np.float64)
sub93 = d['sub93'].astype(np.float64)
sub75 = d['sub75'].astype(np.float64)
group = d['group']
N = target.shape[0]

# global best blend weights from sweep
w75, w93 = 0.8370, 0.8290
b75 = w75 * d41 + (1 - w75) * sub75
b93 = w93 * d41 + (1 - w93) * sub93
se75 = (b75 - target) ** 2
se93 = (b93 - target) ** 2

# per-group: sum of squared error, count
ug = np.unique(group)
rows = []
for g in ug:
    m = group == g
    n = int(m.sum())
    rm75 = np.sqrt(se75[m].mean())
    rm93 = np.sqrt(se93[m].mean())
    rows.append((g, n, rm75, rm93, rm93 - rm75))

rows.sort(key=lambda r: r[4])  # most-improved (sub93 lowers rmse) first
print("Per typewell-group blend RMSE (sorted by sub93 helping most). delta<0 = sub93 better")
print("group  n      rmse75   rmse93   delta(93-75)")
for r in rows[:10]:
    print(f"{r[0]:5d} {r[1]:6d}  {r[2]:8.3f} {r[3]:8.3f}  {r[4]:+8.4f}")
print("  ...")
for r in rows[-10:]:
    print(f"{r[0]:5d} {r[1]:6d}  {r[2]:8.3f} {r[3]:8.3f}  {r[4]:+8.4f}")

deltas = np.array([r[4] for r in rows])
ns = np.array([r[1] for r in rows])
print("\n# groups sub93 helps blend (delta<0):", int((deltas < 0).sum()), "/", len(rows))
print("# groups sub93 hurts blend (delta>0):", int((deltas > 0).sum()))
# pooled contribution: net squared-error change
net = se93.sum() - se75.sum()
print("net pooled SSE change (93-75):", net, "-> pooled rmse93-rmse75:",
      np.sqrt(se93.mean()) - np.sqrt(se75.mean()))
print("largest single-group help (ft):", deltas.min(), "  largest hurt:", deltas.max())
print("median |delta|:", np.median(np.abs(deltas)))
