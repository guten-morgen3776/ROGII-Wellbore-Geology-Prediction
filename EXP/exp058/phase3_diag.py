"""exp058 Phase 3 diagnostic: body/tail decomposition of the UK-anchor effect.
Mirrors exp039 GATE-iii (does the mechanism help the catastrophic tail while
harming the typical body?). Produces a summary table + plot."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
cfg = np.load('phase3_cfg.npz')
well = c34['well']; uk = c34['uk_delta'].astype(np.float64); t = c34['target'].astype(np.float64)
sel = c34['sel_delta'].astype(np.float64)
uw, inv = np.unique(well, return_inverse=True)
n = np.bincount(inv)
names = list(cfg.keys())

def rmse(e): return float(np.sqrt(np.mean(e**2)))
def well_rmse(d):
    sse = np.bincount(inv, (d - t)**2); return np.sqrt(sse / n)

ctrl = cfg['control']
wr_ctrl = well_rmse(ctrl)
# tail = worst 10% wells by control PF RMSE ; body = rest
thr = np.quantile(wr_ctrl, 0.90)
tail_w = wr_ctrl >= thr
print(f"tail threshold (control well-RMSE p90) = {thr:.2f}; tail wells={tail_w.sum()}")

rows = []
for name in names:
    d = cfg[name]
    sa = rmse(d - t)
    # pooled rmse restricted to tail / body wells
    tail_pt = tail_w[inv]; body_pt = ~tail_pt
    sa_tail = rmse((d - t)[tail_pt]); sa_body = rmse((d - t)[body_pt])
    ct_tail = rmse((ctrl - t)[tail_pt]); ct_body = rmse((ctrl - t)[body_pt])
    cuk = float(np.corrcoef(d, uk)[0, 1])
    rows.append((name, sa, sa_tail, sa_tail - ct_tail, sa_body, sa_body - ct_body, cuk))

print(f"\n{'config':>10} | {'standalone':>10} | {'tail':>8} {'dTail':>8} | {'body':>8} {'dBody':>8} | {'corrUK':>7}")
for r in rows:
    print(f"{r[0]:>10} | {r[1]:>10.4f} | {r[2]:>8.3f} {r[3]:>+8.3f} | {r[4]:>8.3f} {r[5]:>+8.3f} | {r[6]:>7.3f}")

# plot: standalone & stack(refit handled in main); here show tail/body deltas
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(names))
ax[0].bar(x, [r[1] for r in rows], color='steelblue')
ax[0].axhline(rmse(sel - t), ls='--', c='k', label=f'cached selector {rmse(sel-t):.2f}')
ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=30); ax[0].set_ylabel('standalone pooled RMSE')
ax[0].set_title('UK-anchor inside PF: standalone'); ax[0].legend(); ax[0].set_ylim(10, 12)
ax[1].bar(x - 0.2, [r[3] for r in rows], 0.4, label='Δ tail (worst 10% wells)', color='tomato')
ax[1].bar(x + 0.2, [r[5] for r in rows], 0.4, label='Δ body (rest)', color='seagreen')
ax[1].axhline(0, c='k', lw=0.8)
ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=30); ax[1].set_ylabel('Δ pooled RMSE vs control (ft)')
ax[1].set_title('body-harm vs tail-help (cf. exp039)'); ax[1].legend()
plt.tight_layout(); plt.savefig('phase3_diag.png', dpi=110)
print("\nsaved phase3_diag.png")
