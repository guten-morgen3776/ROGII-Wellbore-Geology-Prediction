"""exp159 bootstrap 転移分布の図化(52/148井での t8/blend Δ分布)。"""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(12345)


def blend_sse():
    n = []; sb = []; sbl = []
    for f in sorted(glob.glob(f'{HERE}/blend_pred_c*.npz')):
        d = np.load(f, allow_pickle=True)
        for i in range(len(d['wids'])):
            tr = d['trues'][i]
            bl = 0.10 * d['pred_baseline'][i] + 0.30 * d['pred_t5'][i] + 0.60 * d['pred_t8'][i]
            n.append(len(tr)); sb.append(float(np.sum((d['pred_baseline'][i] - tr) ** 2)))
            sbl.append(float(np.sum((bl - tr) ** 2)))
    return np.array(n), np.array(sb), np.array(sbl)


def deltas(n, sa, sb, sz, B=8000):
    W = len(n); out = np.empty(B)
    for b in range(B):
        idx = RNG.choice(W, size=min(sz, W), replace=False)
        nn = n[idx].sum()
        out[b] = np.sqrt(sb[idx].sum() / nn) - np.sqrt(sa[idx].sum() / nn)
    return out


df = pd.read_csv(f'{HERE}/pf_likelihood_per_well.csv')
nt, sbt, st8 = df.n.values, df.sse_baseline.values, df.sse_t8.values
nb, sbb, sbl = blend_sse()

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, (name, n, sa, sb, full) in zip(axes, [
        ('t8 (Student-t ν=8, 128seed)', nt, sbt, st8, np.sqrt(st8.sum()/nt.sum())-np.sqrt(sbt.sum()/nt.sum())),
        ('3-way blend (64seed)', nb, sbb, sbl, np.sqrt(sbl.sum()/nb.sum())-np.sqrt(sbb.sum()/nb.sum()))]):
    for sz, col in [(52, '#d1495b'), (148, '#30638e')]:
        d = deltas(n, sa, sb, sz)
        ax.hist(d, bins=60, alpha=0.55, color=col, density=True,
                label=f'{sz}井: P(改善)={float((d<0).mean()):.0%}, 平均{d.mean():+.2f}')
    ax.axvline(0, color='k', lw=1)
    ax.axvline(full, color='green', ls='--', lw=2, label=f'full-773点推定 {full:+.2f}\n(=private期待値)')
    ax.set_xlabel('ΔRMSE vs baseline (ft, 負=改善)'); ax.set_ylabel('密度')
    ax.set_title(name); ax.legend(fontsize=9); ax.set_xlim(-2.5, 1.5); ax.grid(alpha=0.3)
fig.suptitle('exp159 — 転移の公平な定量化: 期待改善は実在(緑線), public52井は高分散・private148井で収束', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{HERE}/boot_transfer.png', dpi=130)
print('saved boot_transfer.png')
