"""
exp172 — spread スイープ結果の集計と可視化。
  python results.py                 # per_well_spread.csv を読み pooled 表 + fig_spread_sweep.png
"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'per_well_spread.csv')


def spreads_in(df):
    sp = []
    for c in df.columns:
        if c.startswith('sse_sel_'):
            sp.append(c[len('sse_sel_'):])
    # 数値順
    return sorted(sp, key=lambda t: float(t))


def pooled(df, col, mask=None):
    d = df if mask is None else df[mask]
    return float(np.sqrt(d[col].sum() / d['n'].sum()))


def main():
    if not os.path.exists(CSV):
        sys.exit(f'not found: {CSV}  (先に sweep_spread.py を実行)')
    df = pd.read_csv(CSV)
    NN = int(df.n.sum())
    tags = spreads_in(df)
    svals = [float(t) for t in tags]

    per_pooled = pooled(df, 'sse_pers')
    print(f'wells={len(df)}  points={NN}  persistence pooled={per_pooled:.4f} (expect 15.9099)')
    print(f'{"spread":>8} | {"selector":>10} | {"base":>10}')
    print('-' * 34)
    sel_pool, base_pool = [], []
    for t in tags:
        sp = pooled(df, f'sse_sel_{t}')
        bp = pooled(df, f'sse_base_{t}')
        sel_pool.append(sp); base_pool.append(bp)
        print(f'{float(t):8g} | {sp:10.4f} | {bp:10.4f}')

    best_i = int(np.argmin(sel_pool))
    print(f'\nselector best spread = {svals[best_i]:g}  (pooled {sel_pool[best_i]:.4f})')

    # ---- selector-bin(code 0..5)別の pooled(spread ごと) ----
    codes = sorted(df['code'].unique())

    # ---- 図 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    ax = axes[0]
    ax.plot(svals, sel_pool, 'o-', color='#d1495b', lw=2, ms=7, label='selector')
    ax.plot(svals, base_pool, 's--', color='#30638e', lw=2, ms=6, label='base PF (scale5)')
    for x, y in zip(svals, sel_pool):
        ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=9, color='#d1495b')
    ax.axvline(2.0, color='gray', ls=':', alpha=0.6)
    ax.axvline(5.5, color='green', ls=':', alpha=0.6)
    ax.text(2.0, ax.get_ylim()[1], ' exp166\n base', fontsize=8, va='top', color='gray')
    ax.text(5.5, ax.get_ylim()[1], ' 公開NB', fontsize=8, va='top', color='green')
    ax.set_xlabel('init_spread (ft)')
    ax.set_ylabel('honest 773 pooled RMSE (ft)')
    ax.set_title('init_spread スイープ: pooled RMSE(小さいほど良い)')
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    for c in codes:
        m = df['code'] == c
        yy = [pooled(df, f'sse_sel_{t}', m) for t in tags]
        ax.plot(svals, yy, 'o-', lw=1.6, ms=5, label=f'bin {c} (n={int(m.sum())})')
    ax.set_xlabel('init_spread (ft)')
    ax.set_ylabel('selector pooled RMSE (ft)')
    ax.set_title('selector-bin(code)別 pooled RMSE')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle('exp172 — PF-selector init_spread スイープ(honest 773 CV, base=exp166 高速版)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(HERE, 'fig_spread_sweep.png')
    fig.savefig(out, dpi=130)
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()
