"""exp149 S3: analyze the full-773 honest CV of the KDE-proposal PF.

Reads pf_kde_per_well.csv (from run_pf_kde.py --combine) and produces:
  - pooled / between / within table per motion (vs baseline)
  - diffuse判定 (the LB-transfer screen, per [[exp135]]/[[exp124]]): per-well delta median,
    fraction of wells improved, and whether any gain SURVIVES excluding the worst-5% baseline wells
    (survives => diffuse => may transfer to LB; vanishes => thin-tail => won't, like exp124/132/133)
  - the decisive control: kde_heavy vs gauss_matched (heavy-tail SHAPE at matched variance) — if equal,
    the learned distribution adds nothing over a Gaussian of the same std (verifier's null)
  - correlation of (kde - baseline) per-well delta with leak-free difficulty proxies
  - analyze.png (4 panels)
"""
import os, sys
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(HERE, 'pf_kde_per_well.csv')


def main():
    df = pd.read_csv(CSV)
    motions = [c[4:] for c in df.columns if c.startswith('sse_')]
    base = 'baseline'
    N = df.n.sum()
    pooled = lambda mo: float(np.sqrt(df[f'sse_{mo}'].sum() / N))
    def bw(mo):
        sse = df[f'sse_{mo}'].values; se = df[f'sumerr_{mo}'].values; nn = df.n.values
        return float(np.sqrt(np.sum(se**2 / nn) / N)), float(np.sqrt(np.sum(sse - se**2 / nn) / N))

    print(f'=== exp149 full-773 analysis | {len(df)} wells ===')
    pp = float(np.sqrt(df.persist_sse.sum() / N))
    print(f'sanity persist pooled = {pp:.4f}  (expect 15.9099){"" if abs(pp-15.9099)<0.01 else "  <-- CHECK"}')
    print(f'{"motion":16s} {"pooled":>8s} {"between":>8s} {"within":>8s} {"vs base":>9s}')
    print('-' * 56)
    bp = pooled(base)
    for mo in [base] + [m for m in motions if m != base]:
        b, w = bw(mo)
        print(f'{mo:16s} {pooled(mo):8.4f} {b:8.4f} {w:8.4f} {pooled(mo)-bp:+9.4f}')

    # per-well rmse + diffuse判定 for each non-baseline motion
    for mo in [m for m in motions if m != base]:
        rk = np.sqrt(df[f'sse_{mo}'] / df.n); rb = np.sqrt(df[f'sse_{base}'] / df.n)
        delta = (rk - rb).values                       # >0 = KDE worse on that well
        # exclude worst-5% baseline wells, recompute pooled gain
        base_rmse = rb.values
        cut = np.percentile(base_rmse, 95)
        keep = base_rmse <= cut
        Nk = df.n[keep].sum()
        pk = np.sqrt(df[f'sse_{mo}'][keep].sum() / Nk); pbk = np.sqrt(df[f'sse_{base}'][keep].sum() / Nk)
        print(f'\n[{mo} vs baseline]  per-well Δrmse: median={np.median(delta):+.3f} '
              f'mean={np.mean(delta):+.3f} frac_improved={np.mean(delta<0):.2%}')
        print(f'   pooled gain full = {pooled(mo)-bp:+.4f} | EXCL worst-5%base = {pk-pbk:+.4f} '
              f'=> {"DIFFUSE (survives)" if (pk-pbk)<-0.01 and (pooled(mo)-bp)<-0.01 else "thin-tail / no-gain"}')
        # correlation of delta with difficulty proxies
        for proxy in ['gs', 'z_span', 'md_span', 'gr_nan_frac', 'n']:
            if proxy in df.columns:
                c = np.corrcoef(delta, df[proxy].values)[0, 1]
                if abs(c) > 0.12:
                    print(f'     corr(Δ,{proxy})={c:+.2f}')

    # decisive control
    if 'kde_heavy' in motions and 'gauss_matched' in motions:
        dh = pooled('kde_heavy'); dg = pooled('gauss_matched')
        dd = dh - dg
        print(f'\n*** CONTROL: kde_heavy {dh:.4f} vs gauss_matched {dg:.4f} (Δ={dd:+.4f}) ***')
        if abs(dd) < 0.03:
            print('   |Δ|<0.03 => heavy-tail SHAPE adds nothing over matched-variance Gaussian (distribution not the lever)')
        else:
            print(f'   heavy-tail SHAPE matters: kde_heavy beats same-variance Gaussian by {dd:+.4f} '
                  '=> the LEARNED heavy tail is the lever (not dispersion)')

    _plot(df, motions, base, pooled, bw)


def _plot(df, motions, base, pooled, bw):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    try: import japanize_matplotlib  # noqa
    except Exception: plt.rcParams['font.family'] = 'DejaVu Sans'
    order = [base] + [m for m in motions if m != base]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # (1) pooled between/within stacked
    a = ax[0, 0]
    betw = [bw(m)[0] for m in order]; wit = [bw(m)[1] for m in order]; pol = [pooled(m) for m in order]
    x = np.arange(len(order))
    a.bar(x, [b**2 for b in betw], label='between² (offset)', color='salmon')
    a.bar(x, [w**2 for w in wit], bottom=[b**2 for b in betw], label='within²', color='steelblue')
    for i, p in enumerate(pol): a.text(i, p**2, f'{p:.2f}', ha='center', va='bottom', fontsize=9)
    a.set_xticks(x); a.set_xticklabels(order, rotation=20, ha='right'); a.legend()
    a.set_ylabel('SSE/N (=rmse²)'); a.set_title('pooled RMSE 分解 (between=井別offset / within)')

    # (2) per-well Δrmse vs baseline (each KDE motion)
    a = ax[0, 1]
    rb = np.sqrt(df[f'sse_{base}'] / df.n)
    for m in [x for x in order if x != base]:
        rk = np.sqrt(df[f'sse_{m}'] / df.n); d = (rk - rb).values
        a.hist(np.clip(d, -8, 8), bins=60, histtype='step', lw=1.6, label=f'{m} (med {np.median(d):+.2f})')
    a.axvline(0, color='k', ls='--', lw=1); a.legend(fontsize=8)
    a.set_xlabel('per-well Δrmse (KDE − baseline) [ft]'); a.set_ylabel('wells')
    a.set_title('井別 Δrmse 分布 (左=改善). 全体0付近&median>0なら効果なし')

    # (3) Δ vs difficulty (baseline rmse) for the best KDE motion
    a = ax[1, 0]
    cand = [m for m in order if m != base]
    best = min(cand, key=lambda m: pooled(m)) if cand else None
    if best:
        rk = np.sqrt(df[f'sse_{best}'] / df.n); d = (rk - rb).values
        a.scatter(rb.values, d, s=6, alpha=0.4)
        a.axhline(0, color='k', ls='--', lw=1)
        a.set_xlabel('baseline per-well rmse (difficulty)'); a.set_ylabel(f'Δrmse ({best}−base)')
        a.set_title(f'最良KDE={best}: 難易度 vs Δ (テール集中なら非転移)')

    # (4) Lorenz: cumulative SSE share (baseline) to show tail dominance
    a = ax[1, 1]
    s = np.sort(df[f'sse_{base}'].values)[::-1]; cs = np.cumsum(s) / s.sum()
    a.plot(np.arange(1, len(s)+1) / len(s) * 100, cs * 100, color='purple')
    a.axhline(50, color='gray', ls=':'); a.set_xlabel('worst wells [%]'); a.set_ylabel('cum SSE share [%]')
    a.set_title('baseline SSE Lorenz (テール集中度=非転移リスク)')

    fig.suptitle('exp149 S3: KDE提案PF honest-773 解析 — paper適用の評価', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(os.path.join(HERE, 'analyze.png'), dpi=110)
    print('\nwrote analyze.png')


if __name__ == '__main__':
    main()
