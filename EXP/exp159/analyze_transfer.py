"""
exp159 — ライブPF尤度変種の TRANSFER 分析 (honest CVが動いた変種が LB転移するか)。

memory規則: PF系のhonest改善はthin-tail(発散テール井に集中)でLB非転移が常(exp132/133/124)。
採否は diffuse RMSE でなく ①dSSE-tail ②excl-divergent ③spatial-holdout で判定する。

入力: per_well_cheap.csv (baseline,t3,t5,t8,multichan) / per_well_window.csv (baseline,window)
出力: コンソール表 + transfer.png (per-well Δ分布 / 累積dSSE曲線 / 空間ブロック別利得)
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))


def well_xy(wids):
    xy = {}
    for w in wids:
        try:
            hw = pd.read_csv(f'{BASE}/{w}__horizontal_well.csv', usecols=['X', 'Y'])
            xy[w] = (float(hw.X.mean()), float(hw.Y.mean()))
        except Exception:
            xy[w] = (np.nan, np.nan)
    return xy


def blocks(xy, wids, k=6):
    """簡易 spatial blocking: X,Yをグリッド分位でk^0.5×k^0.5に切る."""
    X = np.array([xy[w][0] for w in wids]); Y = np.array([xy[w][1] for w in wids])
    import math
    g = int(round(math.sqrt(k)))
    qx = np.quantile(X, np.linspace(0, 1, g + 1)); qy = np.quantile(Y, np.linspace(0, 1, g + 1))
    bx = np.clip(np.digitize(X, qx[1:-1]), 0, g - 1); by = np.clip(np.digitize(Y, qy[1:-1]), 0, g - 1)
    return bx * g + by


def screen(df, motions, base_col='sse_baseline'):
    N = df.n.sum()
    pooled = lambda c: np.sqrt(df[c].sum() / N)
    base = pooled(base_col)
    wids = df.wid.tolist(); xy = well_xy(wids); blk = blocks(xy, wids)
    base_rmse_w = np.sqrt(df[base_col].values / df.n.values)
    rows = []
    for mo in motions:
        c = f'sse_{mo}'
        if c not in df.columns or mo == 'baseline':
            continue
        p = pooled(c); dsse = df[c].values - df[base_col].values
        # dSSE-tail: cumulative gain by most-improved wells
        order = np.argsort(dsse); tot = dsse.sum()
        cum = np.cumsum(dsse[order])
        top10 = dsse[order[:10]].sum(); top20 = dsse[order[:20]].sum()
        f10 = top10 / tot * 100 if abs(tot) > 1e-9 else 0
        f20 = top20 / tot * 100 if abs(tot) > 1e-9 else 0
        med = np.median(np.sqrt(df[c].values / df.n.values) - base_rmse_w)
        nimp = int((dsse < -1e-6).sum())
        # excl-divergent (baseline well-RMSE>30)
        keep = base_rmse_w <= 30.0
        p_excl = np.sqrt(df[c].values[keep].sum() / df.n.values[keep].sum())
        base_excl = np.sqrt(df[base_col].values[keep].sum() / df.n.values[keep].sum())
        # spatial holdout: gain per block, sign-consistency
        blkgain = []
        for b in np.unique(blk):
            mm = blk == b
            pb = np.sqrt(df[c].values[mm].sum() / df.n.values[mm].sum())
            bb = np.sqrt(df[base_col].values[mm].sum() / df.n.values[mm].sum())
            blkgain.append(pb - bb)
        blkgain = np.array(blkgain)
        rows.append(dict(motion=mo, pooled=p, dPooled=p - base, f10=f10, f20=f20,
                         medWellD=med, nImproved=nimp, nWorse=int((dsse > 1e-6).sum()),
                         exclDiv=p_excl - base_excl, blocksImproved=f'{int((blkgain<0).sum())}/{len(blkgain)}',
                         dsse_sorted=dsse[order], cum=cum))
    return base, rows


def main():
    out = {}
    # cheap pass
    if os.path.exists(f'{HERE}/per_well_cheap.csv'):
        df = pd.read_csv(f'{HERE}/per_well_cheap.csv')
        out['cheap'] = (df, screen(df, ['t3', 't5', 't8', 'multichan']))
    if os.path.exists(f'{HERE}/per_well_window.csv'):
        df = pd.read_csv(f'{HERE}/per_well_window.csv')
        out['window'] = (df, screen(df, ['window']))

    print(f'{"motion":10s} {"pooled":>8s} {"dPooled":>8s} {"top10%":>7s} {"top20%":>7s} {"medWΔ":>7s} {"nImp":>5s} {"nWor":>5s} {"exclDiv":>8s} {"blocks↑":>8s}')
    print('-' * 88)
    allrows = []
    for tag, (df, (base, rows)) in out.items():
        print(f'# {tag}: baseline pooled={base:.4f}  (wells={len(df)})')
        for r in rows:
            allrows.append(r)
            print(f'{r["motion"]:10s} {r["pooled"]:8.4f} {r["dPooled"]:+8.4f} {r["f10"]:6.1f}% {r["f20"]:6.1f}% '
                  f'{r["medWellD"]:+7.3f} {r["nImproved"]:5d} {r["nWorse"]:5d} {r["exclDiv"]:+8.4f} {r["blocksImproved"]:>8s}')
    print('\n判定: dPooled<0 でも (top10/20%が高 & medWΔ≈0 & exclDivで利得消失 & blocks↑が半分以下)')
    print('      なら thin-tail=LB非転移(exp132型). 逆に medWΔ<0明確 & blocks大半↑ なら real transfer.')

    # ---- plot ----
    if allrows:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        ax = axes[0]
        for r in allrows:
            ax.plot(np.arange(1, len(r['cum']) + 1), r['cum'], label=f"{r['motion']} (Δ={r['dPooled']:+.3f})")
        ax.axhline(0, color='gray', ls=':')
        ax.set_xlabel('井 (改善順)'); ax.set_ylabel('累積 ΔSSE (負=改善)')
        ax.set_title('累積dSSE曲線: 早く飽和=少数井集中=thin-tail')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = axes[1]
        labels = [r['motion'] for r in allrows]
        med = [r['medWellD'] for r in allrows]
        ax.bar(np.arange(len(labels)), med, color=['#30638e' if m < 0 else '#d1495b' for m in med])
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, rotation=30)
        ax.set_ylabel('per-well RMSE Δ 中央値 (ft)')
        ax.set_title('井別RMSE変化の中央値: <0なら広く改善(transfer), ≈0ならthin-tail')
        ax.grid(alpha=0.3, axis='y')
        fig.suptitle('exp159 — ライブPF尤度変種の transfer 分析', fontweight='bold')
        fig.tight_layout(); fig.savefig(f'{HERE}/transfer.png', dpi=130)
        print('saved transfer.png')


if __name__ == '__main__':
    main()
