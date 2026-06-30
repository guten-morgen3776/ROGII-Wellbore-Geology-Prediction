"""
exp166 解析: 5 PF 系手法(+beam/pers)の **得意不得意** を exp160 base で paired に特徴づける。
(組み合わせ方=blend/oracle/routing は別途。ここは「各手法がどの井で効き/効かないか」だけを見る。)

入力 = run_variants.py の per_well.csv(per-well 残差 SSE = Gram 対角 + sumerr + meta)。
出力: report.txt + fig_strengths.png(arm別pooled + 難易度層別) / fig_profile.png(per-well分布 + 改善重なり)
"""
import os, sys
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
ARMS = ['base', 't8', 'combined', 'kde', 'beam', 'pers', 'selector']
NA = len(ARMS)
AI = {a: i for i, a in enumerate(ARMS)}
PF4 = ['base', 't8', 'combined', 'kde']        # 4 つの「PF 亜種」(beam/pers/selector は参照)


def load(path):
    df = pd.read_csv(path)
    n = df['n'].values.astype(float)
    sumerr = np.stack([df[f'se_{a}'].values for a in ARMS], 1)        # (W, NA)
    diag = np.stack([df[f'g_{i}_{i}'].values for i in range(NA)], 1)  # (W, NA) per-well SSE
    return df, n, sumerr, diag


def pooled(sse, n):
    return float(np.sqrt(sse.sum() / n.sum()))


def main():
    path = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else 'per_well.csv')
    df, n, sumerr, diag = load(path)
    W = len(df); N = n.sum()
    rmse_w = np.sqrt(diag / n[:, None])                         # (W, NA) per-well RMSE
    base_rmse_w = rmse_w[:, AI['base']]
    base_pooled = pooled(diag[:, AI['base']], n)

    rep = []
    P = lambda s='': rep.append(s) or print(s)

    P(f"=== exp166 | {W} wells | {int(N)} pts | 全て exp160 numba_grid base・同一seed(paired)・128seed ===")
    P(f"sanity persistence pooled = {pooled(diag[:, AI['pers']], n):.4f}  (expect 15.9099)")
    P("")

    # ---------- 1. arm 別サマリ ----------
    P("--- 各手法サマリ(honest 773, exp160 base 再計測) ---")
    P(f"{'arm':9s} {'pooled':>8s} {'between':>8s} {'within':>8s} {'medWell':>8s} {'worst5%':>8s} {'%改善vsBase':>11s} {'vsBase':>8s}")
    for a in ARMS:
        i = AI[a]
        pl = pooled(diag[:, i], n)
        betw = float(np.sqrt(np.sum(sumerr[:, i] ** 2 / n) / N))
        within = float(np.sqrt(np.maximum(np.sum(diag[:, i] - sumerr[:, i] ** 2 / n), 0) / N))
        med = float(np.median(rmse_w[:, i])); w5 = float(np.percentile(rmse_w[:, i], 95))
        frac = float(np.mean(rmse_w[:, i] < base_rmse_w))
        fs = f"{frac*100:10.1f}%" if a != 'base' else f"{'—':>11s}"
        P(f"{a:9s} {pl:8.4f} {betw:8.4f} {within:8.4f} {med:8.3f} {w5:8.3f} {fs} {pl-base_pooled:+8.4f}")
    P("読み: between=井別レベルoffset(系統)/ within=点ごとscatter。pooled²=between²+within²。")

    # ---------- 2. 得意不得意①: base 難易度層別 ----------
    P("\n--- 得意不得意① base-well 難易度層別の pooled RMSE(どの難度の井で効くか) ---")
    bins = [(0, 8, '易 <8'), (8, 12, '8-12'), (12, 18, '12-18'), (18, 30, '18-30'), (30, 1e9, '発散 >30')]
    P(f"{'層(baseRMSE)':13s} {'井数':>5s} {'点%':>5s} " + ' '.join(f'{a:>9s}' for a in ARMS))
    for lo, hi, lab in bins:
        m = (base_rmse_w >= lo) & (base_rmse_w < hi)
        if m.sum() == 0:
            continue
        pct = n[m].sum() / N * 100
        row = ' '.join(f"{pooled(diag[m, AI[a]], n[m]):9.3f}" for a in ARMS)
        P(f"{lab:13s} {int(m.sum()):5d} {pct:4.1f}% " + row)

    # ---------- 2b. 得意不得意②: selector code(幾何 bin) ----------
    P("\n--- 得意不得意② selector code(n_eval×z_span 幾何 bin)層別の pooled RMSE ---")
    P(f"{'code':>4s} {'井数':>5s} " + ' '.join(f'{a:>9s}' for a in ARMS))
    for c in sorted(df['code'].unique()):
        m = (df['code'].values == c)
        row = ' '.join(f"{pooled(diag[m, AI[a]], n[m]):9.3f}" for a in ARMS)
        P(f"{c:4d} {int(m.sum()):5d} " + row)

    # ---------- 3. 得意不得意③: 利得の出どころ(thin-tail screen) ----------
    P("\n--- 得意不得意③ 利得の出どころ(thin-tail screen, vs base)= LB 転移キャラクタ ---")
    P(f"{'arm':9s} {'pooledΔ':>9s} {'top10井%ofΔ':>12s} {'med井Δ':>8s} {'%改善':>7s} {'excl>30Δ':>9s}  読み")
    keep = base_rmse_w <= 30.0
    base_excl = pooled(diag[keep, AI['base']], n[keep])
    for a in ['t8', 'combined', 'kde', 'selector']:
        i = AI[a]
        dsse = diag[:, i] - diag[:, AI['base']]
        order = np.argsort(dsse); tot = dsse.sum()
        ftop = (dsse[order[:10]].sum() / tot * 100) if abs(tot) > 1e-9 else 0.0
        medw = float(np.median(rmse_w[:, i] - base_rmse_w))
        frac = float(np.mean(rmse_w[:, i] < base_rmse_w))
        excl = pooled(diag[keep, i], n[keep])
        tail = 'thin-tail(発散井依存)' if (ftop > 60 and abs(medw) < 0.05) else ('broad' if frac > 0.55 else '混在')
        P(f"{a:9s} {pooled(diag[:,i],n)-base_pooled:+9.4f} {ftop:11.1f}% {medw:+8.3f} {frac*100:6.1f}% {excl-base_excl:+9.4f}  {tail}")
    P("読み: top10井%が高+med井Δ≈0+excl>30で利得消失 = thin-tail(少数発散井依存→LB非転移リスク, exp124/132/149)。")

    # ---------- 4. 得意不得意④: 改善の「重なり」(同じ井で効くか別の井か) ----------
    P("\n--- 得意不得意④ 各手法の改善が重なるか(per-well dSSE-vs-base の相関) ---")
    cand = ['t8', 'combined', 'kde', 'selector']
    DS = np.stack([diag[:, AI[a]] - diag[:, AI['base']] for a in cand], 1)
    C = np.corrcoef(DS, rowvar=False)
    P("         " + ' '.join(f'{a:>9s}' for a in cand))
    for r, a in enumerate(cand):
        P(f"{a:9s} " + ' '.join(f'{C[r,c]:9.3f}' for c in range(len(cand))))
    P("読み: 高相関=同じ井で効く(冗長)、低/負=別の井で効く(得意分野が異なる)。")

    P("\n  改善井集合の Jaccard(t8/combined/kde が base に勝つ井の重なり):")
    keys = ['t8', 'combined', 'kde']
    imp = {a: rmse_w[:, AI[a]] < base_rmse_w for a in keys}
    P("         " + ' '.join(f'{a:>9s}' for a in keys) + "   (各単独%改善)")
    for a in keys:
        row = []
        for b in keys:
            inter = (imp[a] & imp[b]).sum(); uni = (imp[a] | imp[b]).sum()
            row.append(f'{inter/uni:9.3f}' if uni else f'{0.0:9.3f}')
        P(f"{a:9s} " + ' '.join(row) + f"   {imp[a].mean()*100:5.1f}%")

    # ---------- 5. 図 ----------
    _plot_strengths(n, diag, base_rmse_w, bins, base_pooled)
    _plot_profile(rmse_w, C, cand)

    with open(os.path.join(HERE, 'report.txt'), 'w') as f:
        f.write('\n'.join(rep))
    P("\nsaved -> report.txt / fig_strengths.png / fig_profile.png")


def _plot_strengths(n, diag, base_rmse_w, bins, base_pooled):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    pl = [pooled(diag[:, i], n) for i in range(NA)]
    ax[0].bar(ARMS, pl, color=['C0', 'C1', 'C2', 'C3', 'C4', 'gray', 'C5'])
    for i, v in enumerate(pl):
        ax[0].text(i, v + 0.08, f'{v:.3f}', ha='center', fontsize=9)
    ax[0].axhline(base_pooled, ls='--', c='C0', alpha=0.5)
    ax[0].set_ylabel('pooled RMSE (ft)')
    ax[0].set_title('各手法 pooled RMSE(honest 773, exp160 base 再計測)')
    ax[0].set_ylim(0, max(pl) * 1.12)
    labs = [b[2] for b in bins]; x = np.arange(len(labs)); wd = 0.15
    for k, a in enumerate(['base', 't8', 'combined', 'kde', 'selector']):
        vals = []
        for lo, hi, _ in bins:
            m = (base_rmse_w >= lo) & (base_rmse_w < hi)
            vals.append(pooled(diag[m, AI[a]], n[m]) if m.sum() else 0)
        ax[1].bar(x + (k - 2) * wd, vals, wd, label=a)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs)
    ax[1].set_ylabel('pooled RMSE (ft)'); ax[1].set_title('得意不得意: base 難易度層別')
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_strengths.png'), dpi=110); plt.close(fig)


def _plot_profile(rmse_w, C, cand):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    show = ['base', 't8', 'combined', 'kde', 'selector']
    data = [rmse_w[:, AI[a]] for a in show]
    bp = ax[0].boxplot(data, showfliers=False, patch_artist=True)
    ax[0].set_xticks(range(1, len(show) + 1)); ax[0].set_xticklabels(show)
    for patch, c in zip(bp['boxes'], ['C0', 'C1', 'C2', 'C3', 'C5']):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax[0].set_ylabel('per-well RMSE (ft)')
    ax[0].set_title('per-well RMSE 分布(外れ値非表示, 箱=四分位)')
    im = ax[1].imshow(C, vmin=-1, vmax=1, cmap='RdBu_r')
    ax[1].set_xticks(range(len(cand))); ax[1].set_xticklabels(cand, rotation=45)
    ax[1].set_yticks(range(len(cand))); ax[1].set_yticklabels(cand)
    for i in range(len(cand)):
        for j in range(len(cand)):
            ax[1].text(j, i, f'{C[i,j]:.2f}', ha='center', va='center', fontsize=9)
    ax[1].set_title('改善の重なり: per-well dSSE-vs-base 相関\n(低/負=別の井で効く=得意分野が違う)')
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_profile.png'), dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
