"""
exp213 — 最終集約: 5アームブレンドの Pareto 前線・推奨操作点・層別・bootstrap + 図。

blend213/strategies213 の結果を統合し、CV/LB 関係を踏まえた推奨重みを確定して図示する。
pf(exp211 winner)の public LB は未提出のため {8.35, 8.45, 8.593} で sensitivity を出す。

  EXP/exp008/.venv/bin/python EXP/exp213/finalize213.py --pf exp211
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend213 as B
import strategies213 as S
BL = B.BL
CAL = B.CAL
ARM = B.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}
NA = len(ARM)

PF_LB_SENS = [8.35, 8.45, 8.593]   # pf211 public LB(未提出)sensitivity


def convex4_pers_opt(G, n):
    """convex 4-arm(pf/hgb/cnn/warp, box[0,0.9]) + pers shrink の honest-CV 最適。"""
    w4 = S.affine_box(G, n, ['pf', 'hgb', 'cnn', 'warp'], lo=0.0, hi=0.9)
    conv = np.array([w4[IDX[a]] for a in ['pf', 'hgb', 'cnn', 'warp']])
    best = None
    for pe in np.arange(0.0, -0.301, -0.01):
        c = conv / conv.sum() * (1 - pe)
        w = np.zeros(NA)
        for a, cc in zip(['pf', 'hgb', 'cnn', 'warp'], c):
            w[IDX[a]] = cc
        w[IDX['pers']] = pe
        cr = BL.cv_of(G, n, w)[0]
        if best is None or cr < best[0]:
            best = (cr, w)
    return best[1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pf', choices=['exp211', 'exp169c'], default='exp211')
    args = ap.parse_args()

    ctx = B.context(args.pf)
    A, G, n, wid = ctx['A'], ctx['G'], ctx['n'], ctx['wid']
    rho, mpub, mpriv = ctx['rho'], ctx['mpub'], ctx['mpriv']
    tgt = A['target']
    group = S.make_folds(wid, kind='group')

    arm_cv = np.array([BL.cv_of(G, n, np.eye(NA)[i])[0] for i in range(NA)])
    print(f'=== exp213 finalize (pf={args.pf}) | flat={B.rmse(A["arms"]["pers"], tgt):.4f}(15.9099) ===')
    print('arm      honestCV   pubLB   privLB(=CV)')
    for i, a in enumerate(ARM):
        print(f'  {a:5s}  {arm_cv[i]:8.4f}  {mpub[i]:6.3f}  {mpriv[i]:7.3f}')

    # ---------- 主要操作点 ----------
    w_base = np.array([0.374, 0.418, 0.308, 0.0, -0.10])       # exp209 dropin (warp0)
    w_priv = convex4_pers_opt(G, n)                            # honest-CV / private 最適(convex)
    # min-public(anchored-corr)を convex grid から
    step = 0.05; ks = int(round(1 / step))
    grid = []
    for pe in [0.0, -0.05, -0.10, -0.15, -0.20]:
        for i in range(ks + 1):
            for j in range(ks + 1 - i):
                for k in range(ks + 1 - i - j):
                    m = ks - i - j - k; s = 1 - pe
                    grid.append((i / ks * s, j / ks * s, k / ks * s, m / ks * s, pe))
    Wg = np.array(grid)
    sse = np.einsum('pa,wab,pb->pw', Wg, G, Wg)
    cvg = np.sqrt(np.maximum(sse.sum(1), 0) / n.sum())
    pubg = np.array([CAL.model_rmse(w, mpub, rho) for w in Wg])
    privg = np.array([CAL.model_rmse(w, mpriv, rho) for w in Wg])
    w_pub = Wg[pubg.argmin()]
    w_bal = Wg[(0.5 * pubg + 0.5 * privg).argmin()]

    # ---- 易harm 制約付き安全点: <8 bin(易井)の悪化 ≤ +0.15、pers shrink ≤ -0.10、min CV ----
    br0 = np.sqrt(G[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1))
    easy = br0 < 8.0
    sse_b_easy = S.well_sse(G, w_base)[easy]
    rmse_base_easy = np.sqrt(sse_b_easy.sum() / n[easy].sum())
    sse_all = np.einsum('pa,wab,pb->pw', Wg, G, Wg)          # (P,W)
    easy_rmse = np.sqrt(np.maximum(sse_all[:, easy].sum(1), 0) / n[easy].sum())
    persw = Wg[:, IDX['pers']]
    ok = (easy_rmse <= rmse_base_easy + 0.15) & (persw >= -0.101)
    w_safe = Wg[np.where(ok, cvg, np.inf).argmin()]

    ops = {'exp209_dropin(warp0)': w_base, 'min_private(=CV,convex)': w_priv,
           'safe(易harm<+0.15,pers>=-0.10)': w_safe,
           'balanced(pub+priv)': w_bal, 'min_public': w_pub}
    print('\nop                       weights(pf/hgb/cnn/warp/pers)          CV    +proj  pubLB+p privLB+p')
    rec = {}
    for nm, w in ops.items():
        e = B.eval_w(ctx, w, project=True)
        rec[nm] = e
        print(f'  {nm:22s} ({w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}/{w[3]:.2f}/{w[4]:+.2f})   '
              f'{e["cv_raw"]:.3f}  {e["cv_proj"]:.3f}  {e["pub_proj"]:.3f}   {e["priv_proj"]:.3f}')

    # pf211 pubLB sensitivity for the recommended (private) blend
    print('\npf211 pubLB 未提出 → 推奨(min_private)の推定 public LB+proj sensitivity:')
    e_priv = rec['min_private(=CV,convex)']
    for lb in PF_LB_SENS:
        mp = mpub.copy(); mp[IDX['pf']] = lb
        lpub = CAL.model_rmse(w_priv, mp, rho) + e_priv['dproj']
        print(f'  pf211 LB={lb:.3f} -> blend pubLB+proj ≈ {lpub:.3f}')

    # ---------- bootstrap: 推奨 vs exp209_dropin ----------
    sse_p = S.well_sse(G, w_priv); sse_b = S.well_sse(G, w_base)
    bt_w = S.boot_transfer(sse_p, sse_b, n, group=None)
    bt_g = S.boot_transfer(sse_p, sse_b, n, group=group)
    print(f'\nbootstrap min_private vs exp209_dropin(warp0):')
    print(f'  well : Δ{bt_w["mean"]:+.4f} P(改善){bt_w["p_improve"]:.3f} CI[{bt_w["ci"][0]:+.3f},{bt_w["ci"][1]:+.3f}] p95{bt_w["p95"]:+.3f}')
    print(f'  group: Δ{bt_g["mean"]:+.4f} P(改善){bt_g["p_improve"]:.3f} CI[{bt_g["ci"][0]:+.3f},{bt_g["ci"][1]:+.3f}] p95{bt_g["p95"]:+.3f}')

    # ---------- strata ----------
    br = np.sqrt(G[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1))
    bins = [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]; bn = ['<8', '8-12', '12-18', '18-30', '>30']
    print('\nstrata (pf-well-rmse bin):  n   exp209   min_priv   Δ')
    strata = []
    for (lo, hi), nm in zip(bins, bn):
        mmask = (br >= lo) & (br < hi)
        if mmask.sum() == 0:
            continue
        rb = np.sqrt(sse_b[mmask].sum() / n[mmask].sum()); rp = np.sqrt(sse_p[mmask].sum() / n[mmask].sum())
        strata.append((nm, int(mmask.sum()), rb, rp))
        print(f'  {nm:6s} {int(mmask.sum()):4d}  {rb:7.3f}  {rp:7.3f}  {rp-rb:+.3f}')

    pd.DataFrame([dict(name=k, **{x: rec[k][x] for x in ('cv_raw', 'cv_proj', 'pub_proj', 'priv_proj')},
                       w=list(np.round(ops[k], 4))) for k in ops]).to_csv(
        os.path.join(HERE, f'final_ops_{args.pf}.csv'), index=False)

    # ======================= 図 =======================
    fig = plt.figure(figsize=(16, 10))

    # (1) 相関ヒートマップ
    ax = fig.add_subplot(2, 3, 1)
    im = ax.imshow(rho, vmin=0.4, vmax=1.0, cmap='RdYlBu_r')
    ax.set_xticks(range(NA)); ax.set_yticks(range(NA))
    ax.set_xticklabels(ARM, rotation=45); ax.set_yticklabels(ARM)
    for i in range(NA):
        for j in range(NA):
            ax.text(j, i, f'{rho[i,j]:.2f}', ha='center', va='center', fontsize=8)
    ax.set_title('残差相関 ρ (full-773)\nwarp が最も脱相関(0.46-0.51)')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (2) Pareto: public vs private
    ax = fig.add_subplot(2, 3, 2)
    ax.scatter(pubg, privg, s=3, c=cvg, cmap='viridis', alpha=0.3)
    front = []; best = np.inf
    for o in np.argsort(pubg):
        if privg[o] < best - 1e-9:
            front.append(o); best = privg[o]
    front = np.array(front)
    ax.plot(pubg[front], privg[front], 'r.-', ms=4, lw=1, label='Pareto 前線')
    for nm, w in ops.items():
        ax.scatter(CAL.model_rmse(w, mpub, rho), CAL.model_rmse(w, mpriv, rho),
                   s=80, marker='*', edgecolor='k', label=nm, zorder=5)
    ax.set_xlabel('推定 public LB (raw)'); ax.set_ylabel('推定 private LB=honest CV (raw)')
    ax.set_title('Pareto: public vs private'); ax.legend(fontsize=6); ax.grid(alpha=0.3)

    # (3) 推奨重み構成
    ax = fig.add_subplot(2, 3, 3)
    x = np.arange(len(ops)); wdata = np.array([ops[k] for k in ops])
    bottom = np.zeros(len(ops)); colors = plt.cm.tab10(np.arange(NA))
    for i, a in enumerate(ARM):
        vals = np.clip(wdata[:, i], 0, None)
        ax.bar(x, vals, bottom=bottom, label=a, color=colors[i]); bottom += vals
    ax.set_xticks(x); ax.set_xticklabels(list(ops.keys()), rotation=30, ha='right', fontsize=7)
    ax.set_title('重み構成(正部分)'); ax.legend(fontsize=7); ax.set_ylabel('weight')

    # (4) 主要操作点の CV/LB バー
    ax = fig.add_subplot(2, 3, 4)
    names = list(ops.keys()); xx = np.arange(len(names)); wd = 0.28
    ax.bar(xx - wd, [rec[k]['cv_proj'] for k in names], wd, label='honest CV+proj(=private)')
    ax.bar(xx, [rec[k]['priv_proj'] for k in names], wd, label='privLB(anchored)')
    ax.bar(xx + wd, [rec[k]['pub_proj'] for k in names], wd, label='pubLB(anchored)')
    ax.axhline(8.014, color='gray', ls='--', lw=1, label='exp178 実LB 8.014')
    ax.axhline(7.773, color='green', ls='--', lw=1, label='exp209 実LB 7.773')
    ax.set_xticks(xx); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=7)
    ax.set_ylim(6.5, 8.6); ax.set_title('操作点別 CV/推定LB'); ax.legend(fontsize=6); ax.grid(alpha=0.3, axis='y')

    # (5) strata
    ax = fig.add_subplot(2, 3, 5)
    sn = [s[0] for s in strata]; sx = np.arange(len(sn))
    ax.bar(sx - 0.2, [s[2] for s in strata], 0.4, label='exp209_dropin')
    ax.bar(sx + 0.2, [s[3] for s in strata], 0.4, label='min_private(+warp)')
    for i, s in enumerate(strata):
        ax.text(i, max(s[2], s[3]) + 0.3, f'n={s[1]}', ha='center', fontsize=7)
    ax.set_xticks(sx); ax.set_xticklabels(sn); ax.set_title('層別 RMSE(pf-well-rmse bin)')
    ax.legend(fontsize=8); ax.set_ylabel('RMSE'); ax.grid(alpha=0.3, axis='y')

    # (6) warp 追加の bootstrap 分布
    ax = fig.add_subplot(2, 3, 6)
    rng = np.random.default_rng(0); W = len(n)
    gv = group; pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]; U = len(pool)
    dd = []
    for _ in range(3000):
        pick = rng.integers(0, U, U); sl = np.concatenate([pool[p] for p in pick]); nn = n[sl].sum()
        dd.append(np.sqrt(sse_p[sl].sum() / nn) - np.sqrt(sse_b[sl].sum() / nn))
    ax.hist(dd, bins=60, color='steelblue', alpha=0.8)
    ax.axvline(0, color='r', lw=1); ax.axvline(np.mean(dd), color='k', ls='--', lw=1, label=f'mean {np.mean(dd):+.3f}')
    ax.set_title(f'group-bootstrap Δ(min_priv−exp209)\nP(改善)={np.mean(np.array(dd)<0):.3f}')
    ax.set_xlabel('Δ pooled RMSE'); ax.legend(fontsize=8)

    fig.suptitle(f'exp213 — 5アーム多様性ブレンド(pf={args.pf}, +warp): honest CV {rec["min_private(=CV,convex)"]["cv_proj"]:.3f}',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    figp = os.path.join(HERE, f'exp213_finalize_{args.pf}.png')
    fig.savefig(figp, dpi=110); print('\nsaved', figp)
    print('saved', os.path.join(HERE, f'final_ops_{args.pf}.csv'))


if __name__ == '__main__':
    main()
