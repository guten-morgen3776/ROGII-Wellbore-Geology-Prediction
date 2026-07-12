"""
exp222 — 差替後5アームの最適ブレンド比率探索 + 最終集約 + 図。

exp213 の探索(simple grid / affine box / hierarchical / per-well collapse gate / 操作点 /
bootstrap / strata)を、pf=exp219・hgb=exp218 CB の新アームで再実行する。判断軸 = honest 773 CV
(=private 期待, 鉄則)。public LB は anchored-corr モデル(exp178 calib)で補助。

比較の核:
  (a) 純差替(swap-only): exp213 の safe/private 重みをそのまま exp222 アームで評価 → 差替単体の利得。
  (b) 再最適(re-tuned): exp222 アームで比率を最適化 → 差替 + 再チューニングの合算利得。
  基準: exp213 実測 safe CV+proj 7.640 / LB 7.348, private 7.572 / LB 7.353。

  EXP/exp008/.venv/bin/python EXP/exp222/search222.py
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
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp213'))
import blend222 as B
import strategies213 as S       # pure helpers: affine_box/gated_rescue_oof/boot_transfer/make_folds/well_sse/well_dis/pooled
BL = B.BL
CAL = B.CAL
ARM = B.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}
NA = len(ARM)

# exp213 実測(基準)
EXP213_SAFE = dict(w=(0.22, 0.495, 0.22, 0.165, -0.10), cv=7.640, lb=7.348)
EXP213_PRIV = dict(w=(0.1725, 0.5175, 0.23, 0.23, -0.15), cv=7.5717, lb=7.353)


def convex4_pers_opt(G, n, lo=0.0, hi=0.9):
    """convex 4-arm(pf/hgb/cnn/warp, box[lo,hi]) + pers shrink の honest-CV 最適。"""
    w4 = S.affine_box(G, n, ['pf', 'hgb', 'cnn', 'warp'], lo=lo, hi=hi)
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


def convex_grid(G, n, step=0.025, pers_list=(0.0, -0.05, -0.10, -0.15, -0.20)):
    """pf/hgb/cnn/warp convex + pers shrink の全格子 → (Wg, cvg)。"""
    ks = int(round(1 / step))
    grid = []
    for pe in pers_list:
        s = 1 - pe
        for i in range(ks + 1):
            for j in range(ks + 1 - i):
                for k in range(ks + 1 - i - j):
                    m = ks - i - j - k
                    grid.append((i / ks * s, j / ks * s, k / ks * s, m / ks * s, pe))
    Wg = np.array(grid)
    sse = np.einsum('pa,wab,pb->pw', Wg, G, Wg)
    cvg = np.sqrt(np.maximum(sse.sum(1), 0) / n.sum())
    return Wg, cvg


def main():
    ctx = B.context()
    A, G, n, wid = ctx['A'], ctx['G'], ctx['n'], ctx['wid']
    rho, mpub, mpriv = ctx['rho'], ctx['mpub'], ctx['mpriv']
    tgt = A['target']; parts = A['parts']
    group = S.make_folds(wid, kind='group')

    arm_cv = np.array([BL.cv_of(G, n, np.eye(NA)[i])[0] for i in range(NA)])
    print(f'=== exp222 search | flat={B.rmse(A["arms"]["pers"], tgt):.4f}(15.9099) | n_fire={parts["n_fire"]} ===')
    print('arm      honestCV   pubLB   privLB(=CV)   vs_exp213arm')
    exp213_cv = dict(pf=9.579, hgb=8.354, cnn=9.259, warp=11.309, pers=15.910)
    for i, a in enumerate(ARM):
        print(f'  {a:5s}  {arm_cv[i]:8.4f}  {mpub[i]:6.3f}  {mpriv[i]:7.3f}   Δ{arm_cv[i]-exp213_cv[a]:+.3f}')
    print(f'\n  部品: cseg={B.rmse(parts["cseg"],tgt):.4f}(10.6820) winner211={B.rmse(parts["winner211"],tgt):.4f}(9.5789)')
    print('\n=== 残差相関 ρ ===')
    print(pd.DataFrame(rho, index=ARM, columns=ARM).round(3).to_string())

    rows = []
    def full(w, name):
        e = B.eval_w(ctx, w, project=True)
        return dict(name=name, cv_raw=e['cv_raw'], cv_proj=e['cv_proj'],
                    pub=e['pub_proj'], priv=e['priv_proj'], w=list(np.round(w, 4)))

    # ---------- (a) swap-only: exp213 の重みを exp222 アームで ----------
    print('\n=== (a) 純差替: exp213 重みを exp222 アームで再評価 ===')
    for nm, d in [('exp213_safe→222arm', EXP213_SAFE), ('exp213_priv→222arm', EXP213_PRIV)]:
        w = np.array(d['w']); e = B.eval_w(ctx, w, project=True)
        rows.append(full(w, nm))
        print(f'  {nm:20s} CV+proj {e["cv_proj"]:.4f} (exp213実測CV {d["cv"]:.3f}, LB {d["lb"]:.3f}) | pubLB+p {e["pub_proj"]:.3f} privLB+p {e["priv_proj"]:.3f}')
    w_base = np.array([0.374, 0.418, 0.308, 0.0, -0.10])
    rows.append(full(w_base, 'exp209_dropin(warp0)'))
    sse_base213safe = S.well_sse(G, np.array(EXP213_SAFE['w']))

    # ---------- (b) re-tuned: exp222 アームで最適化 ----------
    print('\n=== (b) 再最適(exp222 アーム) ===')
    w_free = S.affine_box(G, n, ARM, lo=None, hi=None); rows.append(full(w_free, 'affine_free_5arm'))
    w_priv = convex4_pers_opt(G, n); rows.append(full(w_priv, 'min_private(convex4+pers)'))

    Wg, cvg = convex_grid(G, n, step=0.025)
    pubg = np.array([CAL.model_rmse(w, mpub, rho) for w in Wg])
    privg = np.array([CAL.model_rmse(w, mpriv, rho) for w in Wg])
    w_pub = Wg[pubg.argmin()]; w_bal = Wg[(0.5 * pubg + 0.5 * privg).argmin()]
    rows.append(full(w_pub, 'min_public(anchored)'))
    rows.append(full(w_bal, 'balanced(pub+priv)'))

    # safe: 易井(<8, pf-well-rmse bin)harm ≤ +0.15, pers>=-0.10, min CV
    br0 = np.sqrt(G[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1))
    easy = br0 < 8.0
    rmse_base_easy = np.sqrt(S.well_sse(G, w_base)[easy].sum() / n[easy].sum())
    sse_all = np.einsum('pa,wab,pb->pw', Wg, G, Wg)
    easy_rmse = np.sqrt(np.maximum(sse_all[:, easy].sum(1), 0) / n[easy].sum())
    persw = Wg[:, IDX['pers']]
    ok = (easy_rmse <= rmse_base_easy + 0.15) & (persw >= -0.101)
    w_safe = Wg[np.where(ok, cvg, np.inf).argmin()]
    rows.append(full(w_safe, 'safe(易harm<+0.15,pers>=-0.10)'))

    # ---------- (2) hierarchical multi-stage ----------
    hres = []
    for r in np.arange(0.0, 1.01, 0.1):
        b1 = np.zeros(NA); b1[IDX['pf']] = 1 - r; b1[IDX['warp']] = r
        for s in np.arange(0.0, 1.01, 0.1):
            b2 = np.zeros(NA); b2[IDX['hgb']] = 1 - s; b2[IDX['cnn']] = s
            for pe in [0.0, -0.05, -0.10, -0.15]:
                for u in np.arange(0.0, 1.01, 0.1):
                    w = (1 - pe) * (u * b1 + (1 - u) * b2); w[IDX['pers']] = pe
                    hres.append((BL.cv_of(G, n, w)[0], w))
    hres.sort(key=lambda x: x[0])
    rows.append(full(hres[0][1], 'hierarchical((pf,warp)+(hgb,cnn))'))

    rdf = pd.DataFrame(rows)
    print('\n=== 全候補(projection 込み)===')
    print(rdf[['name', 'cv_raw', 'cv_proj', 'pub', 'priv']].round(4).to_string(index=False))

    # ---------- 推奨 2 枠(exp213 と同哲学: safe=頑健 / aggressive=min CV) ----------
    ops = {
        'exp213_safe→222arm(swap-only)': np.array(EXP213_SAFE['w']),
        'safe(易harm制約)': w_safe,
        'balanced': w_bal,
        'aggressive=min_private': w_priv,
    }
    print('\n=== 推奨操作点 ===')
    print('op                                weights(pf/hgb/cnn/warp/pers)        CV+proj  pubLB+p  privLB+p')
    rec = {}
    for nm, w in ops.items():
        e = B.eval_w(ctx, w, project=True); rec[nm] = e
        print(f'  {nm:30s} ({w[0]:.3f}/{w[1]:.3f}/{w[2]:.3f}/{w[3]:.3f}/{w[4]:+.2f})  {e["cv_proj"]:.4f}   {e["pub_proj"]:.3f}    {e["priv_proj"]:.3f}')

    # ---------- bootstrap: 各推奨 vs 純差替(exp213_safe→222arm) & vs exp213実測 ----------
    print('\n=== bootstrap 転移(vs 純差替 exp213_safe→222arm) ===')
    bt_out = {}
    for nm, w in ops.items():
        if nm.startswith('exp213_safe'):
            continue
        sse_w = S.well_sse(G, w)
        btw = S.boot_transfer(sse_w, sse_base213safe, n, group=None)
        btg = S.boot_transfer(sse_w, sse_base213safe, n, group=group)
        bt_out[nm] = (btw, btg)
        print(f'  {nm:26s} well Δ{btw["mean"]:+.4f} P{btw["p_improve"]:.3f} p95{btw["p95"]:+.3f} | group Δ{btg["mean"]:+.4f} P{btg["p_improve"]:.3f} p95{btg["p95"]:+.3f}')

    # ---------- strata ----------
    br = br0
    bins = [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]; bn = ['<8', '8-12', '12-18', '18-30', '>30']
    print('\nstrata(pf-well-rmse bin):  n   swap-only  safe    aggr')
    sse_swap = S.well_sse(G, np.array(EXP213_SAFE['w'])); sse_safe = S.well_sse(G, w_safe); sse_aggr = S.well_sse(G, w_priv)
    strata = []
    for (lo, hi), nm in zip(bins, bn):
        m = (br >= lo) & (br < hi)
        if m.sum() == 0:
            continue
        r_swap = np.sqrt(sse_swap[m].sum() / n[m].sum())
        r_safe = np.sqrt(sse_safe[m].sum() / n[m].sum())
        r_aggr = np.sqrt(sse_aggr[m].sum() / n[m].sum())
        strata.append((nm, int(m.sum()), r_swap, r_safe, r_aggr))
        print(f'  {nm:6s} {int(m.sum()):4d}  {r_swap:8.3f} {r_safe:7.3f} {r_aggr:7.3f}')

    # ---------- save ----------
    rdf.to_csv(os.path.join(HERE, 'candidates222.csv'), index=False)
    pd.DataFrame([dict(name=k, **{x: rec[k][x] for x in ('cv_raw', 'cv_proj', 'pub_proj', 'priv_proj')},
                       w=list(np.round(ops[k], 4))) for k in ops]).to_csv(
        os.path.join(HERE, 'final_ops222.csv'), index=False)

    # ======================= 図 =======================
    fig = plt.figure(figsize=(16, 10))
    # (1) 相関ヒートマップ
    ax = fig.add_subplot(2, 3, 1)
    im = ax.imshow(rho, vmin=0.4, vmax=1.0, cmap='RdYlBu_r')
    ax.set_xticks(range(NA)); ax.set_yticks(range(NA)); ax.set_xticklabels(ARM, rotation=45); ax.set_yticklabels(ARM)
    for i in range(NA):
        for j in range(NA):
            ax.text(j, i, f'{rho[i,j]:.2f}', ha='center', va='center', fontsize=8)
    ax.set_title('残差相関 ρ (exp222 arms)'); plt.colorbar(im, ax=ax, fraction=0.046)
    # (2) Pareto pub vs priv
    ax = fig.add_subplot(2, 3, 2)
    ax.scatter(pubg, privg, s=3, c=cvg, cmap='viridis', alpha=0.3)
    for nm, w in ops.items():
        ax.scatter(CAL.model_rmse(w, mpub, rho), CAL.model_rmse(w, mpriv, rho), s=90, marker='*',
                   edgecolor='k', label=nm, zorder=5)
    ax.set_xlabel('推定 public LB (raw)'); ax.set_ylabel('推定 private=honest CV (raw)')
    ax.set_title('Pareto: public vs private'); ax.legend(fontsize=6); ax.grid(alpha=0.3)
    # (3) arm CV 比較 exp213 vs exp222
    ax = fig.add_subplot(2, 3, 3)
    x = np.arange(NA); wd = 0.38
    ax.bar(x - wd/2, [exp213_cv[a] for a in ARM], wd, label='exp213 arm CV')
    ax.bar(x + wd/2, arm_cv, wd, label='exp222 arm CV')
    ax.set_xticks(x); ax.set_xticklabels(ARM); ax.set_ylim(7, 16); ax.legend(fontsize=8)
    ax.set_title('アーム standalone CV: exp213→exp222'); ax.grid(alpha=0.3, axis='y')
    # (4) 操作点 CV/LB
    ax = fig.add_subplot(2, 3, 4)
    names = list(ops.keys()); xx = np.arange(len(names)); wd = 0.28
    ax.bar(xx - wd, [rec[k]['cv_proj'] for k in names], wd, label='honest CV+proj(=private)')
    ax.bar(xx, [rec[k]['priv_proj'] for k in names], wd, label='privLB(anchored)')
    ax.bar(xx + wd, [rec[k]['pub_proj'] for k in names], wd, label='pubLB(anchored)')
    ax.axhline(EXP213_SAFE['lb'], color='green', ls='--', lw=1, label='exp213 safe 実LB 7.348')
    ax.set_xticks(xx); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=6)
    ax.set_ylim(6.3, 8.0); ax.set_title('操作点別 CV/推定LB'); ax.legend(fontsize=6); ax.grid(alpha=0.3, axis='y')
    # (5) strata
    ax = fig.add_subplot(2, 3, 5)
    sn = [s[0] for s in strata]; sx = np.arange(len(sn))
    ax.bar(sx - 0.25, [s[2] for s in strata], 0.25, label='swap-only(exp213 w)')
    ax.bar(sx, [s[3] for s in strata], 0.25, label='safe')
    ax.bar(sx + 0.25, [s[4] for s in strata], 0.25, label='aggressive')
    for i, s in enumerate(strata):
        ax.text(i, max(s[2], s[3], s[4]) + 0.3, f'n={s[1]}', ha='center', fontsize=7)
    ax.set_xticks(sx); ax.set_xticklabels(sn); ax.set_title('層別 RMSE'); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis='y')
    # (6) bootstrap dist: aggressive vs swap-only
    ax = fig.add_subplot(2, 3, 6)
    rng = np.random.default_rng(0); gv = group; pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]; U = len(pool)
    dd = []
    for _ in range(3000):
        pick = rng.integers(0, U, U); slc = np.concatenate([pool[p] for p in pick]); nn = n[slc].sum()
        dd.append(np.sqrt(sse_aggr[slc].sum() / nn) - np.sqrt(sse_swap[slc].sum() / nn))
    ax.hist(dd, bins=60, color='steelblue', alpha=0.8); ax.axvline(0, color='r', lw=1)
    ax.axvline(np.mean(dd), color='k', ls='--', lw=1, label=f'mean {np.mean(dd):+.3f}')
    ax.set_title(f'group-boot Δ(aggr−swap-only)\nP(改善)={np.mean(np.array(dd)<0):.3f}')
    ax.set_xlabel('Δ pooled RMSE'); ax.legend(fontsize=8)

    fig.suptitle(f'exp222 — pf=exp219(cseg) ⊕ hgb=exp218(CB) 差替: aggressive honest CV {rec["aggressive=min_private"]["cv_proj"]:.3f} '
                 f'(exp213 safe 7.640 / LB 7.348)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    figp = os.path.join(HERE, 'exp222_search.png')
    fig.savefig(figp, dpi=110); print('\nsaved', figp, '/ candidates222.csv / final_ops222.csv')


if __name__ == '__main__':
    main()
