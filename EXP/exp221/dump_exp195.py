"""exp221 — exp195(K16-spline+kernel kNN + adaptive κ)の honest(nested-LOO κ)per-well 予測を dump。

build_gram11 が arm10=k16 として使う。exp195 の run_cv を per-well pred を出す形で再現し、
  pred_h = cumsum(κ_honest[bin][seg] * g_pred)   # 対象井を field/κ 双方から除外 = leak-free
  R0     = tvt[s+1:] - tvt[s]                     # 真の累積TVT変化(anchor=tvt[s] は Gram で相殺)
を well 名 keyed で npz 保存する。residual r_k16 = pred_h − R0 = exp195 の honest error。
pooled √(mean(r_k16²)) が exp195 の 9.7766 と一致すれば忠実。
"""
import os
import sys
import glob
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp195'))
import exp195_k16_spline_knn_cv as X   # noqa: E402

OUT = os.path.join(HERE, 'exp195_honest_preds.npz')


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(X.DATA, 'train', '*__horizontal_well.csv')))
    train = []
    for i, fp in enumerate(files):
        wd = X.load_well(fp, need_true=True)
        wd['wi'] = i
        wd['c'] = X.fit_spline_c(wd)
        train.append(wd)
    field = X.build_field(train)
    print(f'[load] wells={len(train)} field_pts={len(field)} ({time.time()-t0:.1f}s)')

    # per-well contributions (exp195 run_cv と同一)
    A_full = np.zeros((X.NBIN, X.NBIN)); y_full = np.zeros(X.NBIN)
    per = []
    for wd in train:
        A_w = np.zeros((X.NBIN, X.NBIN)); y_w = np.zeros(X.NBIN)
        g_pred = dd_pred = None
        for R in X.KAPPA_REGIMES:
            Dh, dd = X.kernel_knn(field, wd['wi'], wd['mid'], min_dist=R)
            g = wd['ndz'] + (Dh * wd['proj'])[wd['segid']]
            g = np.where(np.abs(wd['proj'][wd['segid']]) < X.GATE, 0.0, g)
            bstep = np.digitize(dd, X.KBINS[1:-1])[wd['segid']]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(X.NBIN)])
            A_w += G.T @ G; y_w += G.T @ wd['R0']
            if R == 0.0:
                g_pred, dd_pred = g, dd
        A_full += A_w; y_full += y_w
        per.append((wd, A_w, y_w, g_pred, dd_pred))
    print(f'[fit ] per-well contributions done ({time.time()-t0:.1f}s)')

    # honest per-well prediction (nested-LOO κ)
    names, preds, r0s, sse, ntot = [], [], [], 0.0, 0
    for wd, A_w, y_w, g_pred, dd_pred in per:
        binid = np.digitize(dd_pred, X.KBINS[1:-1])
        kap_h = X.solve_kappa(A_full - A_w, y_full - y_w)
        pred_h = np.cumsum(kap_h[binid][wd['segid']] * g_pred).astype(np.float64)
        r0 = wd['R0'].astype(np.float64)
        name = os.path.basename(files[wd['wi']]).split('__')[0]
        names.append(name); preds.append(pred_h); r0s.append(r0)
        e = pred_h - r0
        sse += float(np.sum(e ** 2)); ntot += len(e)
    pooled = float(np.sqrt(sse / ntot))
    print(f'[pred] pooled honest RMSE = {pooled:.4f}  (exp195 target 9.7766)  n_eval={ntot}')
    assert abs(pooled - 9.7766) < 5e-3, f'k16 honest pooled {pooled} != 9.7766'

    np.savez(OUT, wells=np.array(names),
             pred_h=np.array(preds, dtype=object), R0=np.array(r0s, dtype=object))
    print(f'[save] {OUT}  ({len(names)} wells, {time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
