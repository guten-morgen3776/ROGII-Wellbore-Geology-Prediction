"""
exp226 — exp222 本線5アーム(pf=exp219 / hgb=exp218CB / cnn=exp176 / warp=exp207 / pers)に
HMM(exp223, CPU版OOF)を6本目のアームとして追加し、多アーム再最適化。

判断軸 = honest 773 CV(+ exp094 projection deg4/raw_w0.30, exp222と同一)。
出力: ① exp222 baseline 再現(7.640/7.572) ② HMM arm CV + 残差相関 ③ 制約付き追加(1DOF, 頑健)
④ full 再最適(convex5+pers) ⑤ nested group-5fold で transfer 検証([[exp210]]/[[exp222]] anti-transfer 警戒)。

HMM は提出でGPU版を使うが CV等価([[exp224]] Δ+0.006)ゆえローカル最適化は CPU版 OOF で行う。

  EXP/exp008/.venv/bin/python EXP/exp226/optimize226.py
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp222'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp213'))
import blend222 as B222
import strategies213 as S
BL = B222.BL
CAL = B222.CAL
import lb_estimate as LBE  # noqa

ARM6 = ['pf', 'hgb', 'cnn', 'warp', 'pers', 'hmm']
HMM_OOF = os.path.join(ROOT, 'EXP', 'exp223', 'cv773_hmm.npz')
EXP222_SAFE = (0.22, 0.495, 0.22, 0.165, -0.10)      # pf/hgb/cnn/warp/pers, exp213=exp222 safe, CV+proj 7.640
EXP222_PRIV = (0.1725, 0.5175, 0.23, 0.23, -0.15)    # private, CV+proj 7.572


def assemble6():
    A5 = B222.assemble()                              # 5 arms (pf/hgb/cnn/warp/pers) + parts
    well, target = A5['well'], A5['target']
    z = np.load(HMM_OOF, allow_pickle=True)
    well_h = np.repeat(z['wid'].astype(str), z['n'])
    assert np.array_equal(well_h, well), 'exp223 HMM well 順が exp034 canonical と不一致'
    hmm = (z['hmm'].astype(np.float64) - z['true'].astype(np.float64)) + target   # delta = pred - last
    arms = dict(A5['arms']); arms['hmm'] = hmm
    return dict(well=well, target=target, arms=arms, parts=A5['parts'])


def setup():
    A = assemble6()
    BL.ARM_NAMES = ARM6                                # monkeypatch: build_gram/eval_point を 6 アームに
    S.ARM = ARM6; S.IDX = {a: i for i, a in enumerate(ARM6)}; S.NA = len(ARM6)
    G, n, wid = BL.build_gram(A)
    geom = BL.load_geom(A['well'])
    R, boot = LBE.load_recon()
    return A, G, n, wid, geom, R, boot


def cvraw(G, n, w):
    return BL.cv_of(G, n, w)[0]


def cvproj(A, geom, R, boot, w):
    res = BL.eval_point(A, w, geom=geom, project=True, deg=4, raw_w=0.30, R=R, boot=boot)
    return res['cv']


def w6(w5, hmm=0.0):
    return np.array(list(w5) + [hmm], float)


def convex5_pers_opt(G, n, arms5=('pf', 'hgb', 'cnn', 'warp', 'hmm'), lo=0.0, hi=0.9):
    w5 = S.affine_box(G, n, list(arms5), lo=lo, hi=hi)
    conv = np.array([w5[S.IDX[a]] for a in arms5])
    best = None
    for pe in np.arange(0.0, -0.301, -0.01):
        c = conv / conv.sum() * (1 - pe)
        w = np.zeros(S.NA)
        for a, cc in zip(arms5, c):
            w[S.IDX[a]] = cc
        w[S.IDX['pers']] = pe
        cr = cvraw(G, n, w)
        if best is None or cr < best[0]:
            best = (cr, w.copy())
    return best[1]


def main():
    A, G, n, wid, geom, R, boot = setup()
    tgt = A['target']

    # ---- ① baseline 再現(HMM=0) ----
    print('=== ① exp222 baseline 再現(HMM weight=0) ===')
    for nm, w5, ref in [('safe', EXP222_SAFE, 7.640), ('private', EXP222_PRIV, 7.572)]:
        w = w6(w5, 0.0)
        print(f'  {nm:8s} raw {cvraw(G,n,w):.4f}  +proj {cvproj(A,geom,R,boot,w):.4f}  (exp222実測 {ref})')

    # ---- ② arm CV + 残差相関 ----
    print('\n=== ② arm honest CV + 残差相関 ρ ===')
    arm_cv = {a: cvraw(G, n, np.eye(6)[i]) for i, a in enumerate(ARM6)}
    print('  ', {a: round(v, 3) for a, v in arm_cv.items()})
    D = np.column_stack([A['arms'][a] - tgt for a in ARM6])
    rho = np.corrcoef(D.T)
    print(pd.DataFrame(rho, index=ARM6, columns=ARM6).round(3).to_string())
    print('  → HMM の対他アーム ρ:', {a: round(rho[5, i], 3) for i, a in enumerate(ARM6) if a != 'hmm'})

    # ---- ③ 制約付き追加(1DOF: safe/private を (1-α) 倍 + hmm=α) ----
    print('\n=== ③ 制約付き HMM 追加(既存比率固定, 1DOF sweep) ===')
    for nm, w5, base in [('safe', EXP222_SAFE, 7.640), ('private', EXP222_PRIV, 7.572)]:
        best = (0.0, 1e9, None)
        for a in np.arange(0.0, 0.6001, 0.01):
            w = w6(tuple((1 - a) * np.array(w5)), a)
            c = cvproj(A, geom, R, boot, w)
            if c < best[1]:
                best = (a, c, w)
        print(f'  {nm:8s} base {base} -> +proj {best[1]:.4f} (α_HMM={best[0]:.2f}, Δ{best[1]-base:+.4f})')
        if nm == 'safe':
            w_add_safe = best[2]

    # ---- ④ full 再最適(convex5{pf,hgb,cnn,warp,hmm}+pers) ----
    print('\n=== ④ full 再最適(convex5+pers) ===')
    w_ropt = convex5_pers_opt(G, n)
    print('  weights', {a: round(w_ropt[i], 3) for i, a in enumerate(ARM6)})
    print(f'  raw {cvraw(G,n,w_ropt):.4f}  +proj {cvproj(A,geom,R,boot,w_ropt):.4f}')
    # HMM抜き再最適(pf/hgb/cnn/warp+pers)= exp222 の re-opt(基準)
    w_no = convex5_pers_opt(G, n, arms5=('pf', 'hgb', 'cnn', 'warp'))
    print(f'  [HMM抜き再最適] raw {cvraw(G,n,w_no):.4f}  +proj {cvproj(A,geom,R,boot,w_no):.4f}')

    # ---- ⑤ nested group-5fold transfer(fit per fold, eval holdout, raw CV) ----
    print('\n=== ⑤ nested group-5fold transfer(raw CV, OOS) ===')
    folds = S.make_folds(wid, kind='group', K=5)
    def oos(fit_fn):
        sse = 0.0; cnt = 0.0
        for f in range(5):
            tr = np.where(folds != f)[0]; ho = np.where(folds == f)[0]
            w = fit_fn(G[tr], n[tr])
            s = np.einsum('a,wab,b->w', w, G[ho], w)
            sse += s.sum(); cnt += n[ho].sum()
        return float(np.sqrt(sse / cnt))
    oos_safe = oos(lambda g, nn: w6(EXP222_SAFE, 0.0))                 # 固定 exp222 safe(hmm=0)
    oos_no = oos(lambda g, nn: convex5_pers_opt(g, nn, arms5=('pf', 'hgb', 'cnn', 'warp')))  # HMM抜き再最適
    oos_hmm = oos(lambda g, nn: convex5_pers_opt(g, nn))              # HMM込み再最適
    print(f'  OOS: exp222_safe固定(hmm=0) {oos_safe:.4f} | 再最適HMM抜き {oos_no:.4f} | 再最適HMM込み {oos_hmm:.4f}')
    print(f'       HMM込み再最適 の OOS 利得 vs safe固定 = {oos_hmm-oos_safe:+.4f} / vs HMM抜き再最適 = {oos_hmm-oos_no:+.4f}')

    # ---- ⑥ well-bootstrap: HMM込み(full再最適 w_ropt) vs exp222_safe ----
    print('\n=== ⑥ well-bootstrap Δ(HMM込み full再最適 − exp222_safe固定), raw ===')
    wsafe = w6(EXP222_SAFE, 0.0)
    sse_s = np.einsum('a,wab,b->w', wsafe, G, wsafe)
    sse_h = np.einsum('a,wab,b->w', w_ropt, G, w_ropt)
    W = len(n); rng = np.random.RandomState(0); Bn = 2000; d = np.empty(Bn)
    nf = n.astype(float)
    for b in range(Bn):
        idx = rng.randint(0, W, W)
        d[b] = np.sqrt(sse_h[idx].sum() / nf[idx].sum()) - np.sqrt(sse_s[idx].sum() / nf[idx].sum())
    print(f'  Δ mean {d.mean():+.4f}, CI95 [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}], P(改善)={float((d<0).mean()):.3f}')


if __name__ == '__main__':
    main()
