"""
exp178 — 較正済み LB 推定 = anchored-correlation モデル。

exp175 の逆推定は PF系アンカーに fit されており batch(HGB/CNN)arm に対し楽観バイアス
(hgb を 8.15 と予測、実 8.853)。より頑健な推定として、各アームの **観測 LB** を public での
marginal RMSE とし、cross 項は **full-773 残差相関 ρ_ab(安定・幾何/手法由来)** を使う:

  LB_blend² = Σ_ab w_a w_b · ρ_ab · LB_a · LB_b        (w=e_a で LB_blend=LB_a を厳密再現)

- ρ_ab は my Gram(3,783,989点 exact)から: C_ab=Σ r_a r_b/Σn, ρ_ab=C_ab/(CV_a·CV_b)。
- public marginal LB_a = 観測 (pf 8.593 / hgb 8.853 / cnn 9.158 / pers 15.883)。
- private marginal(2軸, [[exp175]] §実務含意): pf は favorable draw が消え **CV へ回帰**(9.778)、
  hgb は UK spatial shift 継続で **LB 水準**(8.853)、cnn 中立(~9.21)、pers 中立(15.91)。
- 検証: exp152(stack LB8.399 ⊕ cnn LB9.158, ρ0.767, 0.75/0.25)→ 本モデル 8.19 vs 観測 8.160(+0.03)。

CV(w) は Gram の wᵀGw で exact(private の最良近似だが hgb spatial 楽観を含む点に注意)。
projection は非線形なので blend に適用後の CV 実測 delta を 1:1 で LB にも乗せる(exp094/152 実績)。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend178 as BL
import lb_estimate as LBE

ARM = BL.ARM_NAMES   # ['pf','hgb','cnn','pers']
# 観測 public LB(cnn=exp176 treat_r31 の実提出 LB 9.107; exp137 refined31 の 9.158 でない)
LB_PUB = dict(pf=8.593, hgb=8.853, cnn=9.107, pers=15.883)
# 2軸 private marginal(pf=CV回帰 / hgb=LB水準 / cnn=中立(CV≈LB) / pers=中立)
LB_PRIV = dict(pf=9.778, hgb=8.853, cnn=9.208, pers=15.910)


def corr_and_cv(G, n):
    """full-773: CV_a, 相関 ρ_ab を返す。"""
    C = G.sum(axis=0) / n.sum()          # (K,K) point-pooled cross-mean of residual products
    cv = np.sqrt(np.diag(C))
    rho = C / np.outer(cv, cv)
    return cv, rho, C


def model_rmse(w, marg, rho):
    w = np.asarray(w, float); m = np.asarray(marg, float)
    M = np.outer(m, m) * rho
    return float(np.sqrt(max(w @ M @ w, 0.0)))


def validate_exp152():
    """anchored-corr モデルが exp152(stack⊕cnn)の観測 LB 8.160 を再現するか。"""
    # stack LB 8.399, cnn LB 9.158, ρ=0.767 (exp152 report), w=(0.75,0.25)
    m = np.array([8.399, 9.158]); rho = np.array([[1, 0.767], [0.767, 1]])
    w = np.array([0.75, 0.25])
    pred = model_rmse(w, m, rho)
    print(f'[validate] exp152 stack⊕cnn: model LB={pred:.3f}  observed 8.160  (Δ{pred-8.160:+.3f})')


if __name__ == '__main__':
    A = BL.assemble_arms()
    G, n, wid = BL.build_gram(A)
    cv, rho, C = corr_and_cv(G, n)
    print('=== full-773 arm CV & residual correlation ρ ===')
    print('CV:', {a: round(float(cv[i]), 3) for i, a in enumerate(ARM)})
    print('ρ matrix:')
    print(pd.DataFrame(rho, index=ARM, columns=ARM).round(3).to_string())
    validate_exp152()

    mpub = np.array([LB_PUB[a] for a in ARM])
    mpriv = np.array([LB_PRIV[a] for a in ARM])

    # sanity: pure arms reproduce their anchors
    print('\n=== pure-arm reproduction (model must equal anchor) ===')
    for i, a in enumerate(ARM):
        e = np.zeros(4); e[i] = 1
        print(f'  {a:5s} pubLB model={model_rmse(e, mpub, rho):.3f} (anchor {LB_PUB[a]}) | '
              f'privLB model={model_rmse(e, mpriv, rho):.3f} (anchor {LB_PRIV[a]}) | CV={cv[i]:.3f}')

    # grid search (convex pf/hgb/cnn + pers shrink)
    def grid():
        step = 0.02; ks = int(round(1 / step))
        for pe in [0.0, -0.05, -0.10, -0.15, -0.20]:
            for i in range(ks + 1):
                for j in range(ks + 1 - i):
                    k = ks - i - j
                    a, b, c = i / ks, j / ks, k / ks
                    yield (a * (1 - pe), b * (1 - pe), c * (1 - pe), pe)

    rows = []
    for w in grid():
        sse = np.einsum('a,wab,b->w', np.array(w), G, np.array(w))
        cvw = float(np.sqrt(max(sse.sum(), 0) / n.sum()))
        rows.append(dict(pf=w[0], hgb=w[1], cnn=w[2], pers=w[3], cv=cvw,
                         pub=model_rmse(w, mpub, rho), priv=model_rmse(w, mpriv, rho)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, 'calib_grid.csv'), index=False)

    print('\n=== extremes (anchored-corr model) ===')
    for lab, key in [('min public LB', 'pub'), ('min private LB (2-axis)', 'priv'),
                     ('min 773 CV', 'cv')]:
        r = df.loc[df[key].idxmin()]
        print(f'  {lab:26s}: w=({r.pf:.3f}/{r.hgb:.3f}/{r.cnn:.3f}/{r.pers:+.2f}) '
              f'pubLB={r.pub:.3f} privLB={r.priv:.3f} CV={r.cv:.3f}')

    # Pareto: public vs private
    P = df.sort_values(['pub', 'priv'])
    front = []; best = np.inf
    for _, r in P.iterrows():
        if r.priv < best - 1e-6:
            front.append(r); best = r.priv
    print(f'\n=== Pareto (public vs private), {len(front)} pts ===')
    print(f'{"pf":>6}{"hgb":>6}{"cnn":>6}{"pers":>6}{"pubLB":>8}{"privLB":>8}{"CV":>8}')
    for r in front:
        print(f'{r.pf:6.3f}{r.hgb:6.3f}{r.cnn:6.3f}{r.pers:+6.2f}{r.pub:8.3f}{r.priv:8.3f}{r.cv:8.3f}')
    pd.DataFrame(front).to_csv(os.path.join(HERE, 'calib_pareto.csv'), index=False)
