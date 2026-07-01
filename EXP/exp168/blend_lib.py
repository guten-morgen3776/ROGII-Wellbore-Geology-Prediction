"""
exp168 — per-well ブレンド解析の土台ライブラリ。

exp166/per_well.csv に保存された per-well Gram[7,7] を読み込み、
**PF を一切再実行せず**に「4 PF arm {base,t8,combined,kde} の任意の per-well 凸ブレンドの
honest 773 pooled RMSE」を解析的に計算する。

核心:
  arm 残差 r_a = pred_a - true。Gram[a,b] = Σ_pts r_a·r_b。
  → per-well 重み w(Σw=1) のブレンド予測 p = Σ w_a p_a の SSE は
       SSE_well(w) = Σ_pts (Σ_a w_a r_a)^2 = w^T G_well w
     真値に依存しない量で書ける → 全ブレンド空間を Gram だけで探索可能。
  → leak-free な arm 不一致信号:
       D_ab = g_aa + g_bb - 2 g_ab = Σ_pts (p_a - p_b)^2   (真値が相殺=leak-free)
       S_ab = se_a - se_b        = Σ_pts (p_a - p_b)        (符号付き=leak-free)
     se_a 単体(=Σ r_a, 真値含む)は LEAKY なので gate 特徴には使わない。

ARM index(exp166 と同一): 0 base, 1 t8, 2 combined, 3 kde, 4 beam, 5 pers, 6 selector
本 exp は 0..3(4 PF arm)のみ扱う(selector/beam/pers は除外, ユーザ指示)。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP166 = os.path.abspath(os.path.join(HERE, '..', 'exp166'))
PER_WELL = os.path.join(EXP166, 'per_well.csv')

ARMS7 = ['base', 't8', 'combined', 'kde', 'beam', 'pers', 'selector']
PF_ARMS = ['base', 't8', 'combined', 'kde']   # 本 exp が扱う 4 arm
PF_IDX = [0, 1, 2, 3]
NPF = 4


def load():
    """per_well.csv を読み, 解析に必要な配列群を返す。

    返り値 dict:
      wid (W,) str, n (W,) int, code (W,), z_span (W,), fold (W,)
      G  (W,4,4)  per-well Gram(4 PF arm 部分行列, 対称)
      se (W,4)    Σ r_a   (LEAKY; between/within 分解と oracle 検算のみに使用)
      Ntot scalar 総点数
    """
    df = pd.read_csv(PER_WELL)
    W = len(df)
    wid = df['wid'].astype(str).values
    n = df['n'].astype(np.int64).values
    code = df['code'].astype(np.int64).values
    z_span = df['z_span'].astype(np.float64).values
    fold = df['fold'].astype(np.int64).values

    # full 7x7 Gram を組み立て(上三角 g_i_j から対称化)→ 4x4 部分を取る
    G = np.zeros((W, NPF, NPF), np.float64)
    for i in range(NPF):
        for j in range(i, NPF):
            col = f'g_{i}_{j}'
            v = df[col].astype(np.float64).values
            G[:, i, j] = v
            G[:, j, i] = v
    se = np.stack([df[f'se_{a}'].astype(np.float64).values for a in PF_ARMS], axis=1)  # (W,4)
    return dict(wid=wid, n=n, code=code, z_span=z_span, fold=fold,
                G=G, se=se, W=W, Ntot=int(n.sum()))


# ----------------------------------------------------------------------------- pooled RMSE
def well_sse(G, w):
    """per-well SSE = w^T G w。
    w: (4,) 全井共通、または (W,4) per-well。返り (W,)。"""
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)


def pooled_rmse(G, n, w):
    """ブレンド重み w(共通 or per-well)の honest pooled RMSE。"""
    sse = well_sse(G, w)
    return float(np.sqrt(sse.sum() / n.sum()))


def arm_pooled(G, n, a):
    """単一 arm a の pooled RMSE。"""
    return float(np.sqrt(G[:, a, a].sum() / n.sum()))


def arm_well_rmse(G, n, a):
    """単一 arm a の per-well RMSE (W,)。"""
    return np.sqrt(G[:, a, a] / np.maximum(n, 1))


# ------------------------------------------------------------------- leak-free 特徴 (Gram)
def leakfree_features(D):
    """per-well leak-free 特徴 dict を返す。全て真値非依存。

    - rms_a   : arm a の per-point RMS(=その arm の自己 SSE/n。真値依存だが gate には使わない=参考)
    - dis_ab  : sqrt(D_ab / n) = arm 間 RMS 不一致 (leak-free)。a<b の 6 ペア。
    - sdis_ab : (se_a - se_b)/n = arm 間 平均符号差 (leak-free)。
    - spread  : sqrt(Σ_{a} D(a, centroid)/n) 的な総合不一致(4 arm の点毎分散の RMS)。
    """
    G, n, se = D['G'], D['n'], D['se']
    n = np.maximum(n, 1)
    feats = {}
    # arm 間 RMS 不一致
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for a, b in pairs:
        Dab = G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]    # Σ(p_a-p_b)^2
        feats[f'dis_{PF_ARMS[a]}_{PF_ARMS[b]}'] = np.sqrt(np.maximum(Dab, 0) / n)
        feats[f'sdis_{PF_ARMS[a]}_{PF_ARMS[b]}'] = (se[:, a] - se[:, b]) / n
    # 4 arm の点毎分散 RMS(=どの井で arm がばらけるか): mean over arms of pairwise → use trace form
    # Var = (1/4)Σ_a (p_a - mean)^2 を点ごとに足した Σ。 = (1/4)[Σ_a g_aa - (1/4)Σ_{a,b} g_ab]... 真値依存。
    # 代わりに leak-free な「4 arm 散らばり」: Σ_{a<b} D_ab / (4*n) の sqrt。
    tot = np.zeros(len(n))
    for a, b in pairs:
        tot += G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
    feats['spread4'] = np.sqrt(np.maximum(tot, 0) / (NPF * n))   # 全 arm 総合不一致(leak-free)
    return feats


# ----------------------------------------------------------------------- oracle (要 truth)
def best_single_arm(G, n):
    """per-well で SSE 最小の単一 arm index (W,) と、その採用時 pooled RMSE。"""
    diag = np.stack([G[:, a, a] for a in range(NPF)], axis=1)   # (W,4)
    best = diag.argmin(axis=1)
    sse = diag[np.arange(len(n)), best]
    return best, float(np.sqrt(sse.sum() / n.sum()))


def _simplex_qp(Gw, ridge=1e-10, n_restart=4):
    """min w^T Gw w  s.t. w>=0, sum w =1。4 次元の小 QP。
    候補集合 = {各初期値からの SLSQP 解, 全頂点, 重心} を真の f(=ridge 無し)で評価し最小を返す。
    → 頂点も候補に含むので oracle 凸解は必ず best-single-arm 以下になることを保証。"""
    from scipy.optimize import minimize
    k = Gw.shape[0]
    Gr = Gw + ridge * np.eye(k)

    def f_true(w):
        return float(w @ Gw @ w)

    def f(w):
        return float(w @ Gr @ w)

    def g(w):
        return 2 * Gr @ w

    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0,
             'jac': lambda w: np.ones(k)}]
    bnds = [(0.0, 1.0)] * k
    cands = []
    inits = [np.full(k, 1.0 / k)]
    for a in range(k):
        e = np.zeros(k); e[a] = 1.0
        inits.append(e); cands.append(e)        # 頂点を候補に
    cands.append(np.full(k, 1.0 / k))           # 重心を候補に
    for w0 in inits[:1 + n_restart]:
        try:
            r = minimize(f, w0, jac=g, bounds=bnds, constraints=cons,
                         method='SLSQP', options={'maxiter': 300, 'ftol': 1e-13})
            if r.success:
                w = np.clip(r.x, 0, None); s = w.sum()
                if s > 0:
                    cands.append(w / s)
        except Exception:
            pass
    return min(cands, key=f_true)


def oracle_blend(G, n, ridge=1e-9):
    """per-well 最適凸ブレンド(simplex QP)。返り weights (W,4), pooled RMSE。"""
    W = G.shape[0]
    weights = np.zeros((W, NPF))
    for i in range(W):
        weights[i] = _simplex_qp(G[i], ridge=ridge)
    return weights, pooled_rmse(G, n, weights)


def global_blend(G, n, ridge=1e-9):
    """全井共通の最適凸ブレンド w*(Σ_w G_w 上の simplex QP)。leak-free・deployable。"""
    Gsum = G.sum(axis=0)
    w = _simplex_qp(Gsum, ridge=ridge)
    return w, pooled_rmse(G, n, w)


if __name__ == '__main__':
    D = load()
    print(f'wells={D["W"]}  pts={D["Ntot"]}')
    for a in range(NPF):
        print(f'  {PF_ARMS[a]:9s} pooled={arm_pooled(D["G"], D["n"], a):.4f}')
    # 健全性: persistence(arm5) を直接組めないが base 一致を確認
    assert abs(arm_pooled(D['G'], D['n'], 0) - 10.7248) < 1e-3, 'base pooled mismatch'
    print('base pooled OK (=10.7248, exp166/exp160 一致)')
