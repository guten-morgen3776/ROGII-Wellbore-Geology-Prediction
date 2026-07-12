"""
exp226 追検: 制約付き HMM 追加(exp222 比率固定, 1DOF=α_HMM のみ)の nested transfer 検証。
full 再最適は anti-transfer(⑤ OOS≈0)。1DOF なら OOS で残るかを確認 = 実採用値。raw CV(proj は~定数dproj)。
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimize226 as O   # setup / w6 / EXP222_SAFE / EXP222_PRIV / cvraw

A, G, n, wid, geom, R, boot = O.setup()
S = O.S


def cadd(w5, a):
    """exp222 5arm を (1-a) 倍 + hmm=a(比率固定, Σ=1)。"""
    return O.w6(tuple((1 - a) * np.array(w5)), a)


def cvr(Gsub, nsub, w):
    return float(np.sqrt(np.einsum('a,wab,b->w', w, Gsub, w).sum() / nsub.sum()))


folds = S.make_folds(wid, kind='group', K=5)
GRID = np.arange(0.0, 0.401, 0.01)

for nm, w5 in [('safe', O.EXP222_SAFE), ('private', O.EXP222_PRIV)]:
    base_full = cvr(G, n, cadd(w5, 0.0))
    # in-sample 最適 α(full data)
    a_star = min(GRID, key=lambda a: cvr(G, n, cadd(w5, a)))
    ins = cvr(G, n, cadd(w5, a_star))
    # nested: fit α on train folds, eval holdout
    sse = cnt = 0.0; alist = []
    for f in range(5):
        tr = np.where(folds != f)[0]; ho = np.where(folds == f)[0]
        a_tr = min(GRID, key=lambda a: cvr(G[tr], n[tr], cadd(w5, a)))
        alist.append(a_tr)
        w = cadd(w5, a_tr)
        s = np.einsum('a,wab,b->w', w, G[ho], w)
        sse += s.sum(); cnt += n[ho].sum()
    oos = float(np.sqrt(sse / cnt))
    # 固定 α=0.16 を OOS 評価(=in-sample, 固定重みは過学習なし)
    fix16 = cvr(G, n, cadd(w5, 0.16))
    print(f'[{nm}] base(α0) raw {base_full:.4f} | in-sample最適 {ins:.4f}(α*={a_star:.2f}) | '
          f'nested OOS {oos:.4f}(Δ{oos-base_full:+.4f}, α_folds={[round(x,2) for x in alist]}) | 固定α0.16 {fix16:.4f}')

# well-bootstrap: 固定 α=0.16(safe) vs base, raw
print('\n=== well-bootstrap: 制約付き追加(safe, α=0.16) vs exp222 safe(α=0) ===')
ws = cadd(O.EXP222_SAFE, 0.0); wx = cadd(O.EXP222_SAFE, 0.16)
sse_s = np.einsum('a,wab,b->w', ws, G, ws); sse_x = np.einsum('a,wab,b->w', wx, G, wx)
W = len(n); rng = np.random.RandomState(2); d = np.empty(3000); nf = n.astype(float)
for b in range(3000):
    idx = rng.randint(0, W, W)
    d[b] = np.sqrt(sse_x[idx].sum() / nf[idx].sum()) - np.sqrt(sse_s[idx].sum() / nf[idx].sum())
print(f'  Δ mean {d.mean():+.4f}, CI95 [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}], P(改善)={float((d<0).mean()):.3f}')

# tail集中: per-well SSE 削減
red = sse_s - sse_x; order = np.argsort(-red)
for tk in (10, 30):
    print(f'  top{tk}井 が SSE削減の {100*red[order[:tk]].sum()/red.sum():.0f}% | 改善井 {int((red>0).sum())}/{W} ({100*(red>0).mean():.0f}%)')
