"""
exp211 独立検証 — blend_lib8 を一切使わず per_well8.csv から Gram を組み直し、
Blend C(9.7727)と winner(selector_decorr(0.35)+dis_decorr_combined+UK=9.5710)を
別コード経路で再現。leak-free 恒等式(gate 信号の Σd=0 で truth 相殺)も明示検算。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
df = pd.read_csv(os.path.join(HERE, 'per_well8.csv'))
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff', 'selector_decorr']
IDX = {a: i for i, a in enumerate(ARMS)}
NA = 8
W = len(df)
n = df['n'].to_numpy(np.int64)
Ntot = int(n.sum())

# --- Gram を独立に再構成 ---
Gw = np.zeros((W, NA, NA))
for i in range(NA):
    for j in range(i, NA):
        v = df[f'g_{i}_{j}'].to_numpy(float)
        Gw[:, i, j] = v; Gw[:, j, i] = v


def pooled(wv):
    """affine 重み wv(NA,) or (W,NA) の pooled RMSE を einsum なしで。"""
    if wv.ndim == 1:
        sse = np.array([wv @ Gw[k] @ wv for k in range(W)])
    else:
        sse = np.array([wv[k] @ Gw[k] @ wv[k] for k in range(W)])
    return float(np.sqrt(sse.sum() / Ntot)), sse


def vec(**kw):
    v = np.zeros(NA)
    for a, x in kw.items():
        v[IDX[a]] = x
    return v


# --- 単一 arm parity ---
print('=== 単一 arm parity(exp169/exp201 期待値)===')
exp = dict(base=10.7248, combined=10.5195, beam=15.6972, selector=10.1683,
           pers=15.9099, uk=10.6217, stiff=11.0844)
for a in ARMS:
    p, _ = pooled(vec(**{a: 1.0}))
    tag = f'(expect {exp[a]})' if a in exp else ''
    print(f'  {a:16s} = {p:.4f} {tag}')

# --- leak-free 恒等式: gate 信号は Σd=0 ゆえ truth 相殺 ---
decorr = vec(base=0.65, stiff=0.35)                 # exp201 decorr blend
comb = vec(combined=1.0)
d_bc = vec(base=1.0) - comb                          # dis_base_combined の方向
d_dc = decorr - comb                                 # dis_decorr_combined の方向
print('\n=== leak-free 検算(gate 方向の Σd)===')
print(f'  Σ(base-combined)      = {d_bc.sum():+.1e}  (0 なら truth 相殺)')
print(f'  Σ(decorr-combined)    = {d_dc.sum():+.1e}')


def dis_signal(dvec):
    Dab = np.array([dvec @ Gw[k] @ dvec for k in range(W)])
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


sig_bc = dis_signal(d_bc)
sig_dc = dis_signal(d_dc)

# --- fold(tw: typewell-group rank mod 5)---
grp = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv'))[['wid', 'typewell_group']]
grp['wid'] = grp['wid'].astype(str)
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
group = np.array([gmap.get(str(w_), -1) for w_ in df['wid'].astype(str)])
groups = sorted(set(int(x) for x in group))
gfold = {gg: i % 5 for i, gg in enumerate(groups)}
folds = np.array([gfold[int(x)] for x in group], np.int64)


def rescue(sig, anchor, alpha=1.0, tau=1.0):
    """anchor(NA,)を gate sig で崩壊井のみ UK 救済(per-fold 標準化 OOF)。"""
    uk = vec(uk=1.0)
    Wm = np.zeros((W, NA))
    for te in sorted(set(folds.tolist())):
        tr = folds != te; teM = folds == te
        mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd
        g = np.clip(alpha * (z - tau), 0, 1)
        Wm[teM] = (1 - g)[:, None] * anchor[None, :] + g[:, None] * uk[None, :]
    return pooled(Wm)


sel = vec(selector=1.0)
sd035 = vec(selector_decorr=1.0)   # arm7 = selector_decorr(r=0.35)

print('\n=== 主要ブレンドの独立再現 ===')
p_sel, _ = pooled(sel)
p_bc, _ = rescue(sig_bc, sel)
p_useronly, _ = rescue(sig_bc, sd035)                       # ユーザ仮説(anchor 差替のみ)
p_win, _ = rescue(sig_dc, sd035)                            # winner(anchor+gate)
print(f'  selector(anchor)                         = {p_sel:.4f}  (expect 10.1683)')
print(f'  Blend C(selector + base_comb→UK)         = {p_bc:.4f}  (expect 9.7727)')
print(f'  ユーザ仮説(selector_decorr + base_comb)  = {p_useronly:.4f}  (expect 9.7273)')
print(f'  ★winner(selector_decorr + decorr_comb)   = {p_win:.4f}  (expect ~9.5710)')
print(f'\n  winner − Blend C = {p_win - p_bc:+.4f}')
