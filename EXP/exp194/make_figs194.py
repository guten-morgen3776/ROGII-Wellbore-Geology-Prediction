"""exp194 — 主要結果の可視化。per-well ブレンドは honest CV で global を超えない図。"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import lib194 as L

HERE = L.HERE
D = L.load()
G, n, W = D['G'], D['n'], D['W']
Gsum = G.sum(axis=0)
N = D['Ntot']


def rmse(sse):
    return float(np.sqrt(sse.sum() / n.sum()))


# ---- data: ladder ----
cel = np.load(os.path.join(HERE, 'ceilings.npz'), allow_pickle=True)
ladder = [
    ('pf 単体', 9.7776, '#9aa0a6'), ('cnn 単体', 9.2589, '#9aa0a6'),
    ('hgb 単体', 8.4275, '#9aa0a6'),
    ('exp178\nbalanced', 8.2575, '#4285f4'),
    ('global affine\n(CV壁, OOF)', 8.1551, '#ea4335'),
    ('per-well 最良\n(binned/gate)', 8.1609, '#fbbc04'),
    ('oracle 凸\n(in-sample天井)', 6.7896, '#34a853'),
]

# ---- data: ridge λ sweep (recompute quick) ----
import importlib
gk = importlib.import_module('gate194') if False else None
# recompute ridge sweep inline (reuse lib helpers)
FOLDS = sorted(set(D['fold'].tolist()))
fold = D['fold']
FEAT_KEYS = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3', 'n_eval', 'md_span', 'absdz_mean', 'dz_std']
Xraw = np.column_stack([D['feats'][k] for k in FEAT_KEYS])
DB = np.zeros((L.K, L.K - 1))
for j in range(L.K - 1):
    v = np.zeros(L.K); v[:j + 1] = 1.0; v[j + 1] = -(j + 1); DB[:, j] = v / np.linalg.norm(v)


def ridge_oof(lam):
    oof = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        mu, sd = Xraw[tr].mean(0), Xraw[tr].std(0) + 1e-9
        Xz = (Xraw - mu) / sd
        wg = L.affine_qp(G[tr].sum(axis=0))
        p = Xraw.shape[1]; km1 = L.K - 1
        Hs = np.zeros((km1 * p, km1 * p)); bs = np.zeros(km1 * p)
        for i in np.where(tr)[0]:
            Gi = G[i]; b_i = DB.T @ (Gi @ wg); H_i = DB.T @ Gi @ DB; x = Xz[i]
            Hs += np.kron(np.outer(x, x), H_i); bs += np.kron(x, b_i)
        P = np.linalg.solve(Hs + lam * np.eye(km1 * p), -bs)
        M = P.reshape(p, km1).T
        a = (M @ Xz[tem].T).T
        w = wg[None, :] + a @ DB.T
        w[:, :3] = np.clip(w[:, :3], -0.3, 1.4); w[:, 3] = 1 - w[:, :3].sum(1)
        r = np.where(tem)[0]
        oof[tem] = np.einsum('wa,wab,wb->w', w, G[r], w)
    return rmse(oof)


lams = [1e12, 3e11, 1e11, 3e10, 1e10, 3e9, 1e9, 3e8, 1e8, 3e7]
ridge_cv = [ridge_oof(l) for l in lams]

# ---- data: oracle gain concentration (reliable convex oracle) ----
sse_gaff = cel['sse_gaff']
W_ocvx = cel['W_ocvx']
sse_ocvx = np.einsum('wa,wab,wb->w', W_ocvx, G, W_ocvx)
dsse = np.maximum(sse_gaff - sse_ocvx, 0)
order = np.argsort(dsse)[::-1]
cum = np.cumsum(dsse[order]) / dsse.sum()
top10_pct = cum[9] * 100

# =================================================================== plot
fig, ax = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('exp194 — per-well ブレンドは honest CV で global 固定ブレンドを超えない(leak-free 5-fold OOF)',
             fontsize=14, fontweight='bold')

# panel 1: ladder
a = ax[0, 0]
labels = [x[0] for x in ladder]; vals = [x[1] for x in ladder]; cols = [x[2] for x in ladder]
bars = a.bar(range(len(ladder)), vals, color=cols, edgecolor='k', linewidth=0.6)
a.axhline(8.1551, color='#ea4335', ls='--', lw=1, alpha=0.7)
for i, v in enumerate(vals):
    a.text(i, v + 0.05, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
a.set_xticks(range(len(ladder))); a.set_xticklabels(labels, fontsize=8.5)
a.set_ylabel('honest 773 pooled RMSE (raw)'); a.set_ylim(6.3, 10.2)
a.set_title('① 天井とベースラインの梯子:per-well 最良は「壁」に貼り付き、oracle 天井(6.79)へは届かない')

# panel 2: ridge λ sweep
a = ax[0, 1]
a.semilogx(lams, ridge_cv, 'o-', color='#4285f4', lw=2, label='ridge honest-objective OOF')
a.axhline(8.1551, color='#ea4335', ls='--', lw=1.5, label='global affine 壁 8.1551')
a.set_xlabel('ridge λ(大=強正則化→global へ収束)'); a.set_ylabel('honest OOF raw RMSE')
a.invert_xaxis()
a.legend(fontsize=9); a.grid(alpha=0.3)
a.set_title('② ridge は per-well 逸脱するほど単調に悪化。\nλ→∞(=壁)が最良 → per-well 信号は学習不能ナゲット')

# panel 3: deploy frontier — global interp line + M1(per-well が frontier 下に出る)
a = ax[1, 0]
vm = np.load(os.path.join(HERE, 'verify_m1.npz'), allow_pickle=True)
a.plot(vm['fr_pf'], vm['fr_proj'], 'o-', color='#9aa0a6', lw=1.6, ms=4,
       label='GLOBAL balanced↔wall 補間(per-well 無)')
a.scatter([vm['bal_pf']], [8.0779], s=180, color='#4285f4', edgecolor='k', zorder=4)
a.annotate('exp178 balanced\n(現行deploy, LB=8.014)', (float(vm['bal_pf']), 8.0779),
           fontsize=8.5, ha='right', xytext=(-8, 6), textcoords='offset points')
a.scatter([vm['wall_pf']], [7.9938], s=180, color='#ea4335', edgecolor='k', zorder=4)
a.annotate('global 壁(hgb寄せ,CV最適)\n=private_safe 轍/LB不利', (float(vm['wall_pf']), 7.9938),
           fontsize=8.5, ha='left', xytext=(8, -2), textcoords='offset points')
a.scatter([vm['m1_pf']], [float(vm['m1_proj'])], s=220, marker='*', color='#fbbc04', edgecolor='k', zorder=5)
a.annotate('M1 per-well rescue\n8.033(easy助/pf=0.35保)', (float(vm['m1_pf']), float(vm['m1_proj'])),
           fontsize=8.5, ha='center', xytext=(18, 14), textcoords='offset points',
           arrowprops=dict(arrowstyle='->', color='#fbbc04'))
a.set_xlabel('mean pf 重み(大=LB-favorable, 小=hgb寄せ=LB不利)')
a.set_ylabel('honest CV(+projection)')
a.set_xlim(0.10, 0.40); a.set_ylim(7.98, 8.09)
a.invert_xaxis(); a.legend(fontsize=8, loc='upper left'); a.grid(alpha=0.3)
a.set_title('③ deploy frontier: per-well(M1★)は同 pf の global 補間線より下\n=exp168 型 downside 保護の実利(−0.024)。だが壁は割れず/thin-tail')

# panel 4: oracle gain concentration
a = ax[1, 1]
a.plot(np.arange(1, W + 1), cum * 100, color='#34a853', lw=2)
for k, lab in [(10, 'top10'), (50, 'top50'), (100, 'top100')]:
    a.axvline(k, color='gray', ls=':', lw=0.8)
    a.text(k, cum[k - 1] * 100 - 4, f'{lab}\n{cum[k-1]*100:.0f}%', fontsize=8, ha='left')
a.set_xlabel('井(oracle 改善 dSSE 降順)'); a.set_ylabel('累積 gain シェア %')
a.set_xlim(0, 300); a.set_ylim(0, 100)
a.grid(alpha=0.3)
a.set_title(f'④ oracle(凸)の gain は比較的 diffuse(top10={top10_pct:.0f}%, exp124 の 97% 破滅とは違う)\n'
            'が、その全ては in-sample=leak-free では回収不能')

plt.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(HERE, 'fig_exp194.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print('saved', out)
print('ridge sweep:', [f'{l:.0e}:{c:.4f}' for l, c in zip(lams, ridge_cv)])
