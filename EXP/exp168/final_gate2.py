"""
exp168 — 2 本版(base + combined のみ, kde 不使用)の gate を確定。
3 本版 final_gate.py と同一設計で rescue 標的だけ R=[0,0,1,0](combined 100%)に。
kde を走らせないので deploy コストは ~2/3。easy-no-harm を保つ operating point を選ぶ。
"""
import os, json
import numpy as np
import blend_lib as B

D = B.load()
G, n, fold = D['G'], D['n'], D['fold']
W, N = D['W'], int(D['n'].sum())
FOLDS = sorted(set(fold.tolist()))
base_w = B.arm_well_rmse(G, n, 0)
RAW = B.leakfree_features(D)['dis_base_combined']
R = np.array([0.0, 0.0, 1.0, 0.0])      # rescue = combined 100%
TAU = 1.0


def weights(raw, mu, sd, alpha, tau=TAU):
    z = (raw - mu) / sd
    g = np.clip(alpha * (z - tau), 0.0, 1.0)
    w = np.zeros((len(raw), B.NPF)); w[:, 0] = 1 - g; w += g[:, None] * R[None, :]
    return w, g


def oof_for_alpha(alpha):
    oof = np.zeros(W); gg = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        mu, sd = RAW[tr].mean(), RAW[tr].std() + 1e-9
        w, g = weights(RAW[tem], mu, sd, alpha)
        oof[tem] = B.well_sse(G[tem], w); gg[tem] = g
    return oof, gg


def strata(sse):
    b = lambda m: float(np.sqrt(sse[m].sum() / n[m].sum()))
    return dict(easy=b(base_w < 8), div=b(base_w >= 30), ALL=float(np.sqrt(sse.sum() / N)))


BASE = strata(G[:, 0, 0])
print(f'base ALL={BASE["ALL"]:.4f} easy={BASE["easy"]:.3f} div={BASE["div"]:.2f}')
print(f'{"alpha":>6s} {"ALL":>8s} {"easyHARM":>9s} {"div":>7s}')
rec_alpha = None
for alpha in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    oof, gg = oof_for_alpha(alpha); s = strata(oof); harm = s['easy'] - BASE['easy']
    mark = ''
    if harm <= 0:               # easy-no-harm を保つ最大 alpha
        rec_alpha = alpha; mark = ' <= easy harm<=0'
    print(f'{alpha:6.2f} {s["ALL"]:8.4f} {harm:+9.4f} {s["div"]:7.2f}{mark}')

ALPHA = rec_alpha if rec_alpha is not None else 0.15
oof, gg = oof_for_alpha(ALPHA); s = strata(oof); harm = s['easy'] - BASE['easy']
mu, sd = RAW.mean(), RAW.std() + 1e-9
print(f'\n採用 alpha={ALPHA} tau={TAU}: OOF ALL={s["ALL"]:.4f}({s["ALL"]-BASE["ALL"]:+.4f}) '
      f'easy harm={harm:+.4f} div={s["div"]:.2f}')
print(f'deploy: mu={mu:.6f} sd={sd:.6f} alpha={ALPHA} tau={TAU} R=combined100%')
json.dump(dict(score='dis_base_combined', mu=float(mu), sd=float(sd), alpha=float(ALPHA),
               tau=float(TAU), R=R.tolist(), oof_ALL=float(s['ALL']), base_ALL=float(BASE['ALL']),
               oof_easy_harm=float(harm), oof_div=float(s['div'])),
          open(os.path.join(B.HERE, 'deploy_params2.json'), 'w'), indent=2)
print('saved deploy_params2.json')
