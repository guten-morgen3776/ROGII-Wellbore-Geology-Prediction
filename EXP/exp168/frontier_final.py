"""
exp168 Phase 2c — 単一ゲート "w = (1-g)·base + g·R" の rescue 標的 R を掃引し,
easy-harm ↔ ALL フロンティアの knee を決める。最終 deploy 形を確定する。

  g(well) = clip(alpha*(z - tau), 0, 1),  z = standardize(dis_base_combined)
  R = 固定 rescue ブレンド(combined 主体 / kde 混合 / t8 混合 を比較)
  alpha, tau は各 train fold で fit → holdout で評価(leak-free 5-fold OOF)。

狙い: easy(arms 一致=g≈0)で base を保ち, collapse(arms 乖離=g→1)で R に寄せる。
"""
import os
import numpy as np
import blend_lib as B

D = B.load()
G, n, fold = D['G'], D['n'], D['fold']
W, N = D['W'], int(D['n'].sum())
FOLDS = sorted(set(fold.tolist()))
base_w = B.arm_well_rmse(G, n, 0)
feats = B.leakfree_features(D)
Z = (feats['dis_base_combined'] - feats['dis_base_combined'].mean()) / (feats['dis_base_combined'].std() + 1e-9)
Zsp = (feats['spread4'] - feats['spread4'].mean()) / (feats['spread4'].std() + 1e-9)


def strata(sse):
    b = lambda m: float(np.sqrt(sse[m].sum() / n[m].sum()))
    return dict(easy=b(base_w < 8), m812=b((base_w >= 8) & (base_w < 12)),
                m1218=b((base_w >= 12) & (base_w < 18)),
                m1830=b((base_w >= 18) & (base_w < 30)),
                div=b(base_w >= 30), ALL=float(np.sqrt(sse.sum() / N)))
BASE = strata(G[:, 0, 0])


def gate_oof(R, z, alphas, taus):
    """w=(1-g)base+g R, g=clip(alpha(z-tau),0,1)。alpha,tau を train で fit, holdout 評価。
    返り OOF sse(W,), 各 fold の (alpha,tau)。"""
    oof = np.zeros(W); chosen = []
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        Gtr = G[tr]; ztr = z[tr]
        best = (np.inf, None)
        for a in alphas:
            for tau in taus:
                g = np.clip(a * (ztr - tau), 0, 1)
                w = (1 - g)[:, None] * np.eye(B.NPF)[0][None, :] + g[:, None] * R[None, :]
                s = B.well_sse(Gtr, w).sum()
                if s < best[0]:
                    best = (s, (a, tau))
        a, tau = best[1]; chosen.append((a, tau))
        g = np.clip(a * (z[tem] - tau), 0, 1)
        w = (1 - g)[:, None] * np.eye(B.NPF)[0][None, :] + g[:, None] * R[None, :]
        oof[tem] = B.well_sse(G[tem], w)
    return oof, chosen


RESCUES = {
    'R=combined':            np.array([0, 0, 1.0, 0]),
    'R=.7comb+.3kde':        np.array([0, 0, 0.7, 0.3]),
    'R=.55comb+.45kde(glob)': np.array([0, 0, 0.55, 0.45]),
    'R=.5comb+.3kde+.2t8':   np.array([0, 0.2, 0.5, 0.3]),
    'R=.6comb+.2kde+.2t8':   np.array([0, 0.2, 0.6, 0.2]),
}
ALPHAS = [0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0]
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]


def report(tag, sse):
    s = strata(sse); harm = s['easy'] - BASE['easy']
    print(f'  {tag:30s} ALL={s["ALL"]:.4f}  easy={s["easy"]:.3f}(harm{harm:+.3f})  '
          f'8-12={s["m812"]:.2f} 12-18={s["m1218"]:.2f} 18-30={s["m1830"]:.2f} div={s["div"]:.2f}')
    return s['ALL'], harm


def main():
    print('=' * 92)
    print('exp168 Phase2c — 単一ゲート w=(1-g)base+g·R の rescue 標的掃引 (5-fold OOF)')
    print('=' * 92)
    report('base', G[:, 0, 0])
    print('\n[fit α,τ] z = dis_base_combined:')
    res = {}
    for name, R in RESCUES.items():
        sse, ch = gate_oof(R, Z, ALPHAS, TAUS)
        ALL, harm = report(name, sse)
        res[name] = (ALL, harm, sse, ch)

    print('\n[固定 τ=1.0, α 掃引でフロンティア] R=.55comb+.45kde(glob) を z=dis_bc でゲート:')
    R = RESCUES['R=.55comb+.45kde(glob)']
    for a in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.5]:
        sse, _ = gate_oof(R, Z, [a], [1.0])
        report(f'glob-R α={a} τ=1.0', sse)

    print('\n[原則最適=easy_harm<=+0.01 の中で ALL 最小]:')
    ok = {k: v for k, v in res.items() if v[1] <= 0.01}
    if ok:
        bk = min(ok, key=lambda k: ok[k][0])
        print(f'  -> {bk}: ALL={ok[bk][0]:.4f} harm={ok[bk][1]:+.3f}')
    # 推奨デプロイ: combined-only を低 α で(easy 完全保護)
    print('\n[推奨 deploy 候補] R=combined, α 掃引(easy 完全保護重視):')
    for a in [0.1, 0.15, 0.2, 0.25, 0.3]:
        sse, ch = gate_oof(RESCUES['R=combined'], Z, [a], [1.0])
        ALL, harm = report(f'combined-rescue α={a} τ=1.0', sse)

    # 保存: 最終推奨の per-well 重み(全データ fit=deploy 用), and OOF
    np.savez(os.path.join(B.HERE, 'frontier.npz'),
             **{k.replace('=', '_').replace('.', 'p').replace('+', '_'): v[2]
                for k, v in res.items()})
    print('\nsaved frontier.npz')


if __name__ == '__main__':
    main()
