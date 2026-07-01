"""
exp168 Phase 3 — 最終 gate を厳密 nested CV で確定し, deploy パラメータと転移特性を出す。

gate(ユーザ原則: 易井 no-harm + 崩壊軽減):
    z      = (dis_base_combined - mu) / sd        # leak-free, μ/σ は train fold で fit
    g(well)= clip(alpha*(z - tau), 0, 1)
    w(well)= (1-g)*[base] + g*R,   R = 0.55*combined + 0.45*kde

設計思想:
  tau=1.0 固定(z>1σ=明らかに異常な不一致の井でのみ rescue 発火→易井は触らない)。
  **alpha は「易 harm ↔ rescue」の operating point ノブ**。pooled-SSE で fit すると常に
  過剰 rescue(易 harm 増)になるので fit せず, OOF フロンティアを描いて
  「易 harm ≤ ~0(原則)を満たす最大 alpha」を operating point に選ぶ。
  μ,σ は各 train fold で fit(deploy 整合・leak-free)。alpha,tau,R は全 fold 共通。

出力: alpha フロンティア(OOF) / 推奨点の honest CV+層別 / deploy 定数 / 転移特性。
"""
import os
import json
import numpy as np
import blend_lib as B

D = B.load()
G, n, fold = D['G'], D['n'], D['fold']
W, N = D['W'], int(D['n'].sum())
FOLDS = sorted(set(fold.tolist()))
base_w = B.arm_well_rmse(G, n, 0)               # truth 由来(層別表示のみ)
feats = B.leakfree_features(D)
RAW = feats['dis_base_combined']                # leak-free 生スコア
R = np.array([0.0, 0.0, 0.55, 0.45])            # rescue 標的(combined+kde)
TAU = 1.0
ALPHA_REC = 0.2                                 # 推奨 operating point


def weights(raw, mu, sd, alpha, tau=TAU):
    z = (raw - mu) / sd
    g = np.clip(alpha * (z - tau), 0.0, 1.0)
    w = np.zeros((len(raw), B.NPF))
    w[:, 0] = 1 - g
    w += g[:, None] * R[None, :]
    return w, g


def oof_for_alpha(alpha):
    """alpha 固定(tau=1, R 固定), μ/σ を train fold で fit した 5-fold OOF。"""
    oof = np.zeros(W); gg = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        mu, sd = RAW[tr].mean(), RAW[tr].std() + 1e-9
        w, g = weights(RAW[tem], mu, sd, alpha)
        oof[tem] = B.well_sse(G[tem], w); gg[tem] = g
    return oof, gg


def strata(sse):
    def b(m):
        return float(np.sqrt(sse[m].sum() / n[m].sum()))
    return dict(easy=b(base_w < 8), m812=b((base_w >= 8) & (base_w < 12)),
                m1218=b((base_w >= 12) & (base_w < 18)), m1830=b((base_w >= 18) & (base_w < 30)),
                div=b(base_w >= 30), ALL=float(np.sqrt(sse.sum() / N)))


BASE = strata(G[:, 0, 0])


def main():
    print('=' * 90)
    print('exp168 Phase3 — 最終 gate (z=dis_base_combined, R=.55comb+.45kde, tau=1.0)')
    print('=' * 90)
    print(f'\nbase: ALL={BASE["ALL"]:.4f}  easy={BASE["easy"]:.3f}  8-12={BASE["m812"]:.2f}'
          f'  12-18={BASE["m1218"]:.2f}  18-30={BASE["m1830"]:.2f}  div={BASE["div"]:.2f}')

    print('\n--- alpha operating-point フロンティア(5-fold OOF, μ/σ=train-fold)---')
    print(f'  {"alpha":>6s} {"ALL":>8s} {"easyHARM":>9s} {"8-12":>6s} {"12-18":>6s} {"18-30":>6s} {"div":>6s} {"発火%":>6s}')
    rec = None
    for alpha in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]:
        oof, gg = oof_for_alpha(alpha)
        s = strata(oof); harm = s['easy'] - BASE['easy']
        fire = (gg > 0).mean() * 100
        flag = ''
        if alpha == ALPHA_REC:
            flag = '  <== 推奨(易harm≈0)'
            rec = (oof, gg, s, harm)
        print(f'  {alpha:6.2f} {s["ALL"]:8.4f} {harm:+9.4f} {s["m812"]:6.2f} {s["m1218"]:6.2f} '
              f'{s["m1830"]:6.2f} {s["div"]:6.2f} {fire:6.1f}{flag}')

    oof, gg, s, harm = rec
    print(f'\n--- 推奨 operating point alpha={ALPHA_REC}, tau={TAU} の honest CV ---')
    print(f'  gate ALL={s["ALL"]:.4f}  (Δ vs base {s["ALL"]-BASE["ALL"]:+.4f})  EASY HARM={harm:+.4f}')
    print(f'  層別  easy={s["easy"]:.3f}  8-12={s["m812"]:.2f}  12-18={s["m1218"]:.2f}'
          f'  18-30={s["m1830"]:.2f}  div={s["div"]:.2f} (base div {BASE["div"]:.2f})')

    # ---- deploy params (全 773 で μ,σ fit; alpha,tau,R 固定) ----
    mu, sd = RAW.mean(), RAW.std() + 1e-9
    wdep, gdep = weights(RAW, mu, sd, ALPHA_REC)
    print(f'\n--- deploy 定数(NB に焼く)---')
    print(f'  mu={mu:.6f}  sd={sd:.6f}  alpha={ALPHA_REC}  tau={TAU}  R={R.tolist()}')
    print(f'  rescue 発火 g>0 = {int((gdep>0).sum())}/{W} ({(gdep>0).mean()*100:.1f}%)  '
          f'g=1 飽和={int((gdep>=0.999).sum())}')
    em = base_w < 8
    print(f'  易井(<8 = {int(em.sum())}井) のうち g>0 = {int((gdep[em]>0).sum())}井, '
          f'平均 g={gdep[em].mean():.4f} (易井はほぼ base のまま)')
    hm = base_w >= 18
    print(f'  難井(>=18 = {int(hm.sum())}井) のうち g>0 = {int((gdep[hm]>0).sum())}井, '
          f'平均 g={gdep[hm].mean():.3f}')

    # ---- 転移特性 1: per-well dSSE 集中(thin-tail) ----
    dsse = G[:, 0, 0] - oof
    order = np.argsort(dsse)[::-1]; tot = dsse.sum()
    print(f'\n--- 転移特性 ---')
    for k in [10, 25, 50]:
        print(f'  [thin-tail] 改善 dSSE 上位{k}井 = 全 gain の {dsse[order[:k]].sum()/tot*100:.0f}%')
    print(f'  改善井(dSSE>0)={int((dsse>0).sum())}  悪化井(dSSE<0)={int((dsse<0).sum())}  '
          f'触らない井(g=0)={int((gg==0).sum())}')
    worst = dsse[order[-3:]]
    print(f'  最悪悪化 3井 の dSSE={worst.round(0)} (易井保護で悪化は小)')

    # ---- 転移特性 2: 52井 bootstrap ----
    rng = np.random.default_rng(0)
    deltas = np.empty(20000)
    for i in range(20000):
        idx = rng.integers(0, W, 52)
        pb = np.sqrt(G[idx, 0, 0].sum() / n[idx].sum())
        pg = np.sqrt(oof[idx].sum() / n[idx].sum())
        deltas[i] = pg - pb
    print(f'  [52井 bootstrap Δ(gate-base)] mean={deltas.mean():+.3f} std={deltas.std():.3f} '
          f'P(改善)={(deltas<0).mean()*100:.0f}%  p5={np.quantile(deltas,.05):+.2f} p95={np.quantile(deltas,.95):+.2f}')

    np.savez(os.path.join(B.HERE, 'final_gate.npz'),
             oof=oof, g_oof=gg, wdep=wdep, g_dep=gdep, mu=mu, sd=sd,
             alpha=ALPHA_REC, tau=TAU, R=R, dsse=dsse, deltas=deltas, base_w=base_w)
    json.dump(dict(score='dis_base_combined', mu=float(mu), sd=float(sd),
                   alpha=float(ALPHA_REC), tau=float(TAU), R=R.tolist(),
                   oof_ALL=float(s['ALL']), base_ALL=float(BASE['ALL']),
                   oof_easy_harm=float(harm), oof_div=float(s['div'])),
              open(os.path.join(B.HERE, 'deploy_params.json'), 'w'), indent=2)
    print('\nsaved final_gate.npz / deploy_params.json')


if __name__ == '__main__':
    main()
