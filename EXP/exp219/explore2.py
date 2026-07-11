"""exp219 — S1 winner(anchor=(1-λ)·selector_decorr+λ·cseg)の精緻化・頑健性・冗長性の詰め。
  ①finer λ 掃引(plateau か spike か)
  ②joint 最適 anchor: {selector, selector_decorr, selector_cseg, cseg, stiff} の box-affine anchor + winner gate+UK
  ③冗長性の追い込み: cseg を抜くと best-safe はどこまで戻るか(cseg 固有 vs stiff 固有)
  ④block-HO(bank/group)詳細 + 全 fold 種で Δ
  ⑤deploy 用 gate 定数(exp211 と同一のはず)を per-fold OOF ↔ fixed-μσ で一致確認
"""
import os
import numpy as np
import blend_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def rescue_fixed(D, sig, anchor_w, rescue_w, mu, sd, alpha=1.0, tau=1.0):
    """fixed μσ deploy(全井同一の gate 定数)。per-fold OOF と一致するか検算用。"""
    G, n = D['G'], D['n']
    z = (sig - mu) / sd
    g = np.clip(alpha * (z - tau), 0, 1)
    aw = anchor_w[None, :] if anchor_w.ndim == 1 else anchor_w
    rw = rescue_w[None, :] if rescue_w.ndim == 1 else rescue_w
    W = (1 - g)[:, None] * aw + g[:, None] * rw
    return float(np.sqrt(L.well_sse(G, W).sum() / n.sum())), g


def anchor_from(names, w):
    v = np.zeros(L.NA)
    for nm, wi in zip(names, w):
        v[L.IDX[nm]] += wi
    return v


def main():
    D = L.load(); G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    anchor0, w_uk, sig_win = *L.winner_pieces(D)[:1], L.onehot('uk'), L.winner_pieces(D)[2]
    anchor0 = L.onehot('selector_decorr')
    base_win, sse_win, _ = L.rescue_oof(D, sig_win, anchor0, w_uk, 1.0, folds)
    print(f'exp211 winner = {base_win:.4f}\n')

    # ---------- ① finer λ (raw cseg mix) ----------
    print('== ① finer λ: anchor=(1-λ)·selector_decorr + λ·cseg (winner gate+UK) ==')
    lam_res = {}
    for lam in np.round(np.arange(0.20, 0.56, 0.025), 3):
        aw = (1 - lam) * L.onehot('selector_decorr') + lam * L.onehot('cseg')
        p, _, _ = L.rescue_oof(D, sig_win, aw, w_uk, 1.0, folds)
        lam_res[lam] = p
    for lam, p in lam_res.items():
        star = ' <-' if p == min(lam_res.values()) else ''
        print(f'   λ={lam:.3f}  {p:.4f}  (Δ{p-base_win:+.4f}){star}')
    lam_star = min(lam_res, key=lam_res.get)

    # ---------- ② joint box-affine anchor over selector-family + cseg ----------
    print('\n== ② joint box-affine anchor + winner gate + UK(anchor 系列を最適化)==')
    families = {
        'sel_decorr+cseg (=S1)': ['selector_decorr', 'cseg'],
        'sel_decorr+selector_cseg': ['selector_decorr', 'selector_cseg'],
        'selector+selector_decorr+cseg': ['selector', 'selector_decorr', 'cseg'],
        'sel+sel_decorr+sel_cseg+cseg': ['selector', 'selector_decorr', 'selector_cseg', 'cseg'],
        'sel+stiff-slot+cseg-slot+cseg':
            ['selector', 'selector_decorr', 'selector_cseg', 'cseg', 'stiff'],
    }
    joint = {}
    for nm, fam in families.items():
        # fit anchor weights (box) on full, then OOF the rescue with that fixed anchor
        w = L.global_affine(G, subset=fam, lo=-0.3, hi=1.3)
        aw = np.zeros(L.NA)
        for a in fam:
            aw[L.IDX[a]] = w[L.IDX[a]]
        anc = L.pooled(G, n, aw)
        p, _, _ = L.rescue_oof(D, sig_win, aw, w_uk, 1.0, folds)
        # OOF-fit anchor too (honest): refit anchor per train fold
        oof_sse = np.zeros(D['W'])
        for te in sorted(set(folds.tolist())):
            tr = folds != te
            wf = L.global_affine(G[tr], subset=fam, lo=-0.3, hi=1.3)
            awf = np.zeros(L.NA)
            for a in fam:
                awf[L.IDX[a]] = wf[L.IDX[a]]
            # rescue on test fold with train-fit gate stats
            mu = sig_win[tr].mean(); sd = sig_win[tr].std() + 1e-9
            z = (sig_win[folds == te] - mu) / sd; g = np.clip((z - 1.0), 0, 1)
            W = (1 - g)[:, None] * awf[None, :] + g[:, None] * w_uk[None, :]
            oof_sse[folds == te] = L.well_sse(G[folds == te], W)
        oof = float(np.sqrt(oof_sse.sum() / n.sum()))
        joint[nm] = dict(anchor=anc, rescue_infit=p, rescue_oof=oof,
                         w={a: float(aw[L.IDX[a]]) for a in fam})
        wtxt = ' '.join(f'{a}={aw[L.IDX[a]]:+.2f}' for a in fam)
        print(f'   {nm:34s} anchor={anc:.4f} rescue(in)={p:.4f} rescue(OOF-anchor)={oof:.4f}')
        print(f'       w: {wtxt}')

    # ---------- ③ 冗長性追込: cseg を抜くと best-safe はどこまで戻るか ----------
    print('\n== ③ 冗長性: best-safe anchor から cseg を抜く(stiff だけ)==')
    # sel+sel_decorr(stiff) だけの box-affine（cseg 無し）
    w_nostiff = L.global_affine(G, subset=['selector', 'selector_decorr'], lo=-0.3, hi=1.3)
    aw_ns = np.zeros(L.NA)
    for a in ['selector', 'selector_decorr']:
        aw_ns[L.IDX[a]] = w_nostiff[L.IDX[a]]
    p_ns, _, _ = L.rescue_oof(D, sig_win, aw_ns, w_uk, 1.0, folds)
    print(f'   no-cseg(selector+selector_decorr) rescue = {p_ns:.4f}')
    print(f'   with-cseg(S1 λ={lam_star:.3f})       rescue = {lam_res[lam_star]:.4f}')
    print(f'   → cseg 固有(safe deploy 上)= {lam_res[lam_star]-p_ns:+.4f}')

    # ---------- ④ block-HO 詳細(全 fold 種)----------
    print('\n== ④ 全 fold 種で S1 winner vs exp211 winner ==')
    aw_s1 = (1 - lam_star) * L.onehot('selector_decorr') + lam_star * L.onehot('cseg')
    for fk in ['tw', 'well', 'bank']:
        f = L.make_folds(D, fk)
        pb, _, _ = L.rescue_oof(D, sig_win, anchor0, w_uk, 1.0, f)
        ps, sse_s, _ = L.rescue_oof(D, sig_win, aw_s1, w_uk, 1.0, f)
        bw = L.boot_transfer(sse_s, sse_win, n, None)
        bg = L.boot_transfer(sse_s, sse_win, n, D['group'])
        print(f'   fold={fk:5s} winner={pb:.4f} S1={ps:.4f} Δ={ps-pb:+.4f} | '
              f'boot well P={bw["p_improve"]:.2f} p95={bw["p95"]:+.3f} | group P={bg["p_improve"]:.2f}')

    # ---------- ⑤ deploy gate 定数(fixed μσ ↔ OOF 一致)----------
    print('\n== ⑤ deploy gate 定数(全 773 で μσ 固定)↔ per-fold OOF 一致検算 ==')
    mu = sig_win.mean(); sd = sig_win.std()
    p_fix, g_fix = rescue_fixed(D, sig_win, aw_s1, w_uk, mu, sd, 1.0, 1.0)
    p_oof, _, _ = L.rescue_oof(D, sig_win, aw_s1, w_uk, 1.0, folds)
    print(f'   fixed μ={mu:.6f} σ={sd:.6f}  → pooled={p_fix:.4f}  #fire={int((g_fix>0).sum())}')
    print(f'   per-fold OOF(tw)              → pooled={p_oof:.4f}  (一致={abs(p_fix-p_oof)<0.02})')
    print(f'   ★deploy: anchor=(1-{lam_star})·selector_decorr + {lam_star}·cseg, '
          f'gate=dis(decorr,combined) μ={mu:.6f} σ={sd:.6f} α=1 τ=1')


if __name__ == '__main__':
    main()
