"""exp211 図: (1) 2 レバー(anchor 差替 × gate 差替)(2) decorr blend 単体(exp201 再現)
   (3) 難易度層別(winner vs Blend C)(4) 井別効果。日本語=japanize_matplotlib。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
import blend_lib8 as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    D = L.load()
    G, n = D['G'], D['n']
    folds = L.make_folds(D, 'tw')
    w_sel = L.onehot('selector'); w_uk = L.onehot('uk')
    decorr = L.decorr_vec(L.DECORR_R)
    sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
    sig_dc = L.dis_w(G, n, decorr, L.onehot('combined'))
    bc, bc_sse, gC = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds)
    sel_p = L.arm_pooled(G, n, L.IDX['selector'])

    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    # (1) 2 レバー: selector_decorr(r) × gate {base_comb, decorr_comb}
    rs = [0.0, 0.15, 0.25, 0.35, 0.50]
    sd_anchor = [L.pooled(G, n, L.selector_decorr_vec(r)) for r in rs]
    resc_bc = [L.rescue_oof(D, sig_bc, L.selector_decorr_vec(r), w_uk, 1.0, folds)[0] for r in rs]
    resc_dc = [L.rescue_oof(D, sig_dc, L.selector_decorr_vec(r), w_uk, 1.0, folds)[0] for r in rs]
    a = ax[0, 0]
    a.axhline(sel_p, ls=':', c='gray', label=f'selector anchor 単体 {sel_p:.3f}')
    a.axhline(bc, ls='--', c='crimson', label=f'Blend C(selector+base_comb+UK)={bc:.4f}')
    a.plot(rs, sd_anchor, 'o-', c='steelblue', label='selector_decorr(r) 単体(rescue 無)')
    a.plot(rs, resc_bc, 's-', c='seagreen', label='+UK救済 gate=base_comb(=ユーザ仮説)')
    a.plot(rs, resc_dc, '^-', c='darkorange', lw=2, label='+UK救済 gate=decorr_comb(★winner)')
    iw = int(np.argmin(resc_dc))
    a.scatter([rs[iw]], [resc_dc[iw]], s=90, facecolors='none', edgecolors='red', zorder=6)
    a.set_xlabel('置換比 r(selector 内 base→stiff)'); a.set_ylabel('honest pooled RMSE (ft)')
    a.set_title('(1) 2 レバー: anchor 差替 × gate 差替'); a.legend(fontsize=8); a.grid(alpha=.3)

    # (2) decorr blend(base+stiff)単体 = exp201 再現
    a = ax[0, 1]
    rsw = np.linspace(0, 0.6, 25)
    dcurve = [L.pooled(G, n, L.decorr_vec(x)) for x in rsw]
    a.plot(rsw, dcurve, '-', c='seagreen')
    a.axhline(L.arm_pooled(G, n, 0), ls='--', c='gray', label='base 10.7248')
    imin = int(np.argmin(dcurve))
    a.scatter([rsw[imin]], [dcurve[imin]], c='red', zorder=5,
              label=f'谷底 stiff={rsw[imin]:.2f} → {dcurve[imin]:.4f}')
    a.axvline(0.35, ls=':', c='navy', label='exp201 recipe 0.35')
    a.set_xlabel('decorr blend の stiff 重み'); a.set_ylabel('honest pooled RMSE (ft)')
    a.set_title('(2) decorr blend(base+stiff)単体 = exp201 再現'); a.legend(fontsize=8); a.grid(alpha=.3)

    # winner weights
    aw = L.selector_decorr_vec(0.35)
    _, sse_win, gW = L.rescue_oof(D, sig_dc, aw, w_uk, 1.0, folds)
    win = float(np.sqrt(sse_win.sum() / n.sum()))
    W_win = (1 - gW)[:, None] * aw[None, :] + gW[:, None] * w_uk[None, :]
    W_base = (1 - gC)[:, None] * w_sel[None, :] + gC[:, None] * w_uk[None, :]

    # (3) 難易度層別
    st_base = L.strata(D, W_base); st_win = L.strata(D, W_win)
    a = ax[1, 0]
    labels = [s[0] for s in st_base]; x = np.arange(len(labels))
    a.bar(x - 0.2, [s[2] for s in st_base], 0.4, label=f'Blend C {bc:.3f}', color='crimson', alpha=.8)
    a.bar(x + 0.2, [s[2] for s in st_win], 0.4, label=f'winner {win:.3f}', color='darkorange', alpha=.8)
    for i, s in enumerate(st_base):
        a.text(i, 1, f'n={s[1]}', ha='center', fontsize=7)
        d = st_win[i][2] - s[2]
        a.text(i, max(s[2], st_win[i][2]) + 0.6, f'{d:+.2f}', ha='center', fontsize=7, color='navy')
    a.set_xticks(x); a.set_xticklabels(labels)
    a.set_xlabel('base PF 難易度層'); a.set_ylabel('pooled RMSE (ft)')
    a.set_title('(3) 難易度層別(winner=selector_decorr(0.35)+decorr_comb+UK)'); a.legend(fontsize=8); a.grid(alpha=.3, axis='y')

    # (4) per-well Δ vs base 難易度
    a = ax[1, 1]
    br = L.arm_well_rmse(G, n, 0)
    d_well = np.sqrt(sse_win / np.maximum(n, 1)) - np.sqrt(L.well_sse(G, W_base) / np.maximum(n, 1))
    a.scatter(br, d_well, s=8, alpha=.4, c=np.where(d_well < 0, 'seagreen', 'crimson'))
    a.axhline(0, c='k', lw=.8)
    a.set_xlabel('base PF per-well RMSE (ft)'); a.set_ylabel('Δ RMSE(winner − Blend C)')
    a.set_title(f'(4) 井別効果(緑=改善 {int((d_well<0).sum())}井 / 赤=悪化 {int((d_well>0).sum())}井)')
    a.set_xscale('log'); a.grid(alpha=.3)

    fig.suptitle(f'exp211 — exp201 decorr blend を Blend C に注入: {bc:.4f} → {win:.4f}(−{bc-win:.3f}, P(改善)=1.00)', fontsize=13)
    fig.tight_layout()
    out = os.path.join(HERE, 'exp211_blend_methods.png')
    fig.savefig(out, dpi=110, bbox_inches='tight')
    print('wrote', out, f'| winner={win:.4f} vs BlendC {bc:.4f} (Δ{win-bc:+.4f})')


if __name__ == '__main__':
    main()
