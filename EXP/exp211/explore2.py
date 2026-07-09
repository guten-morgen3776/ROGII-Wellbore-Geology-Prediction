"""
exp211 深掘り: 「anchor 効果」と「gate 効果」を分離し、gate=dis_decorr_combined の −0.195 が
(a) より正確な崩壊検出なのか (b) UK を広く使うだけ(exp169 Blend A の CV<LB 転移リスク)なのかを判定。

- 各 gate の発火井数・易井(<8)harm・崩壊54井との重なり・層別
- anchor(selector vs selector_decorr)× gate(base_comb vs decorr_comb)の 2x2 分解
- r × gate × rescue-α の同時掃引
- bootstrap(well / group)
"""
import numpy as np
import blend_lib8 as L

D = L.load()
G, n = D['G'], D['n']
folds = L.make_folds(D, 'tw')
w_sel = L.onehot('selector'); w_uk = L.onehot('uk')
decorr = L.decorr_vec(L.DECORR_R)
sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
sig_dc = L.dis_w(G, n, decorr, L.onehot('combined'))
br = L.arm_well_rmse(G, n, 0)          # base per-well RMSE(難易度)
easy = br < 8                          # 易井
collapse = br > 18                     # 崩壊井(exp169 の定義帯 18-30/>30)

bc, bc_sse, gC = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds)


def fire_count(sig, alpha=1.0, tau=1.0):
    """全 fold の平均発火(deploy 定数: 全体標準化で近似)。"""
    mu, sd = sig.mean(), sig.std() + 1e-9
    z = (sig - mu) / sd; g = np.clip(alpha * (z - tau), 0, 1)
    return g


def easy_harm(aw, sig, ref_anchor):
    """rescue 後の易井 pooled − ref_anchor の易井 pooled(易井を悪化させないか)。"""
    _, sse, _ = L.rescue_oof(D, sig, aw, w_uk, 1.0, folds)
    ref = L.well_sse(G, ref_anchor)
    e_new = np.sqrt(sse[easy].sum() / n[easy].sum())
    e_ref = np.sqrt(ref[easy].sum() / n[easy].sum())
    return e_new, e_ref, e_new - e_ref


print('=== 発火特性(deploy 近似, α=1,τ=1)===')
for nm, sig in [('dis_base_combined', sig_bc), ('dis_decorr_combined', sig_dc)]:
    g = fire_count(sig)
    fire = g > 1e-6
    nf = int(fire.sum()); nfe = int((fire & easy).sum()); nfc = int((fire & collapse).sum())
    gm = float(g[fire].mean()) if nf else 0.0
    print(f'  {nm:22s}: #fire={nf:4d}  うち易井={nfe:3d}  崩壊井={nfc:3d}  平均g発火={gm:.3f}')
print(f'  (参考) 全 773: 易井={int(easy.sum())} 崩壊井base>18={int(collapse.sum())}')

print('\n=== 2x2 分解: anchor × gate(tw-OOF pooled)===')
r_star = 0.25
aw_sd = L.selector_decorr_vec(r_star)
grid = {}
for an_nm, aw in [('selector', w_sel), (f'selector_decorr(r={r_star})', aw_sd)]:
    for g_nm, sig in [('gate=base_comb', sig_bc), ('gate=decorr_comb', sig_dc)]:
        p, sse, _ = L.rescue_oof(D, sig, aw, w_uk, 1.0, folds)
        grid[(an_nm, g_nm)] = (p, sse)
        print(f'  {an_nm:26s} × {g_nm:16s} = {p:.4f}')
# 分解: anchor 単独効果 / gate 単独効果 / 交互作用
base = grid[('selector', 'gate=base_comb')][0]
an_only = grid[(f'selector_decorr(r={r_star})', 'gate=base_comb')][0]
gate_only = grid[('selector', 'gate=decorr_comb')][0]
both = grid[(f'selector_decorr(r={r_star})', 'gate=decorr_comb')][0]
print(f'\n  分解: baseline {base:.4f}')
print(f'    anchor 効果(selector_decorr, gate 据置)      = {an_only - base:+.4f}')
print(f'    gate 効果(dis_decorr_combined, anchor 据置)   = {gate_only - base:+.4f}')
print(f'    両方                                          = {both - base:+.4f}  (交互作用 {both - base - (an_only-base) - (gate_only-base):+.4f})')

print('\n=== 易井 harm(rescue 後 easy pooled vs 各 anchor の easy pooled)===')
for an_nm, aw in [('selector', w_sel), (f'selector_decorr(r={r_star})', aw_sd)]:
    for g_nm, sig in [('base_comb', sig_bc), ('decorr_comb', sig_dc)]:
        en, er, dh = easy_harm(aw, sig, aw)
        # base 4.79 基準の harm も
        base_easy = np.sqrt(L.well_sse(G, L.onehot('base'))[easy].sum() / n[easy].sum())
        print(f'  {an_nm:26s} × {g_nm:11s}: easy(rescue)={en:.3f}  vs anchor {er:.3f}(Δ{dh:+.3f})  vs base{base_easy:.3f}(Δ{en-base_easy:+.3f})')

print('\n=== r × gate × α 同時掃引(dis_decorr_combined)===')
best = (1e9, None)
for r in [0.15, 0.20, 0.25, 0.30, 0.35]:
    aw = L.selector_decorr_vec(r)
    row = []
    for a in [0.6, 0.8, 1.0, 1.2]:
        p, _, _ = L.rescue_oof(D, sig_dc, aw, w_uk, a, folds)
        row.append(p)
        if p < best[0]:
            best = (p, (r, a))
    print(f'  r={r:.2f}: ' + '  '.join(f'α{a}={p:.4f}' for a, p in zip([0.6,0.8,1.0,1.2], row)))
print(f'  → 最良 (r,α)={best[1]} : {best[0]:.4f}')

print('\n=== bootstrap: winner(selector_decorr r=0.25 + dis_decorr_combined)vs Blend C ===')
_, sse_win, gwin = L.rescue_oof(D, sig_dc, aw_sd, w_uk, 1.0, folds)
for scheme, grp in [('well-iid', None), ('group', D['group'])]:
    for seed in [0, 7, 42]:
        bt = L.boot_transfer(sse_win, bc_sse, n, grp, seed=seed)
        print(f'  {scheme:8s} seed{seed}: P(改善)={bt["p_improve"]:.3f} mean={bt["mean"]:+.3f} '
              f'CI[{bt["ci"][0]:+.3f},{bt["ci"][1]:+.3f}]')

print('\n=== 層別(winner vs Blend C)===')
Wwin = (1 - gwin)[:, None] * aw_sd[None, :] + gwin[:, None] * w_uk[None, :]
Wbase = (1 - gC)[:, None] * w_sel[None, :] + gC[:, None] * w_uk[None, :]
for (nm, c, rv), (_, _, ra) in zip(L.strata(D, Wwin), L.strata(D, Wbase)):
    print(f'  {nm:6s} n={c:4d} BlendC={ra:7.3f} winner={rv:7.3f} Δ={rv - ra:+.3f}')
