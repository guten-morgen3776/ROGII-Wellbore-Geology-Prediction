"""
Adversarial decomposition of winner(selector_decorr r=0.35 + dis_decorr_combined + UK)
vs Blend C(selector + dis_base_combined + UK). Recompute everything independently.
"""
import numpy as np
import blend_lib8 as L

D = L.load()
G, n, group = D['G'], D['n'], D['group']
N = n.sum()
folds = L.make_folds(D, 'tw')

w_sel = L.onehot('selector')
w_sd = L.onehot('selector_decorr')      # = selector_decorr(r=0.35)
w_uk = L.onehot('uk')
decorr = L.decorr_vec(L.DECORR_R)
comb = L.onehot('combined')

sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
sig_dc = L.dis_w(G, n, decorr, comb)

br = L.arm_well_rmse(G, n, L.IDX['base'])
uk_r = L.arm_well_rmse(G, n, L.IDX['uk'])
sel_r = L.arm_well_rmse(G, n, L.IDX['selector'])
easy = br < 8
med = (br >= 8) & (br < 18)
collapse = br >= 18

# ---- winner & Blend C OOF per-well sse and gate g ----
p_bc, sse_bc, g_bc = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds, tau=1.0)
p_win, sse_win, g_win = L.rescue_oof(D, sig_dc, w_sd, w_uk, 1.0, folds, tau=1.0)
print(f'BlendC pooled = {p_bc:.4f}   winner pooled = {p_win:.4f}   Δ = {p_win-p_bc:+.4f}')

fire_bc = g_bc > 1e-9
fire_win = g_win > 1e-9
print(f'\n#fire  BlendC={fire_bc.sum()}  winner={fire_win.sum()}   '
      f'both={ (fire_bc&fire_win).sum() }  winner-only={ (fire_win&~fire_bc).sum() }  bc-only={ (fire_bc&~fire_win).sum() }')

# ---- (a) decompose Δpooled into UK-rescued vs non-rescued(anchor) partitions ----
# partition: any UK involvement (fire in either) vs none
ukset = fire_bc | fire_win
noset = ~ukset
dSSE = sse_win - sse_bc
tot_dSSE = dSSE.sum()
# pooled delta linearized: dP ≈ dSSE / (2*Ppool*N). But report exact-ish via full recompute.
def pooled_from(sse): return np.sqrt(sse.sum()/N)
# exact contribution: swap only one partition's sse from bc->win
sse_only_uk = sse_bc.copy(); sse_only_uk[ukset] = sse_win[ukset]
sse_only_no = sse_bc.copy(); sse_only_no[noset] = sse_win[noset]
dP_uk = pooled_from(sse_only_uk) - p_bc
dP_no = pooled_from(sse_only_no) - p_bc
print(f'\n=== (a) Δpooled partition (exact single-partition swap) ===')
print(f'  UK-involved wells (n={ukset.sum():3d}): ΔSSE={dSSE[ukset].sum():+.3e}  Δpooled={dP_uk:+.4f}')
print(f'  non-rescued wells (n={noset.sum():3d}): ΔSSE={dSSE[noset].sum():+.3e}  Δpooled={dP_no:+.4f}')
print(f'  sum of parts = {dP_uk+dP_no:+.4f}   (true Δ={p_win-p_bc:+.4f})')

# ---- anchor vs gate decomposition (2x2 at r=0.35) ----
p_an,  _, _ = L.rescue_oof(D, sig_bc, w_sd, w_uk, 1.0, folds, tau=1.0)   # sel_decorr + base gate
p_gt,  _, _ = L.rescue_oof(D, sig_dc, w_sel, w_uk, 1.0, folds, tau=1.0)  # selector + decorr gate
print(f'\n=== anchor vs gate 2x2 (r=0.35) ===')
print(f'  BlendC (sel + base_gate)        = {p_bc:.4f}')
print(f'  anchor only (sd + base_gate)    = {p_an:.4f}   Δ={p_an-p_bc:+.4f}')
print(f'  gate only (sel + decorr_gate)   = {p_gt:.4f}   Δ={p_gt-p_bc:+.4f}')
print(f'  both = winner                   = {p_win:.4f}   Δ={p_win-p_bc:+.4f}')

# ---- (b) easy-well harm ----
def band_pooled(sse, m): return np.sqrt(sse[m].sum()/n[m].sum())
print(f'\n=== (b) EASY wells (base<8, n={easy.sum()}) ===')
print(f'  base arm easy    = {band_pooled(L.well_sse(G,L.onehot("base")),easy):.4f}')
print(f'  selector easy    = {band_pooled(L.well_sse(G,w_sel),easy):.4f}')
print(f'  BlendC easy      = {band_pooled(sse_bc,easy):.4f}')
print(f'  winner easy      = {band_pooled(sse_win,easy):.4f}   Δ vs BlendC = {band_pooled(sse_win,easy)-band_pooled(sse_bc,easy):+.4f}')
print(f'  #easy fired UK: BlendC={ (fire_bc&easy).sum() }  winner={ (fire_win&easy).sum() }')

# ---- (c) is winner firing UK on genuine collapse (uk beats pf) or spreading? ----
print(f'\n=== (c) where winner fires UK (n={fire_win.sum()}) ===')
for nm, m in [('easy<8', easy), ('med 8-18', med), ('collapse>=18', collapse)]:
    fm = fire_win & m
    if fm.sum()==0:
        print(f'  {nm:12s}: 0 fired'); continue
    # on fired wells: does UK actually beat the anchor(selector)?
    uk_wins = (uk_r[fm] < sel_r[fm]).mean()
    print(f'  {nm:12s}: #fire={fm.sum():3d}  meanG={g_win[fm].mean():.2f}  '
          f'UK_rmse={uk_r[fm].mean():6.2f}  anchor_rmse={sel_r[fm].mean():6.2f}  UK<anchor frac={uk_wins:.2f}')
# genuine-collapse criterion: uk substantially beats pf(>3ft)
gen = (br - uk_r) > 3.0
print(f'  wells where UK beats base by >3ft (genuine UK-favorable): {gen.sum()}')
print(f'    of winner-fired: {(fire_win & gen).sum()}/{fire_win.sum()}   of BlendC-fired: {(fire_bc & gen).sum()}/{fire_bc.sum()}')
# winner-only extra fires: are they genuine?
extra = fire_win & ~fire_bc
print(f'  winner-EXTRA fires (n={extra.sum()}): genuine-UK-favorable={ (extra&gen).sum() }  '
      f'easy={ (extra&easy).sum() }  med={ (extra&med).sum() }  collapse={ (extra&collapse).sum() }')
# on extra fires, did SSE improve or worsen vs BlendC?
print(f'    on extra fires: ΔSSE(win-bc)={dSSE[extra].sum():+.3e}  '
      f'#improved={ (dSSE[extra]<0).sum() }  #worsened={ (dSSE[extra]>0).sum() }')

# ---- gate-swap-only, stratified SSE contribution (anchor fixed=selector) ----
_, sse_gt, g_gt = L.rescue_oof(D, sig_dc, w_sel, w_uk, 1.0, folds, tau=1.0)
dSSE_gate = sse_gt - sse_bc
print(f'\n=== gate-swap ONLY (selector anchor): band SSE contribution to Δpooled ===')
for nm, m in [('easy<8',easy),('8-12',(br>=8)&(br<12)),('12-18',(br>=12)&(br<18)),('18-30',(br>=18)&(br<30)),('>30',br>=30)]:
    sse_c = sse_bc.copy(); sse_c[m] = sse_gt[m]
    dP = pooled_from(sse_c) - p_bc
    print(f'  {nm:6s} n={m.sum():4d}: ΔSSE={dSSE_gate[m].sum():+.3e}  Δpooled_contrib={dP:+.4f}')

# ---- full winner-vs-BlendC band SSE contribution ----
print(f'\n=== winner vs BlendC: band Δpooled contribution (single-band swap) ===')
for nm, m in [('easy<8',easy),('8-12',(br>=8)&(br<12)),('12-18',(br>=12)&(br<18)),('18-30',(br>=18)&(br<30)),('>30',br>=30)]:
    sse_c = sse_bc.copy(); sse_c[m] = sse_win[m]
    dP = pooled_from(sse_c) - p_bc
    print(f'  {nm:6s} n={m.sum():4d}: BlendC={band_pooled(sse_bc,m):7.3f} winner={band_pooled(sse_win,m):7.3f}  '
          f'ΔSSE={dSSE[m].sum():+.3e}  Δpooled_contrib={dP:+.4f}')

# ---- (d) bootstrap spatial schemes ----
print(f'\n=== (d) bootstrap winner vs BlendC ===')
schemes = [('well-iid', None), ('tw-group', group), ('bank', D['fold_bank'])]
for scheme, grp in schemes:
    if grp is not None and (np.asarray(grp)<0).all():
        print(f'  {scheme}: no group info, skip'); continue
    for seed in [0, 7, 42]:
        bt = L.boot_transfer(sse_win, sse_bc, n, grp, B=3000, seed=seed)
        print(f'  {scheme:9s} seed{seed:2d}: P(improve)={bt["p_improve"]:.3f} mean={bt["mean"]:+.4f} '
              f'p95={bt["p95"]:+.4f} CI[{bt["ci"][0]:+.4f},{bt["ci"][1]:+.4f}]')
