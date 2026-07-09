import numpy as np
import blend_lib8 as L

D = L.load()
G, n, group = D['G'], D['n'], D['group']
N = n.sum()
folds = L.make_folds(D, 'tw')
w_sel = L.onehot('selector'); w_sd = L.onehot('selector_decorr'); w_uk = L.onehot('uk')
decorr = L.decorr_vec(L.DECORR_R); comb = L.onehot('combined')
sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
sig_dc = L.dis_w(G, n, decorr, comb)
br = L.arm_well_rmse(G, n, L.IDX['base'])
uk_r = L.arm_well_rmse(G, n, L.IDX['uk'])
easy = br < 8; med = (br>=8)&(br<18); collapse = br>=18

_, sse_bc, g_bc = L.rescue_oof(D, sig_bc, w_sel, w_uk, 1.0, folds, tau=1.0)
_, sse_win, g_win = L.rescue_oof(D, sig_dc, w_sd, w_uk, 1.0, folds, tau=1.0)

# ---- UK mass (effective # of UK-weighted wells) ----
print('=== UK exposure mass (sum of gate weight g over wells) ===')
print(f'  Blend C : sum(g)={g_bc.sum():.1f}  (fires>{(g_bc>1e-9).sum()} wells)')
print(f'  winner  : sum(g)={g_win.sum():.1f}  (fires>{(g_win>1e-9).sum()} wells)')
print(f'  Δ UK mass winner-BlendC = {g_win.sum()-g_bc.sum():+.1f} well-equiv')

# Blend A = global affine pers+selector+uk (exp169). recompute UK weight & mass.
wA = L.global_affine(G, subset=['pers','selector','uk'])
insA = L.pooled(G, n, wA)
# OOF version approx: just report insample; UK weight is on EVERY well
uk_w_A = wA[L.IDX['uk']]
print(f'\n  Blend A (global affine pers+sel+uk): pooled(insample)={insA:.4f}  UK weight={uk_w_A:.3f} on ALL {len(n)} wells')
print(f'    Blend A UK mass = {uk_w_A*len(n):.1f} well-equiv  (vs winner {g_win.sum():.1f})')
print(f'    winner UK mass / Blend A UK mass = {100*g_win.sum()/(uk_w_A*len(n)):.1f}%')

# ---- UK mass by band (where is the UK exposure concentrated) ----
print('\n=== winner UK mass by difficulty band ===')
for nm,m in [('easy<8',easy),('med 8-18',med),('collapse>=18',collapse)]:
    print(f'  {nm:12s}: BlendC mass={g_bc[m].sum():6.2f}  winner mass={g_win[m].sum():6.2f}  '
          f'Δ={g_win[m].sum()-g_bc[m].sum():+5.2f}   (uk_rmse={uk_r[m][g_win[m]>1e-9].mean() if (g_win[m]>1e-9).any() else float("nan"):.2f})')

# ---- newly-rescued collapse wells: does UK genuinely crush PF? ----
fire_bc = g_bc>1e-9; fire_win = g_win>1e-9
extra = fire_win & ~fire_bc
extra_col = extra & collapse
print(f'\n=== winner-EXTRA-fired COLLAPSE wells (n={extra_col.sum()}): UK vs base PF ===')
idx = np.where(extra_col)[0]
for i in idx:
    print(f'  well{i}: base_pf={br[i]:6.2f}  uk={uk_r[i]:6.2f}  g_win={g_win[i]:.2f}  '
          f'{"UK RESCUES" if uk_r[i]<br[i]-3 else "uk not clearly better"}')

# ---- fraction of total gain that is "safe collapse" vs "medium expansion" ----
def pooled_from(sse): return np.sqrt(sse.sum()/N)
p_bc = pooled_from(sse_bc)
dSSE = sse_win - sse_bc
def contrib(m):
    s = sse_bc.copy(); s[m] = sse_win[m]; return pooled_from(s)-p_bc
print('\n=== gain attribution (single-band swap Δpooled) ===')
c_col = contrib(collapse); c_med = contrib(med); c_easy = contrib(easy)
tot = pooled_from(sse_win)-p_bc
print(f'  collapse(>=18) : {c_col:+.4f}  ({100*c_col/tot:.0f}% of gain)  [SAFE narrow-UK-on-collapse]')
print(f'  medium(8-18)   : {c_med:+.4f}  ({100*c_med/tot:.0f}% of gain)  [Blend-A-risk band]')
print(f'  easy(<8)       : {c_easy:+.4f}  ({100*c_easy/tot:.0f}% of gain)')
print(f'  total          : {tot:+.4f}')
