"""Targeting-quality decomposition at matched operating point + mass-matched check."""
import numpy as np
import blend_lib8 as L

D = L.load(); G, n = D['G'], D['n']; W = D['W']
folds = L.make_folds(D, 'tw')
w_sel = L.onehot('selector'); w_uk = L.onehot('uk')
decorr = L.decorr_vec(L.DECORR_R)
sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])
sig_dc = L.dis_w(G, n, decorr, L.onehot('combined'))
br = L.arm_well_rmse(G, n, L.IDX['base'])
ukr = L.arm_well_rmse(G, n, L.IDX['uk']); selr = L.arm_well_rmse(G, n, L.IDX['selector'])
collapse = br > 18; uk_helps = ukr < selr


def rescue(sig, tau=1.0, alpha=1.0):
    return L.rescue_oof(D, sig, w_sel, w_uk, alpha, folds, tau=tau)


def deploy_fire(sig, tau=1.0, alpha=1.0):
    mu, sd = sig.mean(), sig.std() + 1e-9
    g = np.clip(alpha * ((sig - mu) / sd - tau), 0, 1)
    return g


def tau_for_target(sig, target):
    best = (1e9, 1.0)
    for tau in np.linspace(0.2, 3.5, 660):
        nf = int((deploy_fire(sig, tau) > 1e-9).sum())
        if abs(nf - target) < best[0]:
            best = (abs(nf - target), tau)
    return best[1]

print("=== targeting quality of FIRED wells at matched #fire=52 (Blend C's point) ===")
for nm, sig in [('base_comb', sig_bc), ('decorr_comb', sig_dc)]:
    tau = 1.0 if nm == 'base_comb' else tau_for_target(sig, 52)
    g = deploy_fire(sig, tau); fired = g > 1e-9
    nf = int(fired.sum())
    frac_col = collapse[fired].mean(); frac_uk = uk_helps[fired].mean()
    # avg UK improvement over anchor on fired wells (positive = UK better)
    impr = (selr[fired]**2 - ukr[fired]**2)  # sse-ish per-well proxy via rmse^2
    p, _, _ = rescue(sig, tau=tau)
    print(f"  {nm:11s} tau={tau:.2f} nf={nf:2d}  %fired∈collapse={frac_col:.2f} "
          f"%fired∈uk_helps={frac_uk:.2f}  mean(sel²-uk²)={impr.mean():+.0f}  pooled={p:.4f}")

print("\n=== decomposition of -0.139 (Blend C 9.7727 -> decorr 9.6340) ===")
p_bc,_,_ = rescue(sig_bc, 1.0)
p_dc_nat,_,_ = rescue(sig_dc, 1.0)
tau52 = tau_for_target(sig_dc, 52)
p_dc_52,_,_ = rescue(sig_dc, tau52)
print(f"  Blend C (base_comb, 52 fire)          = {p_bc:.4f}")
print(f"  decorr_comb @52 fire (targeting only) = {p_dc_52:.4f}  (pure targeting {p_dc_52-p_bc:+.4f})")
print(f"  decorr_comb @62 fire (natural)        = {p_dc_nat:.4f}  (+ firing more {p_dc_nat-p_dc_52:+.4f})")
print(f"  targeting share of total gain = {(p_dc_52-p_bc)/(p_dc_nat-p_bc)*100:.0f}%")
