"""
Adversarial test: is dis_decorr_combined a genuinely BETTER collapse detector,
or does the -0.139 gate-switch gain just come from "fire UK on more wells"?

All with anchor = selector (fixed), rescue = UK, alpha=1, tau=1, tw folds.
Reference: selector+base_comb = 9.7727 ; selector+decorr_comb = 9.6340.
"""
import numpy as np
import blend_lib8 as L

D = L.load()
G, n = D['G'], D['n']
W = D['W']
folds = L.make_folds(D, 'tw')
w_sel = L.onehot('selector'); w_uk = L.onehot('uk')
decorr = L.decorr_vec(L.DECORR_R)

sig_bc = L.dis(G, n, L.IDX['base'], L.IDX['combined'])          # Blend C gate
sig_dc = L.dis_w(G, n, decorr, L.onehot('combined'))            # winner gate

# per-well arm rmse
br  = L.arm_well_rmse(G, n, L.IDX['base'])
ukr = L.arm_well_rmse(G, n, L.IDX['uk'])
selr= L.arm_well_rmse(G, n, L.IDX['selector'])
easy = br < 8
collapse = br > 18                          # exp169 collapse def
uk_helps = ukr < selr                       # wells where UK actually beats the anchor


def rescue(sig, anchor=w_sel, alpha=1.0, tau=1.0):
    p, sse, g = L.rescue_oof(D, sig, anchor, w_uk, alpha, folds, tau=tau)
    return p, sse, g


def n_fire_deploy(sig, alpha=1.0, tau=1.0):
    """approx #wells firing under global standardization (deploy view)."""
    mu, sd = sig.mean(), sig.std() + 1e-9
    z = (sig - mu) / sd
    g = np.clip(alpha * (z - tau), 0, 1)
    return int((g > 1e-9).sum()), float(g.sum())


def auc(score, label):
    """Mann-Whitney AUC of `score` predicting boolean `label`."""
    label = label.astype(bool)
    pos = score[label]; neg = score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # rank-based
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    # simple tie handling
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    start = csum - counts
    avg_rank = (start + csum + 1) / 2.0
    ranks = avg_rank[inv]
    r_pos = ranks[:len(pos)].sum()
    aucv = (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    return float(aucv)


p_bc, sse_bc, g_bc = rescue(sig_bc)
p_dc, sse_dc, g_dc = rescue(sig_dc)
print(f"REF: selector+base_comb   = {p_bc:.4f}")
print(f"REF: selector+decorr_comb = {p_dc:.4f}   (gate-switch gain {p_dc-p_bc:+.4f})")
nf_bc, gm_bc = n_fire_deploy(sig_bc)
nf_dc, gm_dc = n_fire_deploy(sig_dc)
print(f"     #fire base_comb={nf_bc} (mass {gm_bc:.2f}) | decorr_comb={nf_dc} (mass {gm_dc:.2f})")

# ---------------------------------------------------------------- TEST 4: AUC
print("\n=== TEST 4: detection AUC (higher = better detector) ===")
for tgt_nm, tgt in [('collapse base>18', collapse), ('uk_helps (ukr<selr)', uk_helps),
                    ('base>15', br > 15), ('base>12', br > 12)]:
    a_bc = auc(sig_bc, tgt); a_dc = auc(sig_dc, tgt)
    print(f"  target={tgt_nm:22s} n_pos={int(tgt.sum()):3d}  "
          f"AUC base_comb={a_bc:.3f}  decorr_comb={a_dc:.3f}  Δ={a_dc-a_bc:+.3f}")

# correlation between the two gate signals
print(f"\n  corr(sig_bc,sig_dc) = {np.corrcoef(sig_bc,sig_dc)[0,1]:.4f}")
print(f"  |sig_dc| mean={sig_dc.mean():.3f} std={sig_dc.std():.3f} | "
      f"|sig_bc| mean={sig_bc.mean():.3f} std={sig_bc.std():.3f}")

# ---------------------------------------------------------------- TEST 1: shuffle
print("\n=== TEST 1: SHUFFLE decorr_comb (keep marginal, break well-corr) ===")
print("  if shuffled reproduces ~9.63 -> targeting doesn't matter (NOT detection)")
res = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    sig_sh = rng.permutation(sig_dc)
    p, _, _ = rescue(sig_sh)
    res.append(p)
res = np.array(res)
print(f"  shuffle pooled: mean={res.mean():.4f}  min={res.min():.4f}  max={res.max():.4f}  "
      f"std={res.std():.4f}")
print(f"  vs real decorr_comb={p_dc:.4f} , vs Blend C(base_comb)={p_bc:.4f} , anchor selector=10.1683")
print(f"  #(shuffle beats 9.63)={int((res<=p_dc+0.005).sum())}/20   "
      f"#(shuffle beats Blend C 9.7727)={int((res<p_bc).sum())}/20")

# ---------------------------------------------------------------- TEST 2: unrelated arm pairs
print("\n=== TEST 2: gate = dis of UNRELATED arm pairs (arbitrary leak-free signals) ===")
pairs = [('base','beam'),('stiff','beam'),('selector','pers'),('base','pers'),
         ('base','uk'),('selector','uk'),('combined','beam'),('base','stiff'),
         ('uk','pers'),('beam','pers')]
for a,b in pairs:
    sig = L.dis(G, n, L.IDX[a], L.IDX[b])
    p,_,_ = rescue(sig)
    nf,gm = n_fire_deploy(sig)
    ac = auc(sig, collapse)
    tag = ''
    if p < p_bc: tag += ' <BlendC'
    if p <= p_dc+0.005: tag += ' <=decorr!'
    print(f"  dis({a:9s},{b:9s}) pooled={p:.4f}  #fire={nf:3d} mass={gm:5.2f}  AUC(collapse)={ac:.3f}{tag}")

# ---------------------------------------------------------------- TEST 3: pure random gate
print("\n=== TEST 3: PURE RANDOM per-well gate signal ===")
res_n = []; res_u = []
for seed in range(20):
    rng = np.random.default_rng(1000+seed)
    sig = rng.standard_normal(W)
    p,_,_ = rescue(sig); res_n.append(p)
    sig2 = rng.random(W)
    p2,_,_ = rescue(sig2); res_u.append(p2)
res_n=np.array(res_n); res_u=np.array(res_u)
print(f"  gaussian-random gate: mean={res_n.mean():.4f} min={res_n.min():.4f} max={res_n.max():.4f}")
print(f"  uniform-random  gate: mean={res_u.mean():.4f} min={res_u.min():.4f} max={res_u.max():.4f}")
print(f"  (anchor selector alone = 10.1683 ; both should stay near/above anchor if targeting matters)")

# ---------------------------------------------------------------- MATCHED OPERATING POINT
print("\n=== MATCHED OPERATING POINT: does decorr win at the SAME #fire as base_comb? ===")
# sweep tau to hit a target #fire (deploy approx), then compare pooled OOF
def fire_at_tau(sig, tau, alpha=1.0):
    return n_fire_deploy(sig, alpha, tau)[0]

def tau_for_nfire(sig, target, alpha=1.0):
    # find tau giving ~target fires (deploy standardization)
    best=(1e9,None)
    for tau in np.linspace(0.2, 3.5, 400):
        nf = fire_at_tau(sig, tau, alpha)
        d=abs(nf-target)
        if d<best[0]: best=(d,tau)
    return best[1]

for target in [52, 62, 80, 100]:
    tb = tau_for_nfire(sig_bc, target); td = tau_for_nfire(sig_dc, target)
    pb,_,_ = rescue(sig_bc, tau=tb); pd_,_,_ = rescue(sig_dc, tau=td)
    nfb = fire_at_tau(sig_bc, tb); nfd = fire_at_tau(sig_dc, td)
    print(f"  target#fire={target:3d}: base_comb(tau={tb:.2f},nf={nfb}) pooled={pb:.4f} | "
          f"decorr_comb(tau={td:.2f},nf={nfd}) pooled={pd_:.4f}  Δ(dc-bc)={pd_-pb:+.4f}")
