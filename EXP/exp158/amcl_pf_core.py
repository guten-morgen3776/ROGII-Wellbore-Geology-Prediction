"""exp158 core — AMCL augmentation (random-particle injection) on the deployed PF.

AMCL augmentation (Augmented_MCL, Thrun/Burgard/Fox "Probabilistic Robotics" Table 8.3):
maintain two EMAs of the average measurement likelihood w_avg:

    w_slow += a_slow*(w_avg - w_slow)        # long-term  (small a_slow)
    w_fast += a_fast*(w_avg - w_fast)        # short-term (large a_fast, a_fast>a_slow)

at resample time inject, per particle, with probability

    p_inject = max(0, 1 - w_fast/w_slow)

a UNIFORM random sample from the whole state space (else resample-by-weight as usual).
Recent likelihood below long-term (filter drifting / lost the true layer) => p_inject>0
=> random particles relocate to recover. This targets the documented failure mode
([[exp126]] premature pruning: at divergence onset the truth is still in the cloud 95%
of the time; [[exp151]] one-directional momentum drift with GR likelihood too flat to pull back).

State (same latent as [exp011]/[exp135]/[exp149]): pos = TVT+Z = EGFDL+C (exp116, the SMOOTH
geology), rate = d(pos)/dMD = apparent dip. TVT is derived each step as pos - Z[i] (KNOWN Z).

Adaptation choices (documented; the only design freedom beyond the user's formula):
  * w_avg            = avg_lk = (w*lk).sum()  -- the standard incremental-evidence factor,
                       computed BEFORE the weight update (== unnormalized mean importance weight).
  * "whole state space" = uniform TVT over the typewell extent [tw_tvt[0], tw_tvt[-1]]
                       (the lost dimension: which layer are we on), mapped to pos via +Z[i];
                       injected rate ~ N(ir, inj_sigma_rate) (dip is build-constrained, exp116).
  * EMAs updated EVERY step; injection applied at resample events.
  * amcl_atresamp : inject ONLY at the existing n_eff<0.5N resamples (literal "at resampling time").
  * amcl_force    : ALSO force a resample+inject when p_inject>force_thresh (kidnapped-robot recovery;
                    thresholded so noise-level w_fast<w_slow doesn't resample every step -> impoverishment).

inject=False => NO extra rng draws are taken anywhere => BIT-EXACT to run_pf_baseline (verified in
test_bitexact.py). Hyperparams MOM/VN/PN/RP/RR/RESAMP and N=500 unchanged from the deployed PF.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


# ---------------------------------------------------------------------------
# baseline PF — EXACT copy of exp135/exp011 run_pf_once (pos = TVT+Z form).
# The sanity anchor: pooled persist must == 15.9099, pooled PF ~ 11.08 at 128 seeds.
# ---------------------------------------------------------------------------
def run_pf_baseline(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir,
                    n_particles=500, seed=42):
    N = n_particles
    rng = np.random.default_rng(seed)
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    res = np.empty(len(md_v))
    prev = last_MD
    ll = 0.0
    for i in range(len(md_v)):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.)), 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i]))
        prev = md_v[i]
    return res, ll


# ---------------------------------------------------------------------------
# AMCL-augmented PF. Likelihood / readout / hyperparams identical to baseline;
# adds w_slow/w_fast EMAs and uniform-injection at resample.
# inject=False reproduces run_pf_baseline BIT-FOR-BIT (no extra rng draws taken).
# ---------------------------------------------------------------------------
def run_pf_amcl(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir,
                a_slow=0.001, a_fast=0.1, inject=True, force_resample=False,
                inj_thresh=0.0, inj_sigma_rate=0.02, n_particles=500, seed=42):
    N = n_particles
    rng = np.random.default_rng(seed)
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    tvt_lo, tvt_hi = float(tw_tvt[0]), float(tw_tvt[-1])   # state-space extent for uniform injection
    res = np.empty(len(md_v))
    prev = last_MD
    ll = 0.0
    w_slow = 0.0
    w_fast = 0.0
    # diagnostics (no rng): is the recovery mechanism actually firing, and where?
    n_inject_events = 0      # # resample events that injected >=1 particle
    n_inject_particles = 0   # total particles relocated
    n_steps_pinj = 0         # # steps with p_inject>0
    sum_pinj = 0.0           # sum of p_inject over those steps
    n_resamples = 0          # total resample events (incl. forced)
    for i in range(len(md_v)):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.)), 1e-300)
        w_avg = float((w * lk).sum())                    # == AMCL's mean importance weight
        ll += np.log(max(w_avg, 1e-300))
        # AMCL EMAs + injection probability (deterministic; no rng).
        p_inject = 0.0
        if inject:
            w_slow = w_avg if w_slow == 0.0 else w_slow + a_slow * (w_avg - w_slow)
            w_fast = w_avg if w_fast == 0.0 else w_fast + a_fast * (w_avg - w_fast)
            if w_slow > 0.0:
                p_inject = max(0.0, 1.0 - w_fast / w_slow)
            if p_inject > 0.0:
                n_steps_pinj += 1
                sum_pinj += p_inject
        # inj_thresh gates ALL injection: only a SUSTAINED likelihood collapse (w_fast well below
        # w_slow) injects, so per-step GR noise (w_fast<w_slow ~half the time) does not relocate.
        trigger_inject = inject and (p_inject > inj_thresh)
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w ** 2).sum()
        do_resample = (n_eff < RESAMP * N) or (force_resample and trigger_inject)
        if do_resample:
            n_resamples += 1
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        # READOUT from the posterior / resampled set, taken BEFORE any injection. Injected uniform
        # particles are a proposal-recovery for FUTURE steps (they carry weight 1/N until the NEXT
        # likelihood reweights them); mixing them into the current weighted mean would drag the
        # estimate toward the typewell midpoint. inject=False never enters the block below -> the rng
        # stream is untouched -> bit-exact to run_pf_baseline (test_bitexact.py).
        res[i] = float(np.dot(w, pos - z_v[i]))
        if do_resample and trigger_inject:                # AMCL: relocate ~p_inject fraction uniformly
            inj_mask = rng.random(N) < p_inject
            k = int(inj_mask.sum())
            if k > 0:
                n_inject_events += 1
                n_inject_particles += k
                pos[inj_mask] = rng.uniform(tvt_lo, tvt_hi, k) + z_v[i]
                rate[inj_mask] = ir + inj_sigma_rate * rng.standard_normal(k)
                # weights already reset to 1/N above -> injected particles start uniform
        prev = md_v[i]
    n = max(len(md_v), 1)
    diag = dict(inj_events=n_inject_events, inj_particles=n_inject_particles,
                frac_steps_pinj=n_steps_pinj / n,
                mean_pinj=(sum_pinj / n_steps_pinj if n_steps_pinj > 0 else 0.0),
                n_resamples=n_resamples)
    return res, ll, diag


# ---------------------------------------------------------------------------
# seed ensembles (likelihood-weighted, scale=5.0 — identical to exp011/exp135/exp149).
# ---------------------------------------------------------------------------
def ens(run_fn, n_seeds=128, scale=5.0):
    """run_fn(s) -> (res, ll). Returns pooled prediction (lik-weighted seed average)."""
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_fn(s)
        preds.append(p)
        liks.append(ll)
    liks = np.array(liks)
    wts = np.exp((liks - liks.max()) / scale)
    wts /= wts.sum()
    return (wts[:, None] * np.stack(preds, 0)).sum(0)


def ens_diag(run_fn, n_seeds=128, scale=5.0):
    """run_fn(s) -> (res, ll, diag). Returns (pred, mean_diag_over_seeds)."""
    preds, liks, diags = [], [], []
    for s in range(n_seeds):
        p, ll, dg = run_fn(s)
        preds.append(p)
        liks.append(ll)
        diags.append(dg)
    liks = np.array(liks)
    wts = np.exp((liks - liks.max()) / scale)
    wts /= wts.sum()
    pred = (wts[:, None] * np.stack(preds, 0)).sum(0)
    keys = diags[0].keys()
    mean_diag = {k: float(np.mean([d[k] for d in diags])) for k in keys}
    return pred, mean_diag
