"""
exp097 — reduction_and_completeness synthesis.

Answers the REDUCTION question:
  Do (A) ensemble divergence and (B) PF over-move on easy wells REDUCE TO
  "matching-GR=>TVT premise breaks" (3 senses: gr_match_oracle / multimodality /
  frac_argmax_far), or are they SEPARATE (sampling / motion-model lacks a
  persistence prior)?

(i)   Standardized regression of frac_seed_div on {difficulty} + {GR-premise};
      partition explained variance (LMG-style / commonality) into GR-premise vs
      difficulty shares.
(ii)  Quantify entanglement: does difficulty create a wide prior that GR fails to
      disambiguate (multimodality conditional on difficulty)? partials + nesting.
(iii) Does over-move reduce to GR premise? Recompute n_eval-WEIGHTED POOLED RMSE
      for the gs sweep; compute HONEST single-global-w and persist-gated-w gains
      (vs the per-well ORACLE w*, which overstates).
(iv)  frac_ambig window/threshold sensitivity. Residual / uncovered factor.

Run: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/wf_reduction_and_completeness.py
"""
from __future__ import annotations
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = ROOT / "EXP/exp097"
np.set_printoptions(suppress=True)


def z(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / a.std(ddof=0)


def r2_of(X, y):
    """OLS R^2 of y on columns of X (X already z-scored, y z-scored). intercept~0."""
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    yhat = X1 @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - ss_res / ss_tot


def commonality(df, ycol, groupA, groupB):
    """Decompose R^2 into unique-A, unique-B, common(A&B) using set R^2s."""
    y = z(df[ycol].values)
    XA = np.column_stack([z(df[c].values) for c in groupA])
    XB = np.column_stack([z(df[c].values) for c in groupB])
    XAB = np.column_stack([XA, XB])
    rA = r2_of(XA, y)
    rB = r2_of(XB, y)
    rAB = r2_of(XAB, y)
    uniqueA = rAB - rB
    uniqueB = rAB - rA
    common = rAB - uniqueA - uniqueB
    return dict(R2_full=rAB, R2_A=rA, R2_B=rB,
                uniqueA=uniqueA, uniqueB=uniqueB, common=common)


def lmg_shares(df, ycol, predictors):
    """LMG (Shapley) variance decomposition: average marginal R^2 contribution
    of each predictor over all orderings (= over all subsets)."""
    y = z(df[ycol].values)
    p = len(predictors)
    Xall = {c: z(df[c].values) for c in predictors}
    # precompute R^2 for every subset
    from math import factorial
    r2cache = {}

    def subset_r2(s):
        if not s:
            return 0.0
        key = frozenset(s)
        if key in r2cache:
            return r2cache[key]
        X = np.column_stack([Xall[c] for c in s])
        v = r2_of(X, y)
        r2cache[key] = v
        return v

    contrib = {c: 0.0 for c in predictors}
    for c in predictors:
        others = [o for o in predictors if o != c]
        for k in range(len(others) + 1):
            w = factorial(k) * factorial(p - k - 1) / factorial(p)
            for combo in combinations(others, k):
                base = subset_r2(list(combo))
                with_c = subset_r2(list(combo) + [c])
                contrib[c] += w * (with_c - base)
    return contrib, subset_r2(predictors)


def partial_spearman(df, a, y, ctrls):
    """Spearman partial correlation of a vs y controlling for ctrls (rank-based,
    linear residualization on rank-transformed controls)."""
    def rk(c):
        return stats.rankdata(df[c].values)
    ra = rk(a); ry = rk(y)
    C = np.column_stack([np.ones(len(df))] + [rk(c) for c in ctrls])
    ba, *_ = np.linalg.lstsq(C, ra, rcond=None)
    by, *_ = np.linalg.lstsq(C, ry, rcond=None)
    resa = ra - C @ ba
    resy = ry - C @ by
    return stats.pearsonr(resa, resy)[0]


def main():
    m = pd.read_csv(EXP / "merged.csv")
    print(f"merged: {len(m)} wells\n")

    DIFF = ["persist_rmse", "pos_range_eval", "pos_lin_resid"]
    GR = ["gr_match_oracle", "frac_ambig", "frac_argmax_far"]
    Y = "frac_seed_div"

    # =====================================================================
    print("=" * 78)
    print("(i) STANDARDIZED REGRESSION of frac_seed_div  (z-scored)")
    print("=" * 78)
    y = z(m[Y].values)
    # univariate standardized betas (== correlations) for reference
    print("\n  univariate std-beta (=Pearson r) with frac_seed_div:")
    for c in DIFF + GR:
        b = np.polyfit(z(m[c].values), y, 1)[0]
        print(f"    {c:18s}  beta={b:+.3f}   spearman={stats.spearmanr(m[c],m[Y]).statistic:+.3f}")

    # full multivariate standardized regression
    X = np.column_stack([z(m[c].values) for c in DIFF + GR])
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    print("\n  MULTIVARIATE std-beta (controlling for each other):")
    for c, b in zip(DIFF + GR, beta[1:]):
        tag = "[DIFF]" if c in DIFF else "[GR  ]"
        print(f"    {tag} {c:18s}  beta={b:+.3f}")
    print(f"    full model R^2 = {r2_of(X, y):.4f}")

    # =====================================================================
    print("\n" + "=" * 78)
    print("(i/ii) VARIANCE PARTITION: GR-premise vs difficulty share")
    print("=" * 78)
    com = commonality(m, Y, GR, DIFF)
    print(f"\n  commonality (A=GR-premise, B=difficulty):")
    print(f"    R^2 full (GR+DIFF)        = {com['R2_full']:.4f}")
    print(f"    R^2 GR-only               = {com['R2_A']:.4f}")
    print(f"    R^2 difficulty-only       = {com['R2_B']:.4f}")
    print(f"    UNIQUE GR-premise         = {com['uniqueA']:.4f}")
    print(f"    UNIQUE difficulty         = {com['uniqueB']:.4f}")
    print(f"    COMMON (shared/entangled) = {com['common']:.4f}")
    tot = com['R2_full']
    print(f"\n  shares of explained variance ({tot:.4f}):")
    print(f"    unique GR-premise : {100*com['uniqueA']/tot:5.1f}%")
    print(f"    unique difficulty : {100*com['uniqueB']/tot:5.1f}%")
    print(f"    shared/common     : {100*com['common']/tot:5.1f}%")

    # LMG (Shapley) per-predictor, then aggregate into groups
    contrib, rfull = lmg_shares(m, Y, DIFF + GR)
    print(f"\n  LMG/Shapley per-predictor share of R^2={rfull:.4f}:")
    grp_share = {"DIFF": 0.0, "GR": 0.0}
    for c in DIFF + GR:
        g = "DIFF" if c in DIFF else "GR"
        grp_share[g] += contrib[c]
        print(f"    {g:4s} {c:18s}  LMG={contrib[c]:.4f}  ({100*contrib[c]/rfull:4.1f}%)")
    print(f"\n  LMG group shares:  GR-premise={100*grp_share['GR']/rfull:.1f}%   "
          f"difficulty={100*grp_share['DIFF']/rfull:.1f}%")

    # =====================================================================
    print("\n" + "=" * 78)
    print("(ii) ENTANGLEMENT: multimodality conditional on a WIDE prior (difficulty)")
    print("=" * 78)
    # raw vs partial for the multimodality channel
    print("\n  frac_ambig vs frac_seed_div:")
    print(f"    raw spearman                        = {stats.spearmanr(m.frac_ambig,m.frac_seed_div).statistic:+.3f}")
    print(f"    partial | persist_rmse              = {partial_spearman(m,'frac_ambig',Y,['persist_rmse']):+.3f}")
    print(f"    partial | persist+pos_range+pos_lin = {partial_spearman(m,'frac_ambig',Y,DIFF):+.3f}")
    print("\n  frac_argmax_far vs frac_seed_div:")
    print(f"    raw spearman                        = {stats.spearmanr(m.frac_argmax_far,m.frac_seed_div).statistic:+.3f}")
    print(f"    partial | persist+pos_range+pos_lin = {partial_spearman(m,'frac_argmax_far',Y,DIFF):+.3f}")
    print("\n  gr_match_oracle vs frac_seed_div:")
    print(f"    raw spearman                        = {stats.spearmanr(m.gr_match_oracle,m.frac_seed_div).statistic:+.3f}")
    print(f"    partial | persist+pos_range+pos_lin = {partial_spearman(m,'gr_match_oracle',Y,DIFF):+.3f}")

    # is multimodality ITSELF driven by difficulty? (does a wide prior beget ambiguity?)
    print("\n  is multimodality a FUNCTION of difficulty (wide prior -> more ambiguity)?")
    for c in DIFF:
        print(f"    spearman(frac_ambig, {c:14s}) = {stats.spearmanr(m.frac_ambig,m[c]).statistic:+.3f}")
    # difficulty bins -> mean frac_ambig & mean frac_seed_div in divergent wells
    m2 = m.copy()
    m2["dbin"] = pd.qcut(m2.pos_range_eval, 4, labels=["q1-narrow", "q2", "q3", "q4-wide"])
    print("\n  by prior-width (pos_range_eval) quartile:")
    g = m2.groupby("dbin", observed=True).agg(
        n=("wid", "size"), frac_ambig=("frac_ambig", "mean"),
        frac_seed_div=("frac_seed_div", "mean"),
        frac_div_gt0=("frac_seed_div", lambda s: (s > 0).mean()))
    print(g.round(3).to_string())

    # mediation-ish: among divergent wells, what fraction ALSO have high multimodality?
    div = m[m.frac_seed_div > 0]
    div5 = m[m.frac_seed_div > 0.5]
    print(f"\n  among DIVERGENT wells (div>0, N={len(div)}):")
    print(f"    median frac_ambig = {div.frac_ambig.median():.3f}  (all wells={m.frac_ambig.median():.3f})")
    print(f"    median frac_argmax_far = {div.frac_argmax_far.median():.3f}  (all={m.frac_argmax_far.median():.3f})")
    print(f"    frac with frac_ambig>0.5 = {(div.frac_ambig>0.5).mean():.3f}  (all={(m.frac_ambig>0.5).mean():.3f})")
    print(f"  among WORST divergent (div>0.5, N={len(div5)}):")
    print(f"    median frac_ambig = {div5.frac_ambig.median():.3f}")
    print(f"    median gr_match_oracle = {div5.gr_match_oracle.median():.3f} (all={m.gr_match_oracle.median():.3f})")

    # =====================================================================
    print("\n" + "=" * 78)
    print("(iii) OVER-MOVE: n_eval-WEIGHTED POOLED RMSE + HONEST shrink gains")
    print("=" * 78)
    eo = pd.read_csv(EXP / "easy_overmove.csv")
    me = m[["wid", "n_eval"]]
    eo = eo.merge(me, on="wid", how="left")
    assert eo.n_eval.notna().all()

    def pooled(sub, sqcol):
        """n_eval-weighted pooled RMSE from per-well RMSE column."""
        w = sub.n_eval.values
        return float(np.sqrt(np.sum(w * sub[sqcol].values ** 2) / np.sum(w)))

    GSCOLS = ["rmse_gs1", "rmse_gs2", "rmse_gs4", "rmse_gs8"]
    print("\n  n_eval-WEIGHTED pooled RMSE (corrects RMS-of-per-well):")
    print(f"  {'grp':5s} {'N':>4s} {'persist':>8s} {'base':>8s} {'gs1':>8s} {'gs2':>8s} {'gs4':>8s} {'gs8':>8s}")
    for grp in ["easy", "hard"]:
        s = eo[eo.grp == grp]
        row = [pooled(s, "rmse_persist"), pooled(s, "rmse_base")] + [pooled(s, c) for c in GSCOLS]
        print(f"  {grp:5s} {len(s):>4d} " + " ".join(f"{v:>8.2f}" for v in row))
    # compare to the simplified RMS-of-per-well reported in prelim
    def rms_simple(sub, c):
        return float(np.sqrt(np.mean(sub[c].values ** 2)))
    print("\n  (for reference) simplified RMS-of-per-well (as in prelim):")
    for grp in ["easy", "hard"]:
        s = eo[eo.grp == grp]
        print(f"    {grp}: gs1={rms_simple(s,'rmse_gs1'):.2f} gs2={rms_simple(s,'rmse_gs2'):.2f} "
              f"gs4={rms_simple(s,'rmse_gs4'):.2f} gs8={rms_simple(s,'rmse_gs8'):.2f}")

    # ---- HONEST shrink-toward-persistence gains ----
    # Reconstruct per-well quadratic err(w)^2 = a*w^2 + b*w + c  (exact, from aggregates):
    #   c = persist^2
    #   a = move_pred^2          (= mean (pred-last)^2)
    #   b = base^2 - a - c       (= 2*cross term)
    # pooled over wells with n_eval weights:  E(w) = sqrt( sum_i n_i (a_i w^2 + b_i w + c_i) / sum n_i )
    print("\n  HONEST shrink-toward-persistence  pred*w + last*(1-w):")
    for grp in ["easy", "hard", "all"]:
        s = eo if grp == "all" else eo[eo.grp == grp]
        n = s.n_eval.values
        a = s.move_pred.values ** 2
        c = s.rmse_persist.values ** 2
        b = s.rmse_base.values ** 2 - a - c
        N = n.sum()
        A = np.sum(n * a) / N; B = np.sum(n * b) / N; C = np.sum(n * c) / N

        def pooled_err(w):
            return float(np.sqrt(A * w * w + B * w + C))
        # honest single GLOBAL w (minimize pooled): w = -B/(2A)
        w_glob = float(np.clip(-B / (2 * A), 0, 1))
        # persist-gated honest w: choose w per-well but from a GATE rule using only
        # observable signal (persist_rmse quartile within the SAME group is not honest;
        # use a global threshold on persist_rmse learned holistically). We implement a
        # 2-bucket gate: easy(persist<median) gets w_lo, hard gets w_hi, both chosen
        # to minimize pooled -> honest because gate is just persist threshold.
        # ORACLE per-well w* pooled:
        # per-well optimum w_i* = clip(-b_i/(2a_i),0,1); plug back.
        wi = np.clip(-b / (2 * a), 0, 1)
        oracle_sq = a * wi * wi + b * wi + c
        oracle_pooled = float(np.sqrt(np.sum(n * oracle_sq) / N))
        base_pooled = pooled(s, "rmse_base")
        persist_pooled = pooled(s, "rmse_persist")
        print(f"\n  [{grp}] base={base_pooled:.2f}  persist={persist_pooled:.2f}")
        print(f"    HONEST single global w* = {w_glob:.3f}  ->  pooled {pooled_err(w_glob):.2f}  "
              f"(gain vs base {base_pooled-pooled_err(w_glob):+.2f})")
        print(f"    ORACLE per-well w*       ->  pooled {oracle_pooled:.2f}  "
              f"(gain vs base {base_pooled-oracle_pooled:+.2f})  [OVERSTATES]")
        print(f"    median per-well oracle w_i* = {np.median(wi):.2f}")

    # persist-gated honest w (gate on persist_rmse threshold; pick 2 ws to min pooled over ALL 310)
    print("\n  PERSIST-GATED honest shrink (single global threshold + 2 shrink levels, on all 310):")
    s = eo.copy()
    n = s.n_eval.values
    a = s.move_pred.values ** 2
    c = s.rmse_persist.values ** 2
    b = s.rmse_base.values ** 2 - a - c
    pr = s.persist_rmse.values
    base_all = float(np.sqrt(np.sum(n * s.rmse_base.values ** 2) / n.sum()))
    best = None
    for thr in np.percentile(pr, np.arange(10, 95, 5)):
        lo = pr < thr; hi = ~lo
        # optimal w in each bucket (pooled within bucket)
        def opt_w(mask):
            if mask.sum() == 0:
                return 1.0, 0.0
            A = np.sum(n[mask] * a[mask]); B = np.sum(n[mask] * b[mask])
            w = float(np.clip(-B / (2 * A), 0, 1))
            sq = a[mask] * w * w + b[mask] * w + c[mask]
            return w, float(np.sum(n[mask] * sq))
        wlo, slo = opt_w(lo); whi, shi = opt_w(hi)
        pooled_e = float(np.sqrt((slo + shi) / n.sum()))
        if best is None or pooled_e < best[0]:
            best = (pooled_e, thr, wlo, whi)
    print(f"    best gate: persist_thr={best[1]:.1f}  w_easy={best[2]:.2f} w_hard={best[3]:.2f}")
    print(f"    pooled = {best[0]:.2f}  (base {base_all:.2f}, gain {base_all-best[0]:+.2f})")

    # GR-restrains check: does weakening GR help easy? (mechanistic for reduction-q (iii))
    print("\n  GR-restrains-movement check (weaken GR likelihood => RMSE):")
    for grp in ["easy", "hard"]:
        s = eo[eo.grp == grp]
        seq = [pooled(s, c) for c in GSCOLS]
        print(f"    {grp}: gs1={seq[0]:.2f} -> gs2={seq[1]:.2f} -> gs4={seq[2]:.2f} -> gs8={seq[3]:.2f}"
              f"   ({'WORSE as GR weakens => GR restrains' if seq[3]>seq[0] else 'better'})")

    # =====================================================================
    print("\n" + "=" * 78)
    print("(a-RECHECK) DIVERGENCE FUNDAMENTAL? n_eval-weighted pooled sweep")
    print("=" * 78)
    sw = pd.read_csv(EXP / "particle_seed_sweep.csv").merge(me, on="wid", how="left")
    assert sw.n_eval.notna().all()

    def pooled_sw(sub, col):
        sub = sub.dropna(subset=[col])
        w = sub.n_eval.values
        return float(np.sqrt(np.sum(w * sub[col].values ** 2) / np.sum(w)))
    dvg = sw[sw.frac_seed_div > 0]; dvg5 = sw[sw.frac_seed_div > 0.5]; ct = sw[sw.frac_seed_div == 0]
    print(f"\n  {'set':10s} {'N':>4s} {'base':>8s} {'hiN':>8s} {'hiS':>8s} {'bothHi':>8s}  (n_eval-weighted)")
    for nm, sub in [("div>0", dvg), ("div>0.5", dvg5), ("ctrl", ct)]:
        bh = pooled_sw(sub, "bothHi") if sub.bothHi.notna().any() else float("nan")
        print(f"  {nm:10s} {len(sub):>4d} {pooled_sw(sub,'base'):>8.2f} {pooled_sw(sub,'hiN'):>8.2f} "
              f"{pooled_sw(sub,'hiS'):>8.2f} {bh:>8.2f}")
    print(f"\n  div>0  improvement vs base:  hiN {100*(1-pooled_sw(dvg,'hiN')/pooled_sw(dvg,'base')):+.1f}%   "
          f"hiS {100*(1-pooled_sw(dvg,'hiS')/pooled_sw(dvg,'base')):+.1f}%")
    print(f"  div>0.5 base {pooled_sw(dvg5,'base'):.2f} -> bothHi {pooled_sw(dvg5,'bothHi'):.2f} "
          f"({100*(1-pooled_sw(dvg5,'bothHi')/pooled_sw(dvg5,'base')):+.1f}%)")

    # =====================================================================
    print("\n" + "=" * 78)
    print("(iv) frac_ambig WINDOW/THRESHOLD sensitivity + completeness/residual")
    print("=" * 78)
    # Threshold sensitivity: dominance_mean gives us an alternative; recompute frac_ambig
    # proxy at different dominance thresholds is NOT in the per-point data, but we have
    # dominance (median over points). Use multiple ambiguity proxies & report their
    # partial-|-difficulty correlation with divergence to test robustness of the channel.
    print("\n  robustness of the MULTIMODALITY channel (partial | difficulty):")
    for proxy in ["frac_ambig", "n_modes", "dominance", "dominance_mean"]:
        raw = stats.spearmanr(m[proxy], m.frac_seed_div).statistic
        par = partial_spearman(m, proxy, Y, DIFF)
        sign = "(low=ambig)" if proxy in ("dominance", "dominance_mean") else "(high=ambig)"
        print(f"    {proxy:14s} {sign:12s} raw={raw:+.3f}  partial|diff={par:+.3f}")

    # Completeness: regress frac_seed_div on the THREE-bucket model and report residual.
    # buckets: GR-premise, difficulty/wide-prior. motion-lacks-persistence is not a
    # per-well covariate (it's a global property), so test it via the over-move section.
    full = commonality(m, Y, GR, DIFF)
    print(f"\n  total explained variance of frac_seed_div by GR+difficulty: R^2={full['R2_full']:.3f}")
    print(f"  UNEXPLAINED (residual) variance share: {1-full['R2_full']:.3f}")
    # what else correlates with residual? test remaining columns
    y = z(m[Y].values)
    X = np.column_stack([z(m[c].values) for c in GR + DIFF])
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    print("\n  correlation of OTHER covariates with the residual (uncovered factor hunt):")
    others = ["n_eval", "eval_md_len", "gs", "gr_nan_frac_ev", "pos_lin_r2",
              "dip_known", "dip_eval_true", "dip_mismatch", "pos_extrap_rmse"]
    for c in others:
        if c in m.columns:
            r = stats.spearmanr(m[c], resid).statistic
            flag = "  <-- notable" if abs(r) > 0.10 else ""
            print(f"    {c:16s} spearman(resid) = {r:+.3f}{flag}")

    print("\nDONE.")


if __name__ == "__main__":
    main()
