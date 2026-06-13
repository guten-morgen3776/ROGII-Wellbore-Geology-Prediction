export const meta = {
  name: 'exp056-gate-verify',
  description: 'Adversarially verify exp056: PF×offset-KNN complementarity + whether vector-sum R can gate the blend',
  phases: [
    { title: 'Verify', detail: '5 independent skeptics over cached artifacts' },
    { title: 'Synthesize', detail: 'reconcile into a final call' },
  ],
}

const PY = 'EXP/exp008/.venv/bin/python'
const ART = `Run from repo root /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction. Use ${PY} for python (numpy/pandas/scipy). Work from cached artifacts; recompute the specific numbers you are checking, do NOT re-run any CV.
Artifacts:
- EXP/exp034/exp034_components.npz : keys sel_delta (selector-PF prediction deviation from anchor), uk_delta (offset-UK deviation), target (true deviation = TVT - anchor), sel_seed_std, well. 3,783,989 eval points over 773 wells. (errors: err_uk=uk_delta-target, err_pf=sel_delta-target, err_flat=-target; pooled sqrt(mean(.^2)) should give flat~15.91, UK~10.641, PF~10.586.)
- EXP/exp055/exp055_point.npz : keys R_cloud (vector-sum extrapolation degree = |sum unit-vectors|/N in [0,1]), R_well, h (signed convex-hull dist), gap, wid. MUST be identically ordered to exp034 (well==wid elementwise).
- EXP/exp041/combiner_perwell.csv : per-well disagree_rms, sel_uk_corr, cloud_onesided_R, a_star/b_star (oracle per-well blend weights), seedstd_mean, typewell_group, well.
- EXP/exp056/exp056_analyze.py + exp056_report.txt : the analysis under audit.
- EXP/exp041/README.md, EXP/exp018/README.md, EXP/exp055/README.md, EXP/exp031/README.md : priors (exp041: honest combiner gain -0.222 came from prediction-consistency, spatial/extrap features added ~0; exp018: PF⊥KNN, KNN fixes PF 9/10; exp055: R predicts UK weakness but ⊥ correctable error; exp031: PF weakness driven by seed_std/aliasing).`

const VERDICT = {
  type: 'object',
  required: ['claim', 'verdict', 'evidence', 'numbers'],
  properties: {
    claim: { type: 'string' },
    verdict: { type: 'string', enum: ['confirmed', 'refuted', 'uncertain'] },
    evidence: { type: 'string' },
    numbers: { type: 'string' },
    concern: { type: 'string' },
  },
}

const checks = [
  {
    label: 'alignment-leak',
    prompt: `${ART}\n\nYou are an ALIGNMENT & LEAK auditor. Verify: (a) exp034 well array == exp055 wid array elementwise (np.array_equal) — the per-point join is valid; (b) sel_delta really behaves as selector-PF and uk_delta as offset-UK by recomputing pooled errors (expect ~10.586 / ~10.641) and flat from target (~15.91); (c) the whole exp056 analysis is leak-free: R/h/gap (selection geometry, eval X,Y) and the errors all come from leak-free predictors; no eval TVT truth is used to build any FEATURE (only to score). Confirm or refute with recomputed numbers.`,
  },
  {
    label: 'complementarity',
    prompt: `${ART}\n\nYou are checking PART A (complementarity of UK vs PF). Recompute from the npz: per-well rmse_uk, rmse_pf; corr(rmse_uk,rmse_pf) (expect ~+0.37 pearson); the rescue stat — in the worst-UK quartile (193 wells) what % of wells does PF beat UK and by how much (report claims 85%, +6.97ft median); and the oracle headroom: per-well-pick oracle pooled (report ~7.17) and per-point oracle (~6.49) vs best fixed blend (~9.20) and lin2 unconstrained 2-scalar (~8.57). Is the complementarity real and substantial? Verify the numbers.`,
  },
  {
    label: 'R-gate-power',
    prompt: `${ART}\n\nYou are checking PART B (can vector-sum R gate the UK-vs-PF choice?). The central mechanistic claim is: R predicts UK weakness (corr(mean_R, rmse_uk)>0, ~+0.17) BUT ALSO correlates POSITIVELY with rmse_pf (~+0.11), so R flags wells hard for BOTH methods and therefore does NOT discriminate which is better — AUC(R for 'PF better than UK') ~0.527 ≈ chance, while seed_std (AUC 0.375 = strong UK-favoring) and |sel_uk_corr| (0.617) DO discriminate. Recompute per-well: corr(mean_R, rmse_uk), corr(mean_R, rmse_pf), corr(mean_R, adv=rmse_uk-rmse_pf), AUC(mean_R; pf_better), and the same AUC for seed_std and |sel_uk_corr|. Also per-point: corr(R, aeuk-aepf) and within-well-demeaned corr. Does R fail as a discriminating gate while being a shared-hardness proxy? Confirm/refute.`,
  },
  {
    label: 'realizability',
    prompt: `${ART}\n\nYou are checking PART C (honest realizability) and the connection to exp041. The report's honest typewell-group holdout (split groups even/odd, tune a per-point convex blend weight w_i=clip(w0+beta*z(feat),0,1) on train, eval test) found: R-gate Δ=+0.184 (WORSE than fixed-w), disagree-gate +0.117 (worse), seed_std-gate -0.089 (better), R+disagree +0.172 (≈R alone, so R adds nothing over disagree). Re-derive at least the SIGN and rough magnitude of these from the cached per-point arrays (you may use a coarser grid), and critically assess: is the holdout honest (feature standardized on train only, groups disjoint, no test peeking)? Does the ordering (seed_std helps, R hurts) hold? Does it match exp041's finding that cloud_onesided_R / spatial added ~0 over prediction-consistency while the deployable gain came from consistency? Note the Part C baseline is a weak convex-w blend (~9.2) not lin2 (~8.57) — does that change the QUALITATIVE conclusion about R?`,
  },
  {
    label: 'prior-consistency',
    prompt: `${ART}\n\nYou are a PRIOR-CONSISTENCY critic. Read exp018, exp031, exp041, exp055 READMEs. Assess whether exp056's conclusions are consistent with and correctly extend the priors: (1) exp018 said PF⊥KNN and KNN fixes PF breakdowns 9/10 — does exp056's complementarity (corr +0.37, rescue 85%) agree or conflict (note exp018 quoted ρ0.16; is +0.37 a conflict or different metric/scope)? (2) exp055 said R predicts UK weakness but ⊥ correctable error — is 'R can't gate because it's a shared-hardness proxy' a coherent extension? (3) exp031/exp052 said PF weakness is driven by seed_std/aliasing, orthogonal to spatial — does 'seed_std gates, R doesn't' follow? (4) exp041 deployable gain was consistency-only, spatial/extrap added ~0 — does exp056 EXPLAIN why (mechanistically)? Flag any inconsistency or overclaim in exp056.`,
  },
]

phase('Verify')
const verdicts = await parallel(checks.map(c => () =>
  agent(c.prompt, { label: c.label, phase: 'Verify', schema: VERDICT, agentType: 'general-purpose' })
    .then(v => ({ ...v, label: c.label }))
))

phase('Synthesize')
const valid = verdicts.filter(Boolean)
const summary = await agent(
  `You are the lead reviewer. 5 independent verdicts on exp056 (does vector-sum R help gate the PF×offset-KNN blend?):\n\n${JSON.stringify(valid, null, 2)}\n\nGive a FINAL CALL answering the user's two questions: (Q1) How complementary are offset-KNN and PF — when KNN is weak is PF strong? (Q2) Can the vector-sum R serve as the gate indicator for that complementarity? Be concrete with numbers. State: is the analysis leak-free and aligned? Is complementarity real/large? Does R gate it (yes/no) and WHY (the shared-hardness vs discriminating-axis mechanism)? What DOES gate (seed_std / consistency) and does that match exp041? One-line verdict (GO/NO-GO for adding R to the exp041 blend) and consistency with priors. Flag any disagreement among the 5.`,
  { label: 'synthesize', phase: 'Synthesize' }
)
return { verdicts: valid, summary }
