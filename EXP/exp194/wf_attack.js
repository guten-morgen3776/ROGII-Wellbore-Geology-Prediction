export const meta = {
  name: 'exp194-attack-wall',
  description: 'Adversarially attack the global-blend wall with diverse per-well methods + verify harness leak-free',
  phases: [
    { title: 'Find', detail: '6 independent per-well blend strategies each try to beat the global wall OOF' },
    { title: 'Verify', detail: 'independent wall re-derivation + leak audit of any winner + completeness critic' },
  ],
}

const PREAMBLE = `
You are attacking a Kaggle competition ensembling problem (ROGII Wellbore Geology, RMSE, per-well pooled).
CONTEXT: exp178 blends 3 arms + a de-shrink placeholder into a GLOBAL fixed weight vector.
  ARM order = [pf, hgb, cnn, pers].  pers is a delta=0 placeholder (its weight only lets pf/hgb/cnn sum >1 = de-shrink).
  Weights always sum to 1.  All 3 real arms are already leak-free out-of-fold predictions.
The QUESTION we must answer honestly: can a PER-WELL blend (weights vary by well, chosen by a gate/ridge/ML
from LEAK-FREE features) beat the GLOBAL blend on honest 773-well pooled CV?

The GLOBAL WALL to beat (global optimal AFFINE blend, honest typewell 5-fold OOF):
  - raw CV (no projection)         = 8.1551   (weights w_gaff=[0.125,0.679,0.292,-0.096])
  - +exp094 projection CV          = 7.9938
Reference points: exp178 balanced fixed = 8.2575 raw / 8.0779 proj (this is the LB-deploy point, pf-weighted).
My own sweep already found ridge(honest-objective), binned, exp168-rescue-gate, and diffuse GBDT stacker
ALL FAIL to beat 8.1551 OOF (they equal it at max regularization, worse as they deviate per-well).
YOUR JOB: genuinely TRY TO REFUTE that NO-GO — find ANY leak-free per-well method that beats the wall
(raw OOF < 8.1551 by a real margin, or projected < 7.9938). If you cannot, report that honestly with numbers.

ENVIRONMENT:
  - Python venv: /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/bin/python
  - Work dir:    /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp194
  - Write your script(s) under EXP/exp194/attacks/  (mkdir -p first). Use a UNIQUE filename prefix so you
    don't collide with other agents: prefix = your strategy id (given below).
  - DO NOT retrain pf/hgb/cnn — arms are fixed. Only the per-well BLEND weights are the object. Runs in seconds-minutes.

SHARED CACHE (load this, do NOT rebuild): EXP/exp194/cache194.npz  via np.load(path, allow_pickle=True)
  keys: G (773,4,4) per-well residual Gram; n (773,); wid (773,) str; fold (773,) typewell 5-fold;
        grp (773,) typewell id; W_GAFF (4,) global affine wall weights; W_GAFF_OOF (773,4) per-well OOF wall weights;
        SSE_GAFF_OOF (773,); W_ORACLE (773,4) per-well convex oracle weights (in-sample, target only);
        W_BALANCED (4,); feat_keys; feat_<name> arrays.
  LEAK-FREE features you MAY use as gate inputs (truth-independent): feat_dis_pf_hgb, feat_dis_pf_cnn,
        feat_dis_hgb_cnn (RMS arm disagreements), feat_spread3, feat_n_eval, feat_md_span, feat_absdz_mean, feat_dz_std.
  LEAKY (contain truth — you may use for ANALYSIS/targets fit on TRAIN wells only, NEVER as a holdout-time feature):
        feat_rms_pf, feat_rms_hgb, feat_rms_cnn, W_ORACLE, SSE_GAFF_OOF, G diagonal.
  You may also engineer NEW leak-free features from raw data if useful (raw wells at
   /kaggle/... no — local input/ at repo root: input/train/*). Group-level aggregates over grp are leak-free.

HONEST OOF HARNESS (the ONLY valid scoring):
  for te in sorted(set(fold)):   fit gate params on wells where fold!=te (train), apply to fold==te (holdout).
  per-well SSE of weight matrix w (773,4):  sse = np.einsum('wa,wab,wb->w', w, G, w)   (use only holdout rows)
  pooled RMSE = sqrt(sse.sum()/n.sum()).   Standardize features using TRAIN-fold stats only.
  A per-well weight row must sum to 1 (put any residual into pers = index 3).
PROJECTED CV (optional, for a real winner only): from EXP/exp194 run
   import lib194 as L; D=L.load(); cv,_ = L.project_cv(D, W)   # W is (773,4) per-well weights in wid order
GUARDRAILS: report the TRUE honest OOF number even if it's worse than the wall. Do not tune on holdout.
  Sanity: max-regularization / k->all / global weights must reproduce ~8.1551 (if not, your harness is buggy).
`;

const ATTACK_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['strategy', 'best_raw_oof', 'beat_wall_raw', 'mechanism', 'script_path', 'notes'],
  properties: {
    strategy: { type: 'string' },
    best_raw_oof: { type: 'number', description: 'best honest 5-fold OOF raw pooled RMSE achieved' },
    best_proj_cv: { type: ['number', 'null'], description: 'projected CV of the best config, or null if not computed' },
    beat_wall_raw: { type: 'boolean', description: 'did best_raw_oof beat 8.1551 by a real margin (< 8.150)?' },
    easy_harm: { type: ['number', 'null'], description: 'easy-well (<6ft) OOF RMSE minus wall easy-well RMSE (4.035); + = harm' },
    thin_tail_top10_pct: { type: ['number', 'null'], description: 'if it beat the wall: % of total gain from top-10 wells' },
    mean_weights: { type: ['array', 'null'], items: { type: 'number' }, description: '[pf,hgb,cnn,pers] mean per-well weights of best config' },
    mechanism: { type: 'string', description: 'why it did/did not beat the wall (mechanistic)' },
    script_path: { type: 'string' },
    notes: { type: 'string' },
  },
};

const STRATEGIES = [
  { id: 'a1_richfeat', prompt: `STRATEGY a1_richfeat — "were the features too weak?". Engineer a RICH set of leak-free per-well
features (beyond the 8 provided): e.g. group/typewell-level aggregates of disagreement (mean/std of feat_dis_* over grp),
ratios like dis_pf_hgb/dis_hgb_cnn, n_eval interactions, md_span*absdz, quantiles of per-point arm disagreement if you
recompute them, log transforms. Feed into a well-regularized honest-objective linear model for per-well weight deviation
(w_i = w_gaff + D @ (M x_i), Σ-preserving), sweeping ridge strength; also try ElasticNet / a tiny MLP with heavy weight
decay. Report the BEST honest OOF. Answer: does a richer leak-free feature set let per-well beat 8.1551?` },

  { id: 'a2_knn', prompt: `STRATEGY a2_knn — non-parametric LOCAL blend. For each holdout well, find its k nearest TRAIN wells
in standardized leak-free feature space (use several distance metrics / feature subsets), and assign that well the
pooled-optimal AFFINE blend of those k neighbors (compute via summing their train Gram then solving the affine QP; you can
reuse lib194.affine_qp). Sweep k from small (20) to all-wells (=recovers the global wall as sanity). Also try
kernel-weighted (soft kNN). This captures nonlinear local routing a global linear model cannot. Report best honest OOF.` },

  { id: 'a3_deshrink', prompt: `STRATEGY a3_deshrink — is the ONLY per-well lever the DE-SHRINK magnitude? Keep the global blend
DIRECTION fixed and vary only a per-well scalar. Parameterize blend_i = center + s_i*(dir), where dir is the de-shrink
direction (e.g. from w_gaff, the pers/real split), and s_i is a per-well scale predicted from leak-free features
(ridge or shallow GBDT on features -> optimal per-well scale, fit leak-free). Equivalent view: per-well de-shrink factor.
Connect to prior finding that shrink is a saturated non-lever. Sweep. Report whether per-well de-shrink beats 8.1551.` },

  { id: 'a4_confweight', prompt: `STRATEGY a4_confweight — confidence-weighted inverse-disagreement blend (little/no fitting).
Idea: per well, weight each arm by a leak-free proxy of its LOCAL reliability. E.g. arm a's weight ∝ 1/(sum of its
disagreements with the other arms) — trust the arm nearest the local consensus; or downweight the arm that is the
outlier when the other two agree. Build several such closed-form per-well weight schemes (softmax over -disagreement,
inverse-variance), optionally lightly calibrated on train folds. Report best honest OOF and whether it beats 8.1551.` },

  { id: 'a5_balanced_center', prompt: `STRATEGY a5_balanced_center — DEPLOY-RELEVANT. The user's deploy anchor is exp178
balanced (pf-weighted, LB-favorable, 8.2575 raw). The CV-wall (8.1551) is hgb-heavy (LB-UNfavorable = private_safe trap).
Question: is there a per-well method that improves balanced's honest CV toward the wall WITHOUT collapsing to full-hgb —
i.e. keeps mean pf weight high? Try: per-well rescue centered on W_BALANCED (only move wells where arms strongly disagree),
and per-well blends constrained to keep mean pf weight >= ~0.30. Report best honest OOF AND the mean per-well weights
(to reveal whether any CV gain just came from shifting to hgb). This tells us if per-well offers LB-safe value.` },

  { id: 'a6_softroute', prompt: `STRATEGY a6_softroute — a DIFFERENT nonlinear form than a regressor stacker. Try multinomial
soft arm-routing (a regularized logistic/softmax over leak-free features producing per-well simplex weights on pf/hgb/cnn,
trained to minimize honest pooled SSE via gradient descent with strong L2), AND a two-stage detector: stage-1 classify
"collapse well" from disagreement (leak-free), stage-2 apply the train-optimal robust blend only to those. Sweep
regularization from diffuse to sharp and report the frontier (OOF, easy_harm, top-10 thin-tail). Confirm/deny wall beat.` },
];

phase('Find');
const results = await parallel(STRATEGIES.map(s => () =>
  agent(PREAMBLE + '\n\n=== YOUR STRATEGY ===\n' + s.prompt +
    '\n\nWrite runnable script(s), execute with the exp008 venv, and return the honest numbers. ' +
    'Set script_path to your main attack script.',
    { schema: ATTACK_SCHEMA, phase: 'Find', label: s.id })
));
const found = results.filter(Boolean);

// summarize for verifiers
const summary = found.map(r =>
  `- ${r.strategy}: raw_oof=${r.best_raw_oof} proj=${r.best_proj_cv} beat_wall=${r.beat_wall_raw} ` +
  `easyHarm=${r.easy_harm} meanW=${JSON.stringify(r.mean_weights)} | ${r.mechanism}`
).join('\n');
log(`Find done: ${found.length} strategies. Winners claiming beat_wall: ${found.filter(r => r.beat_wall_raw).map(r => r.strategy).join(', ') || 'NONE'}`);

phase('Verify');
const VERIFY_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['wall_reproduced', 'harness_sound', 'any_real_winner', 'summary'],
  properties: {
    wall_reproduced: { type: 'number', description: 'your independently-derived global affine 5-fold OOF raw wall (expect ~8.1551)' },
    harness_sound: { type: 'boolean' },
    any_real_winner: { type: 'boolean', description: 'after auditing, does ANY attack genuinely beat the wall leak-free?' },
    audited: { type: 'array', items: { type: 'object', additionalProperties: true } },
    summary: { type: 'string' },
  },
};
const CRITIC_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['nogo_robust', 'untried_angles', 'reasoning'],
  properties: {
    nogo_robust: { type: 'boolean', description: 'is the NO-GO (per-well cannot beat global on honest CV) robust?' },
    untried_angles: { type: 'array', items: { type: 'string' } },
    reasoning: { type: 'string' },
  },
};

const verify = await parallel([
  () => agent(PREAMBLE +
    `\n\n=== VERIFIER: independent wall re-derivation + leak audit ===\n` +
    `From SCRATCH (your own code, build the residual Gram yourself from EXP/exp178/arms178.npz if you want, or use ` +
    `cache194.npz's G), independently reproduce the global-affine typewell-5fold-OOF raw wall (expect ~8.1551). ` +
    `Then AUDIT each attack below that claims beat_wall=true: does it leak truth (a leaky feature at holdout time, ` +
    `fitting on holdout, target leakage)? Re-run its logic independently if you can find its script under ` +
    `EXP/exp194/attacks/. Report whether ANY genuine leak-free winner exists.\n\nATTACK RESULTS:\n` + summary,
    { schema: VERIFY_SCHEMA, phase: 'Verify', label: 'audit' }),
  () => agent(PREAMBLE +
    `\n\n=== VERIFIER: completeness critic ===\n` +
    `Given the full attack list below and the prior findings (per-well offset is spatial pure-nugget & GR-invisible ` +
    `[exp029/153]; leak-free well/geology selection recovers ~0% [exp188/189]; per-well routing did not beat global ` +
    `on raw CV in exp168, value was downside-protection only), judge whether the NO-GO is ROBUST or PREMATURE. ` +
    `List any genuinely-untried per-well angle that could plausibly beat 8.1551 leak-free. Be skeptical of the NO-GO ` +
    `but honest.\n\nATTACK RESULTS:\n` + summary,
    { schema: CRITIC_SCHEMA, phase: 'Verify', label: 'critic' }),
]);

return { wall_raw: 8.1551, wall_proj: 7.9938, attacks: found, verify: verify.filter(Boolean) };
