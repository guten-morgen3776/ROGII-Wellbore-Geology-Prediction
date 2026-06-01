export const meta = {
  name: 'pf-gate-design',
  description: 'Design a leak-free confidence gate that blends PF with persistence to cut pooled RMSE',
  phases: [
    { title: 'Signal',     detail: 'rank observable signals by separation power' },
    { title: 'Design',     detail: 'candidate gate families (hard / soft / cap), CV-evaluated' },
    { title: 'Synthesize', detail: 'pick the most robust gate' },
    { title: 'Verify',     detail: 'adversarial: leak / overfit / winner-damage' },
  ],
}

const CONTRACT = `
DATA CONTRACT (read carefully — correctness matters more than speed):
- CSV: /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp012/diagnostics.csv
  160 wells, leak-free PF (32 seeds, 500 particles). One row per well.
- PYTHON (use this exact interpreter; has numpy/pandas/scipy, NO sklearn — compute AUC by rank yourself):
  /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/bin/python
  Run analysis by writing a small .py to /tmp and executing it with that python. Print numbers you need.

COLUMNS:
- OBSERVABLE (a gate may use ONLY these — they are computable on the real hidden test, no true TVT):
    n, last_tvt, dev_max, dev_mean, dev_final, post_std_mean, post_std_max,
    neff_mean, avg_loglik, eff_seeds, seed_std_mean, seed_std_max,
    ir_abs, gs, gr_nan_frac, clip_frac, tw_gr_range
- LABEL / SCORING ONLY (these were computed from true TVT — NEVER use them as a gate input; use them only to score a gate):
    rmse_pf, rmse_pers, sse_pf, sse_pers, Saa, Sae, See

BLEND MATH (exact, per well): prediction = c*PF + (1-c)*persistence, with per-well c in [0,1].
    blend_sse(c) = c^2 * Saa + 2*c*Sae + See        # exact closed form, per well
    pooled_rmse(gate) = sqrt( sum_w blend_sse(c_w) / sum_w n_w )
    c=1 -> sse_pf ;  c=0 -> sse_pers (= See)
    per-well optimal c* = clip(-Sae/Saa, 0, 1)  when Saa>0 (else c*=0)
    "PF worse than persistence" label for well w:  (Saa_w + 2*Sae_w) > 0   (== sse_pf > sse_pers)

ANCHORS (160-well pooled): all-PF ~9.45, all-persistence ~15.60.
    ORACLE hard-switch (per-well min(pf,pers)) ~7.86.
    ORACLE soft (per-well c*) is the absolute ceiling — compute it yourself.

GOAL: a gate c_w = f(observable signals) that lowers pooled RMSE clearly below 9.45,
      ROBUSTLY (few free params, no overfit), and that does NOT badly damage PF's big winners.
OVERFIT GUARD: any tuned threshold MUST be reported with a 5-fold (by-well) cross-validated pooled RMSE,
      not just in-sample. Prefer 1-3 parameters with wide-margin thresholds over many knobs.
`

phase('Signal')
const SIGNAL_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['ranked', 'top_signals', 'summary'],
  properties: {
    ranked: { type: 'array', items: { type: 'object', additionalProperties: false,
      required: ['name', 'auc_pf_worse', 'spearman_c_opt', 'direction', 'note'],
      properties: {
        name: { type: 'string' },
        auc_pf_worse: { type: 'number', description: 'AUC of this signal predicting the PF-worse label (0.5=useless)' },
        spearman_c_opt: { type: 'number', description: 'Spearman corr of signal with per-well optimal c* (negative = high signal -> low c -> lean persistence)' },
        direction: { type: 'string', description: 'high value => PF more/less trustworthy' },
        note: { type: 'string' },
      } } },
    top_signals: { type: 'array', items: { type: 'string' }, description: '2-4 best observable signals to gate on' },
    summary: { type: 'string' },
  },
}

const signalAgents = await parallel([
  () => agent(`${CONTRACT}
TASK (Signal/univariate): For EVERY observable column, measure how well it separates "PF worse" wells from "PF better" wells.
Compute: (1) AUC of the signal vs the PF-worse label (rank-based Mann-Whitney AUC, no sklearn). (2) Spearman correlation of the signal with per-well optimal c* = clip(-Sae/Saa,0,1). (3) the sign/direction.
Rank all signals. Identify the 2-4 most useful OBSERVABLE signals for a gate. Be quantitative; print a table from your script.`,
    { label: 'signal:univariate', phase: 'Signal', schema: SIGNAL_SCHEMA }),

  () => agent(`${CONTRACT}
TASK (Signal/mechanism): Identify the wells where PF adds the most pooled error (largest sse_pf - sse_pers, SSE-space). Take the ~15 worst. Characterize them on the OBSERVABLE signals vs the rest of the wells (means, medians, ranges). Which observable signals are HIGH (or LOW) specifically for these big-loss wells? Which single signal, or pair, most cleanly fences them off WITHOUT also catching PF's big winners (wells with most negative sse_pf-sse_pers)? Print the comparison. Return the ranked separation and your recommended top signals.`,
    { label: 'signal:mechanism', phase: 'Signal', schema: SIGNAL_SCHEMA }),

  () => agent(`${CONTRACT}
TASK (Signal/interaction): Explore whether a PRODUCT or RATIO of two observable signals separates losers better than any single signal. Strong prior hypotheses to test (but also try others): dev_max (PF makes a big claim) combined with weak evidence (low avg_loglik, high seed_std_mean, high post_std_mean, low eff_seeds, high gr_nan_frac, high clip_frac). E.g. "big deviation AND unstable across seeds". Compute AUC vs PF-worse label for the best single signals and for 3-5 composite signals. Return ranked results and recommended top signals (which may be composites described in 'name').`,
    { label: 'signal:interaction', phase: 'Signal', schema: SIGNAL_SCHEMA }),
])

const signalBrief = signalAgents.filter(Boolean).map((s, i) =>
  `--- Signal agent ${i + 1} ---\nTop: ${(s.top_signals || []).join(', ')}\n${s.summary}`).join('\n\n')

phase('Design')
const GATE_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['family', 'spec', 'features_used', 'pooled_train', 'pooled_cv5', 'n_flagged', 'worst_winner_damage', 'note'],
  properties: {
    family: { type: 'string' },
    spec: { type: 'string', description: 'EXACT, reproducible gate definition: every threshold/constant and the c_w formula. Must be implementable from this text alone.' },
    features_used: { type: 'array', items: { type: 'string' } },
    pooled_train: { type: 'number', description: 'in-sample pooled RMSE of the gate over all 160 wells' },
    pooled_cv5: { type: 'number', description: '5-fold by-well CV pooled RMSE: fit thresholds on 4 folds, apply to held-out fold, pool all held-out predictions' },
    n_flagged: { type: 'integer', description: 'wells pushed toward persistence (c<0.5)' },
    worst_winner_damage: { type: 'number', description: 'largest increase in a single well RMSE caused by the gate among wells where PF was better than persistence (ft). Lower is safer.' },
    note: { type: 'string' },
  },
}

const designAgents = await parallel([
  () => agent(`${CONTRACT}\n\nSIGNAL-PHASE FINDINGS:\n${signalBrief}\n
TASK (Design/HARD gate): Build a HARD binary gate: c_w = 0 (full persistence) if a simple condition on 1-2 observable signals holds, else c_w = 1 (full PF). Search a small grid of thresholds. Report the best rule by 5-fold by-well CV pooled RMSE (the metric that matters — guard overfit). Also report in-sample pooled, #flagged, and the worst damage inflicted on any PF-winner well. Keep it to <=2 features and round thresholds to sane values. Give the EXACT rule in 'spec'.`,
    { label: 'design:hard', phase: 'Design', schema: GATE_SCHEMA }),

  () => agent(`${CONTRACT}\n\nSIGNAL-PHASE FINDINGS:\n${signalBrief}\n
TASK (Design/SOFT blend): Build a SOFT gate: c_w = a smooth monotone function of ONE confidence index built from observable signals (e.g. logistic in a z-scored signal, or c = clip(1 - k*(signal-thr), 0, 1)). Calibrate the few parameters and report 5-fold by-well CV pooled RMSE, in-sample pooled, #flagged (c<0.5), and worst PF-winner damage. Give the EXACT mapping (all constants) in 'spec'.`,
    { label: 'design:soft', phase: 'Design', schema: GATE_SCHEMA }),

  () => agent(`${CONTRACT}\n\nSIGNAL-PHASE FINDINGS:\n${signalBrief}\n
TASK (Design/CAP+intervene-rarely): Build a CONSERVATIVE gate that intervenes on as FEW wells as possible while still capturing most of the oracle gain — only override PF when the evidence that PF is wrong is strong (e.g. very large dev_max AND weak/unstable evidence). The aim is minimal winner-damage (robust for unseen private wells). Report the exact rule, 5-fold by-well CV pooled RMSE, in-sample pooled, #flagged, and worst PF-winner damage. Argue why this is the safest choice for an unseen test set.`,
    { label: 'design:cap', phase: 'Design', schema: GATE_SCHEMA }),
])

phase('Synthesize')
const designBrief = designAgents.filter(Boolean).map((d, i) =>
  `--- Candidate ${i + 1}: ${d.family} ---\nspec: ${d.spec}\nfeatures: ${(d.features_used || []).join(', ')}\n`
  + `pooled_train=${d.pooled_train}  pooled_cv5=${d.pooled_cv5}  n_flagged=${d.n_flagged}  worst_winner_damage=${d.worst_winner_damage}\nnote: ${d.note}`).join('\n\n')

const SYNTH_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['recommended_spec', 'features_used', 'expected_pooled_train', 'expected_pooled_cv5', 'rationale', 'runner_up'],
  properties: {
    recommended_spec: { type: 'string', description: 'EXACT gate to implement, implementable from this text alone' },
    features_used: { type: 'array', items: { type: 'string' } },
    expected_pooled_train: { type: 'number' },
    expected_pooled_cv5: { type: 'number' },
    rationale: { type: 'string', description: 'why this beats the others on the robustness/gain tradeoff' },
    runner_up: { type: 'string' },
  },
}
const synthesis = await agent(`${CONTRACT}\n\nCANDIDATE GATES FROM DESIGN PHASE:\n${designBrief}\n
TASK (Synthesize): Pick the single gate to implement in production. Optimize the tradeoff: real CV gain (pooled_cv5 below 9.45) vs ROBUSTNESS (few params, small worst-winner-damage, intervenes on a defensible set of wells). A gate that gets pooled 8.6 by overriding 90 wells is WORSE than one that gets 8.9 by overriding 20 obvious-loser wells, because the private set is unseen and over-intervening risks PF's real gains. Re-verify the chosen gate's numbers yourself by running python on the CSV. Return the EXACT spec to implement.`,
  { label: 'synthesize', phase: 'Synthesize', schema: SYNTH_SCHEMA })

phase('Verify')
const VERDICT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['check', 'passed', 'detail', 'residual_risk'],
  properties: {
    check: { type: 'string' },
    passed: { type: 'boolean' },
    detail: { type: 'string' },
    residual_risk: { type: 'string' },
  },
}
const verdicts = await parallel([
  () => agent(`${CONTRACT}\n\nGATE UNDER REVIEW:\n${synthesis.recommended_spec}\nfeatures: ${(synthesis.features_used||[]).join(', ')}\n
ADVERSARIAL CHECK (LEAK): Verify the gate uses ONLY observable columns (n,last_tvt,dev_*,post_std_*,neff_*,avg_loglik,eff_seeds,seed_std_*,ir_abs,gs,gr_nan_frac,clip_frac,tw_gr_range). Confirm none of {rmse_pf,rmse_pers,sse_*,Saa,Sae,See} or true TVT leak into the gate decision. Also confirm each observable feature is genuinely computable on the real hidden test from the PF run + inputs (no train-only column). Default to passed=false if anything is ambiguous. Be skeptical.`,
    { label: 'verify:leak', phase: 'Verify', schema: VERDICT_SCHEMA }),

  () => agent(`${CONTRACT}\n\nGATE UNDER REVIEW:\n${synthesis.recommended_spec}\n
ADVERSARIAL CHECK (OVERFIT): Re-implement the gate and measure: (1) in-sample pooled, (2) 5-fold by-well CV pooled, (3) leave-one-out or repeated random 50/50 split (fit threshold on half, score other half) pooled — run several seeds and report mean/spread. If the CV/holdout gain is much smaller than in-sample, or flips sign on some splits, the gate overfits. Verdict passed=true ONLY if the held-out pooled is robustly below ~9.2 across splits. Report the numbers.`,
    { label: 'verify:overfit', phase: 'Verify', schema: VERDICT_SCHEMA }),

  () => agent(`${CONTRACT}\n\nGATE UNDER REVIEW:\n${synthesis.recommended_spec}\n
ADVERSARIAL CHECK (WINNER-DAMAGE / TAIL): Identify wells where PF strongly beats persistence (large negative sse_pf-sse_pers) and check whether the gate wrongly pushes any of them toward persistence — quantify the worst per-well RMSE damage and the total pooled-SSE given back. Also check the gate still captures the big losers (52f1e77a, f2d4c8c9, 368131f9, 200d233d, f40cd091 if present). Verdict passed=true only if winner-damage is small relative to loser-rescue. Report numbers.`,
    { label: 'verify:winner', phase: 'Verify', schema: VERDICT_SCHEMA }),
])

return {
  signals: signalAgents.filter(Boolean).map(s => ({ top: s.top_signals, summary: s.summary })),
  candidates: designAgents.filter(Boolean),
  synthesis,
  verdicts: verdicts.filter(Boolean),
}
