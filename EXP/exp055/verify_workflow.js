export const meta = {
  name: 'exp055-select-verify',
  description: 'Adversarially verify exp055 directional neighbor-selection result (leak/harness/holdout/noise/mechanism)',
  phases: [
    { title: 'Verify', detail: '5 independent skeptics over cached artifacts' },
    { title: 'Synthesize', detail: 'reconcile verdicts into a final call' },
  ],
}

const DIR = 'EXP/exp055'
const ART = `Artifacts (all under ${DIR}/, read them yourself; do NOT re-run the full CV sweep — work from the cached pickle and code):
- exp055_select.py        : the predictor. Selection = enumerate K=4 subset of nearest-M pool minimizing J(S)=Dbar(S)*(1+lambda*R(S)). _predict_given_neighbors must be byte-identical to exp029 predict_well except the chosen well set.
- exp055_select_results.pkl : {configs:[...], results:{config_id: DataFrame(index=wid, cols rmse,n,anchor,R,Dbar,tw_group)}}. baseline id='distance'.
- exp055_select_report.txt : the analysis output (pooled, honest holdout, mechanism).
- exp055_select_analyze.py : the analysis code.
- EXP/exp029/README.md, EXP/exp055/README.md : prior conclusions (coverage != accuracy; final-flat ⊥ extrapolation degree; adaptive-K failed honest holdout).
To load: python -c "import pandas as pd; b=pd.read_pickle('${DIR}/exp055_select_results.pkl'); ..." using EXP/exp008/.venv/bin/python.`

const VERDICT = {
  type: 'object',
  required: ['claim', 'verdict', 'evidence', 'numbers'],
  properties: {
    claim: { type: 'string', description: 'the specific claim you checked' },
    verdict: { type: 'string', enum: ['confirmed', 'refuted', 'uncertain'] },
    evidence: { type: 'string', description: 'what you found, concrete' },
    numbers: { type: 'string', description: 'key numbers you computed/recomputed' },
    concern: { type: 'string', description: 'any residual concern or caveat (or "none")' },
  },
}

const checks = [
  {
    label: 'leak-audit',
    prompt: `${ART}\n\nYou are a LEAK auditor. Read exp055_select.py carefully. Verify the directional neighbor SELECTION is strictly leak-free: it must use ONLY well coordinates (X,Y / centroids) and eval-point X,Y — NEVER df.TVT (the truth) nor TVT_input of the eval zone. Check: (a) select_dir/select_distance/select_sector/pool_stats inputs; (b) that the target well itself is excluded from candidates (oth=ref.drop(index=w)); (c) that lambda=0 / dir_M12_l0 reproduces the distance baseline EXACTLY (the smoke test claims max per-well diff 0.0 — confirm the code path makes this necessarily true, i.e. min-mean-distance 4-subset of nearest-M pool == nearest 4). Report any way truth could leak into selection.`,
  },
  {
    label: 'harness-validate',
    prompt: `${ART}\n\nYou are a HARNESS validator. From the cached pickle ONLY (do not re-run CV), recompute the pooled RMSE = sqrt(sum(rmse^2 * n)/sum(n)) for config 'distance'. Confirm it equals 10.6414 (exp029 baseline) within 0.02 — this certifies the predictor mechanism is identical to exp029. Also confirm: well count == 773, n.sum() ~ 3.78M eval points, and that dir_M12_l0 pooled == distance pooled to ~4 decimals. Report the numbers.`,
  },
  {
    label: 'holdout-honesty',
    prompt: `${ART}\n\nYou are a HOLDOUT-HONESTY critic. The report claims an honest typewell-group holdout (split groups A/B, tune lambda on train groups, evaluate on test groups). Independently recompute from the pickle: split tw_group into A=even/B=odd group-ids; for each direction pick the dir config with min TRAIN-group pooled RMSE among the lambda grid; evaluate that pick's TEST-group pooled vs baseline TEST-group pooled. Verify there is NO leakage: the lambda choice must not see test groups, and the group split must put whole typewell-groups on one side (no well shared across A/B). Is any honest improvement real, or does the protocol secretly peek? Report the honest Δ both directions and whether baseline is robustly beaten.`,
  },
  {
    label: 'noise-bound',
    prompt: `${ART}\n\nYou are a NOISE-BOUND analyst. Any apparent pooled-RMSE gain from a directional config over baseline could be within resampling noise. From the pickle, take the best directional config (min full-data pooled, excluding 'distance') and the baseline. Bootstrap-resample TYPEWELL GROUPS (resample group-ids with replacement, ~1000 reps) and recompute pooled-RMSE difference (best_dir − baseline) each rep; report the mean and 95% CI of the difference. Does the CI exclude 0? If 0 is inside the CI, the gain (if any) is noise. Also report how many of 773 wells changed neighbor set (R differs) and the median |ΔRMSE| among them.`,
  },
  {
    label: 'mechanism',
    prompt: `${ART}\n\nYou are a MECHANISM checker testing the USER'S HYPOTHESIS at the action level: "selecting neighbors to minimize distance-weighted extrapolation degree (lower R) reduces error." From the pickle, for the best directional config vs baseline compute per-well ΔR=R_dir−R_base and ΔRMSE=rmse_dir−rmse_base. Report: (a) does selection actually reduce R (mean/median ΔR<0, how many wells)? (b) corr(ΔR,ΔRMSE) — is lowering R associated with lower error (positive corr) or not? (c) among wells whose R dropped most (ΔR<−0.1), what is median ΔRMSE — did they improve or worsen? (d) the distance cost: median ΔDbar. Conclude whether the hypothesis holds: does reducing extrapolation degree via selection actually reduce RMSE, and if not, why (distance cost? R⊥correctable-error per exp055)?`,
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
  `You are the lead reviewer. Here are 5 independent verification verdicts on the exp055 directional-neighbor-selection experiment (does choosing K=4 neighbors by minimizing distance-weighted extrapolation degree J=Dbar*(1+lambda*R) beat the distance-only baseline 10.6414?):\n\n${JSON.stringify(valid, null, 2)}\n\nReconcile them into a FINAL CALL. State plainly: (1) is the result leak-free and the harness valid (baseline==10.6414)? (2) does directional selection beat baseline on honest holdout, or not? (3) is any gain within noise? (4) does the user's hypothesis (lower extrapolation degree -> lower error) hold at the action level, and the mechanism why/why-not? (5) one-line verdict: is this a real lever (GO), or a sharper-diagnostic-but-no-lever (NO-GO), consistent or inconsistent with exp029/exp055 priors. Be concrete with numbers. Flag any disagreement among the 5 skeptics.`,
  { label: 'synthesize', phase: 'Synthesize' }
)
return { verdicts: valid, summary }
