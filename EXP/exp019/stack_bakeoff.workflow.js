export const meta = {
  name: 'pf-knn-pers-stack-bakeoff',
  description: 'Honest stack of persistence/PF/KNN: bake off stacker designs (well + typewell-group CV), adversarially verify',
  phases: [
    { title: 'Bakeoff', detail: 'stacker variants trained & honest-CV in parallel' },
    { title: 'Verify', detail: 'leakage audit / feature ablation / robustness on the best stacker(s)' },
  ],
}

const ROOT = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction'
const PY = `${ROOT}/EXP/exp008/.venv/bin/python`
const EXP = `${ROOT}/EXP/exp019`

const CONTEXT = `
ENV
- cd ${ROOT}. venv python (lightgbm 4.6 / catboost 1.2 / sklearn 1.8 / pandas / numpy): ${PY}
- Run: cd ${ROOT} && ${PY} ${EXP}/<your_script>.py
- System python has NO pandas — use that venv python.

TASK: honest stack of 3 base predictors of horizontal-well eval-zone TVT.
  persistence_i = last_val (last known TVT_input, constant per well)
  PF_i  = particle filter (exp011, 128-seed)
  KNN_i = offset-well spatial plane (exp004, leak-free)
We work in DEVIATION space: pred_TVT = last_val + a*d_pf + b*d_knn, where d_pf=PF-last_val, d_knn=KNN-last_val.
Target d_true = TVT_true - last_val. (a=1,b=0 => raw PF; a=b=0 => persistence.)

CACHE (already built, do NOT rebuild):
- ${EXP}/cache_well_stats.csv : per-well sufficient stats + gate feats + folds. Columns:
    wid, n, last_tvt, Saa,Sbb,Sab,Sae,Sbe,See (deviation-space dot products; see harness),
    seed_std_max, seed_std_mean, knn_known_rmse, nbr_dist_meanK, gs_clean, true_drift_max, gr_nan_frac,
    typewell_group
- ${EXP}/cache_points.npz : per-point arrays well_idx(int32), d_pf, d_knn, d_true, md_since (float32). ~3.7M rows.

SHARED HARNESS — import and use it (do NOT reinvent scoring/folds):
  import sys; sys.path.insert(0, '${EXP}'); import stacklib as S
  sw = S.assign_folds(S.load_stats())          # adds fold_well, fold_tw (both 5-fold)
  S.pooled_blend(sw, a, b)                      # exact pooled RMSE for per-well linear blend (a,b scalar or per-well array)
  S.fit_global(sw) -> (a,b)                     # optimal scalar blend (closed form)
  S.oracle_perwell(sw) -> (a_arr,b_arr)         # per-well linear-blend CEILING (uses labels)
  S.fit_gated_linear(sw, feat_cols, ridge) / S.apply_gated_linear(sw, params)  # analytic gated linear blend
  S.honest_cv(sw, fit_fn, apply_fn, fold_col)   # OOF pooled + per-fold for sufficient-stats models
  # GBDT per-point track:
  pts = S.load_points()                         # dict of arrays
  S.fold_of_points(pts, sw, 'fold_well')        # per-point fold id (for GroupKFold-by-well)
  S.eval_oof_points(pts, d_pred)                # pooled RMSE on TVT from per-point OOF d_pred

GATE FEATURES (per-well, observable at test time): seed_std_max (PF self-disagreement),
  knn_known_rmse (KNN known-zone fit), nbr_dist_meanK (offset density), gs_clean (typewell match).
  true_drift_max is a LABEL — analysis only, NEVER a feature.

FOLDS / HONEST RULE:
- PRIMARY = fold_well (5-fold, each well its own group). CONSERVATIVE = fold_tw (typewell_group 5-fold:
  duplicated typewells share a fold -> blocks typewell leakage; [[typewell dedup]] mandate). REPORT BOTH.
- GBDT: train on points whose well's fold != f, predict fold==f, accumulate OOF over all 5 folds, then eval_oof_points.
- Any model's features must NOT include d_true or any label. Gate feats are per-well aggregates (no leak).

BASELINES (pooled, 773). ALREADY ESTABLISHED honest numbers (reproduce them, don't just trust):
  persistence 15.9099 | PF 11.0791 | KNN 12.2919 | global_shrink(PF*0.78) 10.5518 | cloud-plane 9.98 (prior target).
  ★ GLOBAL PF+KNN linear blend (a=0.596,b=0.581) honest OOF = ~9.50 (fold_well 9.51 / fold_tw 9.50, both agree =>
     no leakage, robust). This ALREADY beats PF and cloud-plane. This is THE BAR.
  ★ Analytic GATED-linear (gate feats modulate a,b) OVERFITS: best at ridge=300 (~collapses to global) and is
     WORSE honest (9.63 well / 9.92 tw). => gate features do NOT add to a global blend in a linear model.
  ★ per-well LINEAR oracle (label) ceiling = 5.5661. best-of-3 oracle 7.5735.
  So your model is INTERESTING only if it beats the GLOBAL BLEND ~9.50 on BOTH fold_well AND fold_tw honestly.
  Beating only fold_well (not fold_tw) = typewell leakage, not real.

DELIVERABLE: save your script to ${EXP}/<assigned>.py, save OOF if useful, return the structured result.
in-sample is meaningless; report OOF (well + tw). Be honest about overfit (well_oof << tw_oof = typewell leakage).
`

const STACK_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['model', 'script', 'well_oof', 'tw_oof', 'beats_global', 'config', 'notes'],
  properties: {
    model: { type: 'string' },
    script: { type: 'string' },
    well_oof: { type: 'number', description: 'pooled RMSE, well 5-fold OOF (primary)' },
    tw_oof: { type: 'number', description: 'pooled RMSE, typewell-group 5-fold OOF (conservative)' },
    well_perfold: { type: 'array', items: { type: 'number' } },
    in_sample: { type: 'number' },
    global_blend_ref: { type: 'number', description: 'S.honest_cv with fit_global (well fold), should be ~9.51' },
    beats_global: { type: 'boolean', description: 'well_oof<9.50 AND tw_oof<9.50 (beats the global PF+KNN blend)' },
    gate_feature_value: { type: 'string', description: 'did the gate features help vs global blend? evidence' },
    config: { type: 'string' },
    notes: { type: 'string' },
  },
}

const VARIANTS = [
  { file: 'stack_global.py', model: 'global+gated linear blend (sufficient-stats, analytic)',
    spec: `Run S.print_baselines(sw) first (report per-well linear oracle = ceiling). Then:
    (1) global linear blend via S.honest_cv(sw, S.fit_global, lambda s,ab:(np.full(len(s),ab[0]),np.full(len(s),ab[1]))) — wait,
        S.fit_global returns (a,b); write a tiny apply that broadcasts. Report well_oof & tw_oof.
    (2) gated linear blend: S.honest_cv(sw, lambda s: S.fit_gated_linear(s, S.GATE_FEATS, ridge), S.apply_gated_linear)
        for ridge in [1,3,10,30,100]. Pick best by tw_oof (conservative). Report whether gating beats the global blend
        out-of-sample (this isolates the VALUE OF THE GATE FEATURES in a clean analytic model). Set global_blend_ref.` },
  { file: 'stack_lgbm.py', model: 'LightGBM per-point meta-stacker',
    spec: `Per-point GBDT predicting d_true. Features: d_pf, d_knn, md_since, and per-well gate feats broadcast to points
    (seed_std_max, knn_known_rmse, nbr_dist_meanK, gs_clean) + engineered (d_pf-d_knn) disagreement, |d_pf|, |d_knn|.
    Build the per-point feature matrix by joining sw gate cols via well_idx. GroupKFold by well using
    S.fold_of_points(pts, sw, 'fold_well'): for f in 0..4 train where fold!=f predict fold==f -> OOF; S.eval_oof_points.
    Then repeat with fold_tw for tw_oof. Tune modestly: num_leaves in [31,63], learning_rate 0.03-0.05,
    n_estimators 300-800 (early-ish), min_child_samples large (e.g. 200-2000) to avoid per-well memorization.
    Watch for well_oof << tw_oof (typewell leakage). Report best config by tw_oof.` },
  { file: 'stack_catboost.py', model: 'CatBoost per-point meta-stacker',
    spec: `Same per-point setup & features & folds as the LightGBM variant, but CatBoostRegressor
    (depth 4-8, learning_rate 0.03-0.06, iterations 300-1000, l2_leaf_reg moderate). Use eval on a holdout fold for
    early stopping WITHIN train only (never the val fold). Report well_oof and tw_oof and best config.` },
  { file: 'stack_gated_gbdt.py', model: 'per-well gated weights via GBDT on oracle (a,b)',
    spec: `Alternative gated approach. Compute per-well oracle (a*,b*) = S.oracle_perwell(sw). Train two small
    GBDTs (LightGBM) to predict a* and b* from gate feats [seed_std_max, knn_known_rmse, nbr_dist_meanK, gs_clean]
    with sample_weight = n (so big wells matter), honest via fold_well/fold_tw (train on train wells, predict val wells).
    Apply predicted (a_w,b_w) with S.pooled_blend on the val fold. This keeps the blend per-well & interpretable but
    lets weights depend nonlinearly on gates. Report well_oof, tw_oof, and which gate feature drives the weights
    (feature importance). Compare to the analytic gated-linear and to global.` },
]

phase('Bakeoff')
const results = (await parallel(VARIANTS.map(v => () =>
  agent(
    `${CONTEXT}\n\n=== YOUR STACKER ===\nModel: ${v.model}\nSave to: ${EXP}/${v.file}\n${v.spec}\n\n` +
    `Report well_oof (fold_well) and tw_oof (fold_tw) honest pooled RMSE, per-fold (well), in_sample, ` +
    `global_blend_ref (S.honest_cv with fit_global on fold_well ~9.51), beats_global (well_oof<9.50 AND tw_oof<9.50), ` +
    `and gate_feature_value (did gates help vs the plain global blend?). Be skeptical of well_oof << tw_oof (typewell leakage).`,
    { label: `stack:${v.file.replace('stack_', '').replace('.py', '')}`, phase: 'Bakeoff', schema: STACK_SCHEMA }
  )
))).filter(Boolean)

const ranked = results.slice().sort((a, b) => (a.tw_oof ?? 99) - (b.tw_oof ?? 99))
const winners = ranked.filter(r => r.beats_global).slice(0, 2)
log(`Bakeoff done: ${results.length} stackers. best tw_oof=${ranked[0]?.tw_oof} (${ranked[0]?.model}). ${winners.length} beat the global blend.`)

let verifications = []
if (winners.length > 0) {
  phase('Verify')
  const VER_SCHEMA = {
    type: 'object', additionalProperties: false,
    required: ['model', 'verdict', 'leakage', 'ablation', 'reason'],
    properties: {
      model: { type: 'string' },
      verdict: { type: 'string', enum: ['solid', 'leaky', 'fragile', 'marginal'] },
      reproduced_well_oof: { type: 'number' },
      reproduced_tw_oof: { type: 'number' },
      leakage: { type: 'string', description: 'well vs typewell-group gap analysis' },
      ablation: { type: 'string', description: 'per gate-feature drop -> well_oof delta' },
      reason: { type: 'string' },
    },
  }
  verifications = (await parallel(winners.map(w => () =>
    agent(
      `${CONTEXT}\n\n=== ADVERSARIAL VERIFY ===\nStacker "${w.model}" (script ${EXP}/${w.script}) claims ` +
      `well_oof=${w.well_oof}, tw_oof=${w.tw_oof}. REFUTE it:\n` +
      `1) Re-run its script / re-evaluate independently. Confirm well_oof AND tw_oof reproduce.\n` +
      `2) LEAKAGE: quantify well_oof vs tw_oof gap. If tw_oof is much worse (typewell-group leakage) or tw_oof>=11.08, ` +
      `the well_oof gain is partly typewell leakage -> verdict 'leaky'. Confirm no feature uses d_true / labels.\n` +
      `3) ABLATION: drop each gate feature (seed_std_max, knn_known_rmse, nbr_dist_meanK, gs_clean) one at a time, ` +
      `re-measure tw_oof. Report which features actually add. If none add over a plain global blend -> 'marginal'.\n` +
      `4) ROBUSTNESS: does it beat PF (11.08) and the global blend on EVERY well-fold? If it flips on a fold -> 'fragile'.\n` +
      `Only 'solid' if it robustly beats PF on both fold schemes with no leakage and >=1 gate feature genuinely adds.`,
      { label: `verify:${(w.model || 'cand').slice(0, 18)}`, phase: 'Verify', schema: VER_SCHEMA }
    )
  ))).filter(Boolean)
}

return {
  baselines: { persistence: 15.9099, PF: 11.0791, KNN: 12.2919, global_shrink: 10.5518, oracle_best_of_3: 7.5735, cloud_plane: 9.98 },
  bakeoff: ranked.map(r => ({ model: r.model, script: r.script, well_oof: r.well_oof, tw_oof: r.tw_oof,
    in_sample: r.in_sample, global_blend_ref: r.global_blend_ref, beats_global: r.beats_global,
    gate_feature_value: r.gate_feature_value, config: r.config, notes: r.notes })),
  winners_count: winners.length,
  verifications,
}
