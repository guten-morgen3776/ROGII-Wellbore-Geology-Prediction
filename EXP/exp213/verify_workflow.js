export const meta = {
  name: 'exp213-verify',
  description: 'exp213 5アーム多様性ブレンドの敵対検証(独立再現/pf211忠実性/fold頑健性/easy-harm・thin-tail)',
  phases: [
    { title: 'Verify', detail: '4 independent skeptics rebuild from raw npz and try to refute' },
    { title: 'Synthesize', detail: 'reconcile verdicts into GO/NO-GO' },
  ],
}

const PY = 'EXP/exp008/.venv/bin/python'
const ROOT = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction'
// recommended weights injected via args (pf,hgb,cnn,warp,pers). fallback = placeholder.
const W = (args && args.weights) || {
  priv: [0.10, 0.55, 0.20, 0.20, -0.10],
  safe: [0.20, 0.50, 0.20, 0.15, -0.10],
  base: [0.374, 0.418, 0.308, 0.0, -0.10],
}
const CLAIMED = (args && args.claimed) || 'see EXP/exp213/final_ops_exp211.csv'

const VERDICT = {
  type: 'object',
  properties: {
    claim: { type: 'string' },
    verified: { type: 'boolean' },
    measured: { type: 'string', description: '主要な実測値(数値)を簡潔に' },
    discrepancy: { type: 'string', description: '私の harness 値との食い違い(あれば)。無ければ "none"' },
    refutation_attempt: { type: 'string', description: '反証を試みた手段と結果' },
    notes: { type: 'string' },
  },
  required: ['claim', 'verified', 'measured', 'discrepancy'],
}

const COMMON = `
あなたは exp213(ROGII wellbore geology, RMSE 予測)の 5アーム多様性ブレンドを**独立に再現して反証を試みる**懐疑エージェント。
作業ディレクトリ: ${ROOT}。Python は ${PY}(exp008 arm64 venv、numpy/pandas/scipy あり)を使う。
一時スクリプトは scratchpad に書いて実行してよい。**私(親)の EXP/exp213/blend213.py・strategies213.py は使わず**、raw から自前で組むこと(独立性が価値)。

■ 5アームの per-point OOF(全て exp034 canonical 3,783,989点 / 773井, delta=pred−last_tvt 空間, 同一 well 順):
  - well/target: np.load('EXP/exp178/arms178.npz') の 'well'(<U8),'target'(=true−last)。
  - cnn: 同 npz の 'cnn'。
  - hgb: np.load('EXP/exp202/oof_aug_top50.npz')['d_sub1']。
  - warp: z=np.load('EXP/exp207/oof_raw.npz'); delta = (z['pred'].astype(f8) − z['true'].astype(f8)) + target
          (z の well 順 = np.repeat(z['wid'], z['n']) が arms178['well'] と一致することを確認せよ)。
  - pf(exp211 winner): np.load('EXP/exp213/oof_pf_arms.npz')['winner211']。
  残差 r_a = arm_a − target。per-well Gram G[w,a,b]=Σ_pt r_a r_b(井ごと)。affine ブレンド(Σw=1)の
  per-well SSE = wᵀG_well w(真値相殺 → leak-free)。pooled RMSE = sqrt(ΣSSE/Σn)。集計検算: pers arm(=0)の
  pooled = 15.9099 でなければ整列バグ。
■ projection(exp094): import sys; sys.path.insert(0,'EXP/exp094'); import postproc;
  postproc.projection(blend, well, md_since, dz, deg=4, raw_w=0.30)。geom は np.load('EXP/exp119/baseline_cache.npz')
  の 'well','md_since','dz'(arms178['well'] と同順であることを確認)。projection は最終ブレンドに1回だけ。
■ 推奨重み(pf/hgb/cnn/warp/pers): priv=${JSON.stringify(W.priv)}, safe=${JSON.stringify(W.safe)},
  exp209_dropin(warp0)=${JSON.stringify(W.base)}。私の harness の主張値: ${CLAIMED}。
`

const RECOMPUTE = COMMON + `
【あなたの担当 = 独立再現】raw から 5アームを組み、以下を自前計算し私の値と照合せよ:
 1) flat 検算: pers pooled = 15.9099 か。
 2) exp209_dropin(warp0)の pooled RMSE(raw)と projection 込み。私の主張は raw≈8.17 / +proj≈8.009。一致するか。
 3) 推奨 priv / safe 重みの pooled(raw)と +proj。EXP/exp213/final_ops_exp211.csv の cv_raw/cv_proj と 1e-3 以内で一致するか。
 4) warp を除いた 4アーム最適 vs 5アーム最適の差(=warp 追加の純利得)を自分で概算。
反証: もし私の値と食い違えば、どこで(整列/projection/重み)食い違うか特定して報告。verified=全項一致なら true。`

const FAITHFUL = COMMON + `
【あなたの担当 = pf211 OOF 忠実性】EXP/exp213/oof_pf_arms.npz が exp211 の per_well8.csv を再現するか独立検証:
 1) oof_pf_arms.npz の各成分 arm(base,combined,beam,selector,uk,stiff,selector_decorr)について、井ごとの
    Gram 対角 Σ(arm−target)² を計算し、EXP/exp211/per_well8.csv の g_i_i(列 idx: base=0 combined=1 beam=2
    selector=3 pers=4 uk=5 stiff=6 selector_decorr=7)と比較。全773井の最大相対差を報告(期待 <1e-5; float 丸め程度)。
 2) winner211 の pooled RMSE を計算。exp211 honest CV 9.571(per_well8 から: selector_decorr anchor + dis(decorr,combined)
    gate μ1.904763/σ3.259808/α1/τ1 の UK 救済)と一致するか。※winner211 は既にゲート適用済の per-point。
 3) g_r>0 の井数(oof_pf_arms['g_r'])が exp211 winner の発火 ~62井と整合するか。
反証: 成分 arm が per_well8 と大きくずれる/winner が 9.571 から外れるなら再生成バグ。verified を判定。`

const ROBUST = COMMON + `
【あなたの担当 = 重み選択の overfit 検証(nested fold)】5アーム per-well Gram を組み:
 1) typewell_group(EXP/exp019/cache_well_stats.csv の 'wid','typewell_group')で 5-group-fold を作る。
 2) 各 fold: train 井のみで convex(pf/hgb/cnn/warp≥0, Σ=1−pe)+ pers de-shrink pe∈[0,−0.2] を grid か QP で
    最適化 → held-out 井で per-well SSE を評価。全 fold の held-out SSE を pool。
 3) この OOF-selected pooled を (a) full-773 で選んだ重みの pooled と (b) exp209_dropin(warp0)の pooled と比較。
 4) group-bootstrap(3000)で OOF-blend − exp209_dropin の Δ, P(改善), 95%CI, p95。
反証: OOF 選択 pooled が full 選択より大きく劣化(=weight overfit)、または exp209 を有意に超えないなら NO-GO。
warp 追加利得が out-of-selection でも残るかを判定。verified を報告。`

const EASYHARM = COMMON + `
【あなたの担当 = easy-harm / tail 集中 / thin-tail】推奨 priv 重み vs exp209_dropin(warp0)で:
 1) pf-well-rmse(sqrt(G[:,pf,pf]/n))で層別[<8,8-12,12-18,18-30,>30]。各層の pooled RMSE(exp209 vs priv)と Δ。
    <8 の易井で priv がどれだけ悪化するか(easy-harm)を定量。
 2) 井別 ΔSSE=SSE_priv−SSE_base を降順/昇順に見て、総利得のうち worst-K 井(K=5,10,50)が占める割合。
    利得が少数井集中(thin-tail)か、広く分布(頑健)か。
 3) group-bootstrap で p95(上振れ)が負か(=thin-tail でない)。
 4) warp の LB−CV=−1.89 favorable gap を踏まえ、private 転移リスクを定性評価
    (honest CV=private 期待だが tail 利得が warp の favorable draw に依存していないか)。
反証: 利得が worst 数井集中 & p95>0 & easy-harm 大なら「pooled は勝つが private 危険」。verified=頑健なら true。`

// ---- Phase 1: 4 independent skeptics in parallel ----
phase('Verify')
const [recompute, faithful, robust, easyharm] = await parallel([
  () => agent(RECOMPUTE, { label: 'independent-recompute', phase: 'Verify', schema: VERDICT, effort: 'high' }),
  () => agent(FAITHFUL, { label: 'pf211-faithfulness', phase: 'Verify', schema: VERDICT, effort: 'high' }),
  () => agent(ROBUST, { label: 'fold-robustness', phase: 'Verify', schema: VERDICT, effort: 'high' }),
  () => agent(EASYHARM, { label: 'easy-harm-thin-tail', phase: 'Verify', schema: VERDICT, effort: 'high' }),
])

// ---- Phase 2: synthesize ----
phase('Synthesize')
const SYNTH = `あなたは exp213 5アーム多様性ブレンド(exp209 に warp アーム追加 + PF を exp211 に差替)の検証を統合する主査。
以下は 4 独立スケプティックの verdict(JSON)。矛盾・未解決の懸念を洗い出し、総合判定を下せ。
- independent-recompute: ${JSON.stringify(recompute)}
- pf211-faithfulness: ${JSON.stringify(faithful)}
- fold-robustness: ${JSON.stringify(robust)}
- easy-harm-thin-tail: ${JSON.stringify(easyharm)}
総合判定は: (1) warp 追加+exp211 差替の honest-CV 利得は実在・頑健か, (2) leak-free/faithful か,
(3) 提出すべき推奨操作点(priv か safe か)と理由, (4) 残る最大の注意点, を簡潔に。`
const SYNTH_SCHEMA = {
  type: 'object',
  properties: {
    overall: { type: 'string', enum: ['GO', 'GO-WITH-CAVEAT', 'NO-GO'] },
    gain_real: { type: 'boolean' },
    leak_free_faithful: { type: 'boolean' },
    recommend: { type: 'string', description: 'priv / safe / both のどれをどの枠で提出すべきか' },
    top_caveat: { type: 'string' },
    reconciliation: { type: 'string', description: 'スケプティック間の矛盾の解消' },
  },
  required: ['overall', 'gain_real', 'leak_free_faithful', 'recommend', 'top_caveat'],
}
const synth = await agent(SYNTH, { label: 'synthesis', phase: 'Synthesize', schema: SYNTH_SCHEMA, effort: 'high' })

return { recompute, faithful, robust, easyharm, synth }
