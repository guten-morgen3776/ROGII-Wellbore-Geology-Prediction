export const meta = {
  name: 'exp171-miss-analysis',
  description: 'exp171: per-band step-by-step miss characterization + adversarial verification of headline claims',
  phases: [
    { title: 'BandDive', detail: 'one agent per difficulty band A-F reads exemplar digests -> step-by-step narrative' },
    { title: 'Verify', detail: 'adversarially verify 6 headline claims against traces_steps.parquet' },
    { title: 'Synthesize', detail: 'merge into taxonomy + next-step levers' },
  ],
}

const DIR = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp171'
const VENV = '/Users/aokitenju/.venvs/numba311/bin/python'

const CONTEXT = `
exp171 は exp160 の numba_grid PF(honest CV 10.7248 / LB 8.929, bit一致で再現済)を
773 井 全 3,783,989 評価点で計装したもの。PF は各 step で pos=TVT+Z を運動モデルで進め、
eg=interp(tvt, typewell TVT->GR) と観測GR の残差で尤度重み付け(gs=GR雑音scale, clip)。
pred = 128-seed lik 重みアンサンブル平均。err=pred-true。
作業ディレクトリ ${DIR}。venv python は ${VENV}。
主要ファイル: traces_steps.parquet(per-step 全診断量), wells_analysis.csv(per-well),
episodes.csv(逸脱エピソード), band_stats.json(帯集計), narrative/exemplars/<band>__<wid>.csv(代表井 segment digest).
per-step 列: err, dist_ps(PS距離), seed_std_u(アンサンブル不一致), grad_true(|dGR/dTVT|),
gr_res_pred/gr_res_true(GR残差@予測/@真), d_true(真TVT step差=断層), p10/p90(seed分位).
segment digest の state = LOCK(|err|<=2) / DRIFT(2<|err|<=5) / LOST(|err|>5)。
`

const BAND_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['band', 'trajectory_shape', 'onset', 'gr_following', 'seed_behavior', 'recovery', 'exemplars', 'key_takeaway'],
  properties: {
    band: { type: 'string' },
    trajectory_shape: { type: 'string', description: '典型的な軌跡の形(lock期間→転移→LOST等)を具体的step/距離で' },
    onset: { type: 'string', description: 'いつ・どのPS距離で・何をトリガに外し始めるか' },
    gr_following: { type: 'string', description: 'step単位でGRにどう追従/外すか。alias(予測が真よりGRに合う)vs impotent(GRが弱く戻せない)の別を数値で' },
    seed_behavior: { type: 'string', description: 'seed_std(自信)がLOST中どう振る舞うか' },
    recovery: { type: 'string', description: '外した後 回復するか/そのままか、割合と機序' },
    exemplars: { type: 'array', items: { type: 'object', additionalProperties: false,
      required: ['wid', 'rmse', 'step_story'],
      properties: { wid: { type: 'string' }, rmse: { type: 'number' }, step_story: { type: 'string' } } } },
    key_takeaway: { type: 'string' },
  },
}

const VERDICT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['claim_id', 'supported', 'measured', 'evidence'],
  properties: {
    claim_id: { type: 'string' },
    supported: { type: 'string', enum: ['yes', 'partial', 'no'] },
    measured: { type: 'string', description: '自分で走らせたクエリの実測値' },
    evidence: { type: 'string', description: '走らせた1行クエリと結果の要約' },
    caveat: { type: 'string' },
  },
}

const BANDS = [
  ['A_locked', 'rmse<2, 46井, SSE0.1%'],
  ['B_good', 'rmse2-4, 208井, SSE2.2%'],
  ['C_moderate', 'rmse4-7, 211井, SSE7.0%'],
  ['D_poor', 'rmse7-12, 179井, SSE17.3%'],
  ['E_bad', 'rmse12-25, 101井, SSE30.6%'],
  ['F_catastrophic', 'rmse>25, 28井, SSE42.8%'],
]

phase('BandDive')
const bandResults = await parallel(BANDS.map(([b, desc]) => () =>
  agent(
    `${CONTEXT}\nあなたは難易度帯 ${b}(${desc})専門のアナリスト。\n` +
    `手順: (1) ${DIR}/narrative/band_${b}_wells.csv を Read(この帯の井一覧+per-well統計)。\n` +
    `(2) ${DIR}/narrative/exemplars/${b}__*.csv を全て Read(代表井の segment digest = step軌跡の畳込み)。\n` +
    `(3) 必要なら ${VENV} で traces_steps.parquet を該当 wid で絞ってstep生値を確認してよい。\n` +
    `目的: この帯の PF が「各stepでGRにどう追従し、どのPS距離で・何をトリガに外し、回復するか」を\n` +
    `**具体的な step/距離/数値付き**で特徴づける。alias(予測が真よりGRに合う=非一意誤マッチ)と\n` +
    `impotent(予測は真よりGRに合わない=運動で流されGRが弱くて戻せない)を必ず数値で区別せよ。\n` +
    `代表井2-3本は onset step と LOST の長さ・peak err・seed_std を挙げて step_story を書け。`,
    { label: `dive:${b}`, phase: 'BandDive', schema: BAND_SCHEMA, agentType: 'general-purpose' }
  ).then(r => ({ band: b, ...r }))
))

phase('Verify')
const CLAIMS = [
  ['C1_tail', 'E+F 帯(rmse>12, 129井)が pooled SSE の 73% を占める重テール。wells_analysis.csv で rmse^2*n を band 集計して確認/反証せよ。'],
  ['C2_onset', '難しい井ほど PS に近い距離で外し始める(episodes.csv の pre_locked でなく first onset、band別 dist_start 中央値が A>F と単調減少)。反証せよ。'],
  ['C3_confident', '尾(E/F)の破綻は「アンサンブル発散」でなく「自信を持ったコヒーレント漂流」。すなわち LOST step の seed_std_u は誤差の割に低く、seed発散トリガ率は A(0.55)→F(0.08)と減少する。traces/episodes で確認/反証。'],
  ['C4_alias', 'GR-alias(|gr_res_pred|<|gr_res_true|=予測が真よりGRに合う)は lost step で ~43% で、全 step の ~43% と同じ=lost を識別しない(尾を駆動しない)。parquet で lost/全 の割合を出して確認/反証。'],
  ['C5_flat', 'GR局所平坦(grad_true 小)は誤差を説明しない: corr(grad_true, |err|) ≈ 0.02。parquet で相関を計算し確認/反証。'],
  ['C6_underfollow', 'F(catastrophic)井のみ真のTVT運動を追従不足(per-well span_pred/span_true 中央値≈0.68)、A-E は≈1.0。parquet groupby wix で span 比を出し band 別中央値で確認/反証。'],
]
const verdicts = await parallel(CLAIMS.map(([id, claim]) => () =>
  agent(
    `${CONTEXT}\nあなたは懐疑的検証者。次の主張を **自分で ${VENV} を使い traces_steps.parquet /` +
    ` wells_analysis.csv / episodes.csv にクエリを走らせて** 検証せよ。既存の集計を鵜呑みにせず再計算する。\n` +
    `主張[${id}]: ${claim}\n` +
    `pandas で1-2本のクエリを実行し、実測値を出して supported(yes/partial/no)を判定。数値がズレたら正しい値を measured に。`,
    { label: `verify:${id}`, phase: 'Verify', schema: VERDICT_SCHEMA, agentType: 'general-purpose' }
  )
))

phase('Synthesize')
const synth = await agent(
  `${CONTEXT}\n以下は帯別分析と主張検証の結果(JSON)。これを統合し、\n` +
  `(A) exp160 PF の「難易度帯 × 外し方」の決定版タクソノミー(各機序が SSE のどれだけを占めるか)、\n` +
  `(B) 次施策のレバー(どの機序が最も割に合うか。thin-tail転移リスクも一言)、\n` +
  `を日本語で簡潔にまとめよ。検証で反証/修正された主張があれば必ず訂正を反映。\n\n` +
  `帯別分析:\n${JSON.stringify(bandResults, null, 1)}\n\n検証結果:\n${JSON.stringify(verdicts.filter(Boolean), null, 1)}`,
  { label: 'synthesize', phase: 'Synthesize', agentType: 'general-purpose' }
)

return { bandResults, verdicts: verdicts.filter(Boolean), synthesis: synth }
