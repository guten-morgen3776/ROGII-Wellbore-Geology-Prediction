# exp082 — 形状ベースDTW (Derivative DTW, 値でなく"形"で照合) honest 773フル

## 施策(ユーザ指摘の核心: 人間は数値でなく形を見る)

ユーザ指摘: exp081は結局「値の差 (t_gr−h_gr)²」=数値を見ていた。人間は数値でなく**形**を見る、形が全て。
→ 局所コストを「値」でなく「**z正規化した微分(=形, 振幅/オフセット不変)**」にする = **Derivative DTW(DDTW)**。

実装(三本柱+形状コスト): ①重ガウシアン平滑→その微分(大構造の傾き) ②単調DTW(down/up GRコスト最小を選択=honest)
③Sakoe-Chibaバンド `|TVT−last_known|≤B`(PS中心,honest)+傾き上限。局所コスト rep を切替:
`ddtw`(z微分の差) / `znorm`(z値の差) / `sign`(微分符号一致=上下パターン) / `ddtw+z`。
loader は exp080(torch非依存複製)再利用。実行 `EXP/exp042/.venv/bin/python EXP/exp082/run_shape_dtw.py`(+ diag.py)。

## 結果(honest 773フル, pooled RMSE ft)

- **[SANITY] persistence = 15.9099**(健全)
- **形状DDTW最良 = 16.0253(s40 B10 sl0.5)= persistence比 +0.12ft**(ほぼ同)。
- **★形状にすると暴走が消えた**: 値DTW(exp081)は17.40で破綻多発だったが、形状DDTWは16.03で安定。
  = ユーザの「形＞数値」は挙動の頑健性として**正しかった**(振幅/オフセット不変が誤対応の暴走を抑制)。
- だが **persistenceは超えない**。バンド狭めるほど良い(B10=16.03 < B25=16.52)=動かすほど悪化は不変。

### 井別診断(diag.py): なぜ超えないか
- **tight(最良16.03): 平均TVT移動わずか1.08ft**(=ほぼ動いていない)。改善109井/悪化158井/不変506井。
- **loose(16.52): 平均移動3.90ft、改善183井/悪化442井**(動かすほど害が激増)。
- = 形状DTWの最良は「ほぼ動かさない=persistence」。GRがTVTを動かすほど助ける井より壊す井が多く net悪化。

## 結論・採否

**棄却(ただし最善挙動)。** ユーザの「形で照合(DDTW)」は registration系で**最も頑健**(値DTWの破綻を解消し
persistenceに最近接16.03)。だが honest 773フルで persistence を超えられず、そこへ**収束**する。
理由は exp078/080/081 と同一の情報の不在: 評価ゾーンは水平で GRの縦profileを未サンプル、水平GRの形すら
大半は横方向の岩相変化(exp073)。形を完璧に合わせても、合わせる相手(縦signal)が無いので動かしようがない
(=最良は移動1ft≒persistence)。

**4方式の収束(決定的)**: 点ごとViterbi15.81 / 形状DDTW16.03 / 値DTW17.40 / 形状NCC18.30 ——
点/形 × 値/微分 × 自由/DTW × 生/重smooth × ソフト/物理バンド を尽くしても、最良動作点は
「ほぼ動かさない=persistence」。standalone GRレジストレーションでの 11ft は到達不能を四重に実測確証。
GRの使い道は絶対測位でなく近傍幾何(exp070 13.0)へのstack部品/level補正。
関連: [[gr-registration-standalone-ceiling]] [[exp073-gr-match-ceiling]] [[exp066-which-is-geometry-not-gr]]
前段 EXP/exp078, EXP/exp080, EXP/exp081。
