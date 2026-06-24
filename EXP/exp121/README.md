# exp121 — PFの逐次予測を「二峰性 → 平均を取る」視点で分解

## 問い(ユーザ)
[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] / [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]]
で「PFがズレるきっかけは運動モデルの dip 誤差で、GRの多峰性を吸収できず逐次予測で誤差が累積する」とした。
**多峰性を吸収できない**とは、近傍(prior帯)に「真TVTでのGRフィットと**同等か それ以上**にフィットするGRシグナル」が
存在し、PFがそちらに引っ張られること、と解釈できる。
→ **深度の答えが二峰になるなら、とりあえず *モードの平均* を取るのが現実的な答え**ではないか。
この視点で **PFの各 step の逐次予測を分解**せよ(exp121)。

## 方法(全て train 773 honest, pooled RMSE)
- `pf_modes.py` … 本番PF(尤度加重 multi-seed アンサンブル, `pf_core` と同一ハイパラ)を計装。
  各 step で **GR尤度の局所モード検出**(honest: prior中心 = 直前PF推定をmotion伝播 / 窓 ±W=18ft, prior σ=8ft)、
  さらに **oracle窓(center=真値)** で「真より良く合う近傍競合(=罠)」の `likratio = best_alt_lik/truth_lik` を測定。
- `run_stepmodes.py` … 773井で per-step 分解 → 罠率・二峰率・モード平均読み出し vs PF。
- `run_intervention.py` … in-loop 介入の factorial(`baseline` 生多峰GR → `maponly` 支配モードへcommit →
  `postmean` 局所posterior重心=連続平均)。`baseline→maponly`=平滑化の寄与, `maponly→postmean`=平均の寄与。
- `run_seedmodes.py` … 多峰性が*実際に現れる*場所=**seed発散**で「平均を取る」を読み出し器として検証
  (`lw`尤度加重 / `mean` / `median` / `trim20` / `modeaware`二峰時のみmean / `spreadgate` seed分散gate)。発散井/非発散井で条件付き。
- 図 `fig1`(例井の逐次トレース)/`fig2`(井レベル: 二峰・罠は失敗を予測するか)/`fig3`(介入結果)。

**サニティ(集計の正しさ)**: pooled flat persistence = **15.9099**(公式CV一致 → ハーネスの集計は公式773 CVと同一)、
pooled baseline PF(16seed) = **11.31**(= [[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] の 11.169(32seed)と整合)。

## 結論(要約)
> **ユーザの「機序」描像は正しい。だが「平均を取る」は *発散の尾だけ* を救い *本体を悪化* させる hedge で、純利得は出ない。**
> 多峰性(GR非一意)は **96% の step で普遍に存在する背景定数**(=どの井・どの step が失敗するかを判別しない)。
> 「平均」が効くのは、答えが**実際に割れている**所(seed発散)だけ。そこは [[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]
> の `selector`(発散検知→persistence縮約)が既に捉えている方向で、本筋は GR-mode-averaging ではなく **persistence復元力**。

### A. 前提は正しい: 「真より良く合う近傍競合」は普遍的に存在する(96%)
- **罠率 frac_trap = 0.957**: ±18ft 内に「真位置と同等以上にGRが合う点」が **96% の step** で存在する
  (中央 `likratio ≈ 1.0`)。ユーザの「近傍に同等以上のGRシグナルがある」は**実測で真**。
  [[exp074-spike-only-matching]] の dominance≈1.10 / [[exp090-gr-spectrum-is-scale-free-redbnoise]] のスケール不変性と整合
  (GRは至る所 非一意)。
- **だが罠は浅い**: `likratio` 中央 1.0 = 競合は真と「並ぶ」だけで圧倒はしない。motion prior(σ8ft)がほとんどの場合
  これを解消し、**posterior が二峰になるのは 19% の step だけ**。

### B. 二峰/罠は *失敗を予測しない*(背景定数; exp097 と一致)
- 井レベル Spearman(rmse_pf と): 罠率 **+0.182** / 中央likratio **+0.193** / **二峰率 −0.074(null)** / モード数 −0.134。
  = 二峰・罠は失敗を**ほとんど説明しない**。
- **乖離 onset 直前40step の罠率 = 0.982 ≈ 全体 0.957**, 二峰率 0.171 ≈ 0.195 = **onset前に多峰は増えない**。
  → 多峰は departure の **引き金ではない**(引き金は dip誤差; [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]])。
  多峰は「ドリフトを真値へ戻せない」**受動的な土壌**(復元力欠如)として効くだけ。

### C. 「平均を取る」は読み出しでは効かない(PFは既に平均している)
- モード平均読み出し pooled **11.35** ≈ PF **11.31**(僅かに悪化)。二峰stepに限っても PF 12.85 vs modeavg 12.87 = ほぼ同じ。
  理由: PFの推定は**そもそも posterior の重み付き平均**。明示的なモード平均と一致する。
- 剥離後は窓内モードが**真値を含まない**(oracle 最近傍モードでも 10.23 = PF 11.31 から僅か1.1ft)。
  → **平均は「剥離後の救済」にならない**(fig1: モード平均(緑)≈PF(赤)が一貫)。

### D. in-loop 介入の factorial: 生GRを単峰ソフトに置換すると悪化、平均は最悪
773 honest CV(全て同一 motion/seed/ハイパラ, 測定更新だけ差替):

| variant | pooled RMSE | Δ vs baseline |
|---|---|---|
| persistence | 15.91 | — |
| **baseline(生多峰GR)** | **11.31** | — |
| maponly(支配モードへcommit) | 21.25 | **+9.94** |
| postmean(局所posterior重心=平均) | 45.65 | **+34.35** |

- **factorial 分解**: `baseline→maponly = +9.94`(平滑化=広帯域で測定更新を置換するだけで大悪化)、
  `maponly→postmean = +24.41`(**平均は commit より さらに桁違いに悪い**)。
- 機序: ±18ft 帯の生GR地形は競合ピーク(GR雑音)が湧いては消える。**重心(平均)はそれらを積分して**
  ターゲットが激しく動き、フィルタが彷徨って暴走する。commit(argmax)は単一点を選ぶだけまだマシ。
  → **生GRの tight 雲(暗黙の正則化)が最良。in-loop でモードを見せて commit/平均させると悪化、平均は最悪。**
  これは前段「近傍に同等GR競合が普遍(96%)」の必然的帰結(平均する相手の大半は地質でなく雑音)。
- **条件付き(発散井15 vs 非発散758, per-well平均)**: maponly は**発散井では改善**(40.8→30.5, 73%の井でbaseline超え)
  だが非発散を破壊(7.5→17.0)。**postmean(平均)は発散井ですら悪化**(40.8→51.7)=**広帯域の平均は至る所有害**。
  「commit は尾を救う / 平均は救わない」=ユーザ案の文字通りの in-loop 平均は逆効果。

### E. 「平均」が効く唯一の場所 = seed発散(だが条件付き・純利得は負)
多峰性が*実際に分岐として現れる*のは seedアンサンブル(別々のTVTモードへ収束; exp096)。32seed の
各 step 予測 {p_s} を読み出すだけ(再学習なし)。**サニティ: lw=11.1690 = exp096 の 11.169 完全一致**。

| 読み出し | 全体 | 発散井(16) | 非発散井(757) |
|---|---|---|---|
| **lw(尤度加重=本番)** | **11.17** | 41.77 | **9.34** |
| mean(seed等加重平均) | 11.86 (+0.70) | **38.73**(−3.0) | 10.45 |
| median | 12.40 (+1.23) | 40.54 | 10.92 |
| trim20 | 12.08 (+0.91) | 39.54 | 10.63 |
| modeaware(seed二峰時のみmean) | 11.53 (+0.36) | 39.65 | 9.98 |
| spreadgate(seed std>5で median) | 12.26 (+1.10) | 40.44 | 10.77 |

- **平均は発散井を救う**(mean 38.73 < lw 41.77, −3.0ft)=ユーザ直感「割れてるなら平均」は**発散井では正しい**。
- **だが本体(757非発散井)を悪化**(mean 10.45 > lw 9.34, +1.1ft)。発散井は16/773で母数小、本体の劣化が pooled を支配 → **全体は純負(+0.36〜+1.23)**。
- **最善の hedge = modeaware**(必要な時だけ平均, +0.36)でも lw を超えない。**honest gate(spreadgate)はさらに悪い**
  (gate が広く・median が悪い hedge)。= exp096「アンサンブル(11.17)>seed中央(12.73)」の精緻化:
  **尤度加重(commit)が既に最適で、平均(hedge)は発散の尾を救うが本体を等量以上に損なう。**

## 含意 / 次手
- ユーザ機序は妥当: dip誤差が引き金 → 多峰(復元力欠如)で戻れず累積。だが**多峰は背景定数**で予知に使えず、
  **「平均」は発散の尾を救うだけ**で純利得は出ない([[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] の selector が
  既に捉える領域)。
- 本筋は **persistence復元力 / 発散検知→縮約**([[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] /
  [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]])。GR-mode の平均は梃子でない。
- ただし **honest な seed分散 gate / modeaware** は「答えが割れている所だけ hedge」の deployable な形で、
  selector 系([[exp093-blend-orthogonality-ceiling]] の wpf)と同系の発想。本実験では純負だが、hedge先を
  median でなく persistence(復元力)にし、gate を発散井(母数16)に厳しく絞れば selector に化ける余地は残る
  (=「平均」でなく「縮約」)。GR-mode-averaging そのものは梃子でない。

## ファイル
`pf_modes.py`(計装PF+モード検出+介入フィルタ)/ `run_stepmodes.py` / `run_intervention.py` / `run_seedmodes.py` /
`plot_stepmodes.py` / `analyze_descriptive.py` / `make_fig3.py`、
`well_stepmodes.csv` / `seedmodes_well.csv` / `intervention_well.csv` / `*_pooled.json` / `pooled.json` /
`fig1_stepmodes_cases.png` / `fig2_descriptive.png` / `fig3_intervention.png`、`wf_verify_*.py`(敵対検証)。
