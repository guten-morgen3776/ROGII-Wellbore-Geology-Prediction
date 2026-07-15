# exp229 — exp207 WARP 精度改善案カタログ(多レンズ生成 → 敵対検証)

[[exp207-ema-nonlever-and-undertraining]] の **raw WARP(純GR WARPアーム, standalone honest OOF 11.3089 / PF×WARP blend Δ−1.60 / corr(WARP,PF)=0.378)** の精度改善案を、6レンズで30案生成 → 20案に統合 → 各案を「履歴NO-GO衝突」+「機序健全性」の2視点で敵対検証、というワークフロー(agent47体)で洗い出したもの。

**このアームの存在価値=PF族からの脱相関(corr0.378 ≪ PF族内床0.88)** で、exp213/222/226 の本線ブレンドに採用済。したがって判断軸は **standalone honest 773 CV** と **PF×WARP blend Δ(現行−1.60)** の両方。案が corr を上げる方向なら明記。

> ⚠ 検証ステータス: Tier1 の2案(履歴×機序ともPROMISING)と却下4案は**完全検証済み**。Tier2-4 の残り案は生成・統合まで完了し、verify フェーズがセッション上限(agent 18/47 完了時点)で中断したため**「⚠ 検証未完」**表示。これらは実行前に個別に履歴照合を要する。

## 誤差構造の前提([[exp228-raw-warp-error-is-level-offset]])
- 大外しの正体=**井別レベルoffset(全SSEの66%)**。shape床6.61ft(≒線形床6.70)。offsetの中身=**under-warp**(persistence事前への縮み): warp_amt≈0.27·max_exc+4、worst10%はbias−5.27の系統的under-predict。
- 主軸は「TVTがどれだけ動くか」(断層/傾斜/長さ/GRは副次)。ほぼ平坦井ではWARP有害(−1.09, 架空ステップ)、大変位井で真価(+8.23)だがPFに−2.39負け。WARP>PF井38%は幾何で切れない=失敗drawが別方向に散る(ブレンド価値の機序)。

## サマリ表(ランク順)

| # | 案 | Tier | 軸 | コスト | 検証 |
|---|---|---|---|---|---|
| 案1 | 統合1: クロップ再アンカー整合修正 | Tier 1 | both | low | 履歴=🟢PROMISING / 機序=🟢PROMISING |
| 案2 | 統合2: crop起点・積分ホライズンのtrain↔infer分布整合(PS起点crop混合+長尺クロップ/全長カリキュラム)= exp215案(7)の実行 | Tier 1 | both | med | 履歴=🟢PROMISING / 機序=🟢PROMISING |
| 案3 | fuse⊕sides マルチスケール推論アンサンブル(再学習ゼロ・既存重みで即測定) | Tier 2 | both | low | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案4 | 統合7: 固定則スナップショット予測平均(last-K epoch, val選択なし)+ warm-restartサイクル拡張 | Tier 2 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案5 | 統合6: multi-seed deep ensemble(fold内 S=3-5 seed の予測平均)+ deploy整合OOF | Tier 2 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案6 | 統合4: 自坑pre-PS第2ルーラー | Tier 3 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案7 | 統合5: pre-PS来歴conditioning | Tier 3 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案8 | typewellルーラーの高解像度化 | Tier 4 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案9 | 大域文脈条件付き commit-gain ヘッド(増分への per-well 学習ゲート)= 条件付きde-shrinkの最安プローブ | Tier 4 | standalone | low | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案10 | per-well GR標準化 | Tier 4 | both | low | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案11 | 幅・attention次元スケーリング(mid_ch16→32, out_ch64→96, attn d64→128, ctx8→16) | Tier 4 | both | low | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案12 | MD反転 flip 拡張(系列を逆走した仮想井を学習に追加) | Tier 4 | standalone | low | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案13 | アンカー jitter 拡張(統合1が前提。疑似ドリフト下での level 再登録を学習させる evidence-conditioned de-shrink) | Tier 4 | standalone | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案14 | レベル追従型2パスattention | Tier 4 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| 案15 | level+shape 二頭分解ヘッド(低周波levelは直接回帰・高周波shapeはcumsum維持) | Tier 4 | both | med | ⚠ 検証未完(verifyがセッション上限で中断) |
| ✗ | 損失プーリングの再パラメータ化 | 却下 | both | low | 履歴=🟡UNCERTAIN / 機序=🔴LIKELY_NOGO |
| ✗ | 統合3: per-well level/shape分解損失 | 却下 | standalone | low | 履歴=🔴LIKELY_NOGO / 機序=🔴LIKELY_NOGO |
| ✗ | β-NLLヘテロ分散ヘッド(学習されたper-position減感 | 却下 | both | low | 履歴=🟡UNCERTAIN / 機序=🔴LIKELY_NOGO |
| ✗ | 平坦域増分スパース化の補助損失(真がflatな位置でのみ /inc_pred/ をL1ペナルティ、ゲート無し) | 却下 | both | low | 履歴=🔴LIKELY_NOGO / 機序=N/A |

## 推奨実行順

コスト/EV比で: **案3(fuse⊕sides, 再学習ゼロ・即日) → 案1(再アンカー整合, 低コスト・本命機序) → 案2(crop/horizon整合) → 案5(multi-seed)のfold0プローブ → 案4(snapshot平均)**。案1が効けば 案8(ルーラー高解像度化)/案13(anchorジッタ)へ、washなら「縮み=情報限界」確定で Tier3(新情報軸 pre-PS)へ軸足を移す。
**★新EXP作成前に必ず docs/all_exps.md / ls EXP で空き番号を確認する([[feedback-check-exp-number-before-creating]])。**

---

## Tier 1 — 検証済み本命(train/infer不整合の是正)

### 案1. 統合1: クロップ再アンカー整合修正 — z_rel・md_since・twルーラーtvt_rel(+frac/dxy)をクロップアンカー基準に再相対化

- **Tier**: Tier 1 — 検証済み本命(train/infer不整合の是正) ／ **軸**: both ／ **コスト**: low ／ **検証**: 履歴=🟢PROMISING / 機序=🟢PROMISING
- **統合元レンズ**: features-pure, training-regime, underwarp-level

**機序**: 実測: 学習の97.9%(757/773井, eval点の99.2%)はランダムクロップでanchor=true[s-1]になるのに、z_rel(=Z−last_Z, exp214 perm importance 6.58で突出首位)、md_since、frac、およびtwルーラーのtvt_rel(=tgrid−last_tvt)は実PS基準のまま供給される。つまり『レベル手掛かりch』が学習サンプルの~98%でランダム定数(|true[s-1]−last_tvt| 中央値~14ft, 最大97ft)だけ汚染され、推論時(s=0)だけ正しく整合する。大変位井ほど『rulerの0点』と『deltaターゲットの0点』が累積ΔTVT分ズレた教師で学習しており、ネットにとって合理的な応答は『レベル手掛かりへの依存を縮める』こと=回帰のattenuationとしてz_rel→level応答係数を系統的に0へ縮め、exp228のunder-warp(warp_amt≈0.27·max_exc+4, offset成分66%)とルーラー寄与の弱さ(−0.26, exp214=汚染教師下の下界)の両方を機序的に説明しうる訓練時バイアス。修正: クロップ確定後、生単位で z_rel−=z_rel[s-1], md_since−=md_since[s-1], tw_tokens[:,1]−=(true[s-1]−last_tvt) してから正規化。推論経路はs=0で恒等=無変更(deploy側は重み差替のみ)。exp073『GRはlevelは~1API一致=level補正用』の既知の強みをruler経由で初めて正しく学習させる。exp215検証②はmd_since/fracの基準不一致を指摘済みだが最重要のz_relとtwルーラーは未指摘で、本案はその整合性の完全修正。

**実装**: 新exp(作成前にdocs/all_exps.md/ls EXPで空き番号確認, exp229想定)。exp216のパターンを踏襲: EXP/exp207/train_ema.py の train_fold をimportし、EXP/exp204/train_warp.py の WARPDataset.__getitem__ だけをmonkeypatch(クロップ→生単位でアンカー値減算→正規化の順。z_rel=features列7, md_since=列11, twは列1)。特徴再ビルド不要(既存キャッシュ配列から計算可)。frac/dxyはPS基準のまま残し注記(dxyは非線形でchからは再アンカー不能、stage Bで生X/Y/Z/MDをキャッシュに足して再計算検証=UW-P1のA変種)。5-fold 100ep、exp216ハーネス(exp207既知値11.3089/blend−1.60をbit一致再現済)で standalone/PF corr/blend Δ/帯別を判定+exp228 analyze_raw_warp.py再実行でoffset/shape分解とwarp_amt傾き0.27の変化を直接観測。MPS ~75-80分 or exp227 T4 NB。

**期待効果**: standalone −0.2〜−0.6。首位重要度chと唯一のレベル情報キャリア(ルーラー)の両方に対する、学習サンプル98%規模のtrain/infer不整合の除去。under-warpの一部が『学習されたレベル手掛かり不信』なら大きく、null(ネットが既に絶対値無視の不変性を学習済み)でも統合20(ルーラー高解像度化)や統合13(アンカーjitter)の交絡を除去する前提整備として必須。exp215が『効く先が最も明確』と評価した軸の最安・単一差分版。傾き0.27とworst10% bias−5.27が動くかで機序の真偽が即判定でき、動かなければ純粋に情報限界=irreducibleと確定する切り分け価値もある。

**リスク**: 既知NO-GOとの衝突なし(exp029/153のleak-free offset推定とは別物=教師の整合性修正でありcross-well nugget推定ではない。EMA/MSE/段数/BN系とも独立)。wash可能性: ネットが既に絶対レベルを捨てて差分運用している場合は不変。level登録を強めるとGR尤度主役のPFと誤差が揃いcorr0.378が上がる可能性(exp216でcorr0.378→0.416がblend Δ−1.60→−1.38に劣化した前例)→採否はstandaloneだけでなくblend Δ併記で判断。fracを残す残存不整合は小(重要度低ch)だが注記要。

**履歴検証(PROMISING)**: 事実確認は全て通った。(a) コード実証: exp204 train_warp.py __getitem__(L43-56)でクロップ時 anchor=true[s-1]・target=true[s:e]−anchor だが、feat/twは正規化のみで再相対化なし=PS基準のまま。build_gr_features.py で z_rel=列7、md_since=列11、tw_tokens[:,1]=tgrid−last_tvt を確認、案の列指定は正確。(b) exp215検証②は「97.9%がcrop・md_since/fracの基準不一致」まで指摘し、z_rel/twルーラーは未指摘 — 案の「完全修正」という位置づけは正確。fable2案(7)(アンカー系train/infer乖離)はexp215で『最も効く先が明確』と上方修正されたまま未実行(EXPフォルダはexp228まで、該当実験なし)。fable2の姉妹案(3)MSE=exp216、(1前)PreciseBN=exp217は実行済NO-GOだが機序が異なり、本軸自体は未検証=既否定軸の言い換えではない。(c) exp214の裏取り: z_rel perm importance 6.579は確認したが、これはpoint-wise HGB ablation(fold0)での値でWARP CNN本体の測定ではない — 案の引用はやや過大表示(方向自体はgeom-only 11.57 vs GR-only 15.64で裏付く)。ルーラー寄与−0.26も確認。(d) 案が見落としている新たな技術リスク: z_relを再アンカーすると訓練時の値域がクロップ内逸脱(≤2560点)に縮む一方、推論(s=0, 4840+点)は全井逸脱の大きな絶対値に及ぶ=現状は一致しているlevel-chの周辺分布に新たなrange外挿ミスマッチを導入する(fable2(7)の「距離分布」側の半分は未修正のまま、level-chについてはむしろ悪化)。緩和要因: z_rel→−ΔZは厳密線形(exp116恒等式)でReLU網の区分線形外挿は正しい関数形、targetも同じrange特性を持つため整合的外挿の公算はあるが、要実測。(e) 機序の妥当性: 出力ヘッドはper-step増分なので局所微分(dzdmd)だけで動く可能性=網が既に差分不変を学習済みならwash — この最大のnullは案自身が明記し、kill指標(warp_amt傾き0.27・worst10% bias−5.27の変化)で即判定できる切り分け設計になっている。総合: 履歴上の再踏みではなく、exp215が特定済み・未実行の最優先軸の最小差分版。低コスト・clean A/Bハーネス実証済(exp216/228でbit一致再現)・kill基準明確で、REFUTEに足る衝突は見つからなかった。

- 衝突候補: 直接衝突なし。ただし隣接注意4件: (1) exp089「shrinkは非律速・壁は信号」— under-warp是正という狙いはde-shrink族に聞こえるが、機序は異なる(exp089=同一情報のまま振幅解放→全ノイズ、本案=教師の整合性修正=errors-in-variables由来attenuationの除去)。再パラメータ化ではないが、exp089+exp073/exp134のGRレベル登録天井(level分散77%回収不可)がupsideをcapし、null(wash)シナリオの実在根拠になっている。(2) exp217 Precise BN — 同じ「train/infer不整合の修正」で悪化した前例だが、あちらは再学習なしで統計だけ取り直し重みと不整合化した失敗。本案は再学習込みで整合を保つため同じ失敗機序は非該当。ただし「特定した不整合が律速とは限らない」というbase-rate警告としては有効。(3) exp216 MSE / exp228 平滑微分3ch — 「動く井改善+平坦井悪化の帯別再配分wash」+「corr 0.378→0.416/0.394でblend Δ劣化」の反復パターン。本案がlevel応答を強めるなら同パターンのリスクが高く、案自身も明記済。(4) exp220 V2 chunked rolling-anchor(非出荷)— 推論時の擬似アンカー(選択の壁)で別物。本案は推論経路無変更(s=0恒等)なので非衝突。exp029/153/208のoffset leak-free推定不能とも別物(cross-well推定をしない)。

**機序検証(PROMISING)**: コード検証で機序の骨格は全て実在確認: (i) train_warp.py L43-56: クロップ時 anchor=true[s-1]・tgt_delta=true[s:e]−anchor だが feat は PS基準のままスライス。build_gr_features.py で z_rel=Z−last_Z(列7)、md_since=MD−last_MD(列11)、tw_tokens[:,1]=tgrid−last_tvt(L99)を確認=列番号・機序とも正確。(ii) キャッシュ実測: 757/773井(97.9%)がnh>2560、eval点99.2%=クロップ率の主張は正確。(iii) ERF117-163ft(exp146)≪クロップ長なので、netはクロップ先頭の基準値を参照して定数を引けない→絶対レベル利用へのattenuation圧は実在。特にrulerはcross-attnの唯一のlevel登録装置で、tvt_relの較正が~98%のサンプルで(true[s-1]−last_tvt)だけズレるのは正真のtrain/infer不整合。(iv) 推論はpredict_well(s=0相当)で恒等=単一差分A/B成立。exp207 train_emaはexp204のWARPDatasetをimport参照するためclass methodのmonkeypatchで伝播、必要データ(features生値/target_tvt/last_tvt)は全てキャッシュ内、s≥1でz_rel[s-1]有効、exp228がexp216ハーネスで既知値bit一致再現済=実装計画は健全。懐疑点2つ: (a) z_relのperm importance 6.58は絶対値利用の証拠にならない(permutationは局所差分も壊す)。netが局所差分(=dzdmd等価、汚染不変)だけで運用済みならz_rel修正はwash — 提案自身がwashシナリオとして認めており、その場合もruler修正の効果とdiagnostic価値(汚染起因vs情報限界の切り分け)は残る。(b) ★提案が未言及の新リスク: 再アンカー後のmd_since/z_relは学習時レンジがクロップ内(≤2560ft/局所Z変動)に切り詰められ、推論時(最大10052ft/全井Z変動)が新たにOOD外挿になる。exp146「長距離は前計算chが運ぶ」の当のchで起きるため、遠方領域(誤差が最も蓄積する場所)の挙動が不安定化しうる。意味論不整合とレンジ外挿のトレードであり、A/Bで測定可能だが帯別評価(特に井後半)に注視要。帯別再配分リスク(b軸): ruler汚染は平坦井でほぼ0(true[s-1]≈last_tvt)なので修正は平坦井の教師をほぼ動かさず、正しく較正されたrulerは平坦井で「delta≈0でマッチ」を強化する方向=exp228平滑微分(純粋な動け信号追加)とは構造が異なり、必然的な再配分パターンではない。総合: 機序は実コードで成立、コスト低、単一差分、切り分け価値あり=PROMISING。ただしexpected gainは−0.2側が現実的で、採否はblend Δ併記(提案も明記)。

- ブレンド影響: corr(WARP,PF)は上がる方向が既定(level登録=GR尤度系の強化はPFの主信号系と同族)。exp216前例ではcorr+0.04(0.378→0.416)がblend Δを−1.60→−1.38(約0.2毀損)。ただしexp216はstandalone悪化を伴った複合効果で、本案がstandalone−0.3程度取れればcorr+0.03-0.05でもblend Δはwash〜微改善(2-arm凸blendの感度計算上、σ_warp改善0.3はρ上昇~0.04を概ね相殺)。washシナリオ(net既にshift不変)ならcorr・blendとも不変=無害。最悪ケースはstandalone wash+corr上昇のみでblend Δ−1.60→−1.5前後の微毀損。予想レンジ: corr 0.378→0.38-0.43、blend Δ −1.5〜−1.75。判定はstandaloneでなく実測blend Δ(+帯別+warp_amt傾き0.27の変化)で行うべきで、提案のリスク認識と判断軸設定は適切。

---

### 案2. 統合2: crop起点・積分ホライズンのtrain↔infer分布整合(PS起点crop混合+長尺クロップ/全長カリキュラム)= exp215案(7)の実行

- **Tier**: Tier 1 — 検証済み本命(train/infer不整合の是正) ／ **軸**: both ／ **コスト**: med ／ **検証**: 履歴=🟢PROMISING / 機序=🟢PROMISING
- **統合元レンズ**: target-loss, underwarp-level, context-arch, training-regime

**機序**: 実測: 97.9%の井がL_max=2560超(n_eval中央4840、最大10052)、全評価点の48%が2560点より先、実PSアンカーからの学習は≈0%(exp215検証②)。学習=正確な疑似アンカー(true[s-1])から≤2560ftの短距離外挿、推論=実PSから中央4840ft+を一発cumsum、というtarget分布の系統的乖離。増分の系統的under-bias(=exp228のunder-warp)は積分損失でホライズンにほぼ比例して罰せられるため、L_max=2560はunder-warpへのペナルティを実運用の半分以下に切り詰めており、『早い変位を1つ取り逃がすと恒久offset』(exp228 fig7: worst tailはoffsetが誤差の78-97%、offset66%SSE)への訓練圧が構造的に不足。interior cropでは大変位が既にアンカーに織り込まれ、実アンカーから大変位にコミットする勾配信号が希釈される。対策の実装変種: (a)確率p(0.2-0.3)でcrop起点を強制的にs=0(実PSアンカー)にする混合[TL1]、(b)最終20-30epだけL_maxを4840超(5120〜full)に上げる長尺仕上げ/カリキュラム(ep70-100を全長・s=0に切替=train=testがhorizon/アンカー/参照すべてで一致)[TL1/CA3/TR3]、(c)常時s=0固定・可変長eのprefix-crop化[UW-P1変種B]。全長フェーズは統合1(ruler整合)を自然に内包する。CNN自体はERF~150(exp146)で長さ等変なので、直る余地は純粋に積分horizon側=exp228のoffset軸(ERF論は反駁にならない: 主眼は文脈でなくtarget=積分距離の分布是正)。

**実装**: 新exp。第1段(最安): EXP/exp204/train_warp.py の WARPDataset.__getitem__ のsサンプリング1行にp_start0分岐を足す単一差分A/B(loss・モデル・seed・fold・100epはexp207完全同一、exp216 run216.py流儀でtrain_ema.train_foldをimportしてDatasetだけpatch)。第2段: --lmax-final/--ep-final引数でlmax∈{2560(base),5120,full}をsweep(T4メモリに応じbatch 8→4(5120)/2-3(full)+grad-accum、collateはそのまま動く)、またはep0-69現行クロップ+ep70-100全長のカリキュラム(全長フェーズ開始時にpatienceリセット必須=exp216の早期終了誤発火前例、mixed 50%クロップ/50%全長を予備形として用意)[TR3]。切替エポックは固定1点で開始しハイパラ探索しない。評価はexp216 analyzeハーネス(773 honest+flat15.9099検算+PF corr+blend sweep+bootstrap B=3000)+exp228分解でoffset/shape比率とwarp_amt傾きを直接観測。学習はexp227のKaggle T4 NB(1.5-2.5h/run、全長で+50-60%)かMPS。

**期待効果**: standalone −0.2〜−0.7。根拠: exp215が『98%井のtrain/infer乖離・armの既知失敗(drift)に直撃・最も効く先が明確』と上方修正GO判定した未実行の本命でexp217結語でも次手指名。誤差の主軸offset66%のうち『2560歩より先で成長する累積成分』(評価点の48%が該当)と早期変位取り逃がしに正対。oracle縦シフトで11.31→6.61なのでoffset SSEの15-25%削減でもpooled −0.3〜−0.7の余地。縮みの主因が情報不足(exp089/exp228)ならwashで終わるが、それ自体が『縮みは損失起因か情報起因か』の切り分け診断価値。統合1との積み上げ測定が本命。

**リスク**: 既知NO-GO非衝突(lmaxは一度もablationされていない。exp216 MSE化とは別物=損失関数は変えずホライズン/起点分布だけ変える。exp089は推論後の大域倍率で別物)。リスク: ①全長ターゲットはfrom-PSの大deltaを含み実質的に大変位井の重みが増える→exp216型『易井潰しで相殺』の帯別再配分washリスク(帯別分解で監視)、②s=0強制・全長化はcrop augmentation多様性減→pは0.2-0.3に抑制/mixed予備形/epochs120保険、③大変位へのコミット増はPFと誤差を揃えcorr微増→blend Δ減の可能性(exp216型)→corr/blend sweep必測、④under-warpの大半が情報限界なら効果ゼロ。

**履歴検証(PROMISING)**: REFUTE全力で照合したが落とせない。①軸の未踏性: all_exps.md複数grep(crop/lmax/カリキュラム/horizon/起点/全長)でWARP系の既往ablationはbackbone/段数/epoch/損失/BN/特徴のみ、crop分布は一度も振られていない。②事実前提をコード実証: train_warp.py L48-52でs=randint起点・anchor=true[s-1]・P(s=0)≈0.04%を確認、さらにmd_since/fracが実PS基準precomputeのまま擬似アンカーtargetと組む基準不一致(exp215検証②)も現物確認=s=0混合が無償で直すバグ的不整合が実在。③系譜: exp215が実コード検証を経て案(7)を上方修正GO、exp217結語が次手指名した未実行本命であり、既否定軸の再パラメータ化ではない。④「言い換え」検査: EMA=checkpoint平滑化型の同型探しをしたが、de-shrink(exp089)とは介入点が違い(推論後大域倍率/正則化除去 vs 学習target分布)、かつ全長積分損失は平坦井の架空ステップに罰を増やす=縮み緩和と逆成分も持つため同一機序でない。MSE化(exp216)とも損失関数不変で別レバー。⑤罠回避設計済(切替epoch固定=exp210回避、full5fold=exp145回避、patienceリセット=exp216前例)。懸念はexp216型の帯別再配分washと情報壁だが、どちらも案が監視・自認しており「既に否定された軸」ではなく「未検証の最有力残存レバー」。fable2案の2連敗base rateから期待利得は下限寄り(−0.2前後〜wash)に見るのが妥当で、第1段の最安A/B(p_start0混合の単一差分)から入る実装順は適切。

- 衝突候補: 直接衝突なし(L_max/crop起点/カリキュラムのablationは全履歴でゼロ)。部分衝突3件: (1)exp216 MSE化=全長target化は大変位井の実効重み増で「易井潰し+corr上昇→blend Δ減」の帯別再配分washと機序を部分共有(ただし損失指数不変でレバー別、案がリスク①③で監視設計済。変種b/cの全長極端形ほど濃い)。(2)exp089/exp228のde-shrink警告=機序が別(exp089は無信号CNNの振幅正則化除去、本案は有信号モデルの対称的分布整合。全長積分損失は平坦井の架空ステップをむしろ強く罰する=de-shrinkの言い換えでない)。(3)exp029/151/153/154/208の情報壁=under-warpが情報限界ならwash(リスク④で自認済、切り分け自体に診断価値。exp228のa959858cをPFは同情報で2.7追随=情報存在の反証あり)。注意: fable2発の是正はexp216/217と2連敗(壁=情報)のbase rateがあるが履歴衝突ではない。

**機序検証(PROMISING)**: 数値主張を全て実データで検証し一致: 97.9%井がn_eval>2560(中央4840/最大10052)、評価点の48.0%が2560超。さらに独自実測でtarget分布乖離が実在: interior cropの|delta|中央14.7ft vs 実PS起点20.4ft(q90 29.8 vs 40.2)=学習targetは推論の~72%スケール。コード検証: (i) train_warp.py:49-53のinterior cropはanchor=true[s-1]だがmd_since/frac/z_rel/dxyは実PS基準のまま=基準不一致実在、(ii) typewell ruler tw_tvt_rel(build_gr_features.py:99)もPS基準で、interior cropではruler絶対位置がtargetと未知オフセットでズレ絶対レベル登録が学習不能→s=0で厳密整合(「統合1内包」主張はコード上正)、(iii) 増分targetはcrop間で無矛盾なのでp_start0混合は矛盾ラベルを生まない、(iv) 変位取り逃がしへの訓練圧は中央井で推論比~14%(P(crop内)0.53×残存長1280/4800)=案の「半分以下」より更に希釈で機序の方向は正しく、per-batch RMSE正規化はbatch内相対配分を消さないので生き残る。判定軸: (a)offset66%に効くか=部分的yes。ただし学習縮小0.72倍に対しwarp_amt傾き0.27なので縮みの大半は情報起因の公算、是正で回収できるのはギャップ成分のみ→expected gainは−0.1〜−0.4が現実的(−0.7上端は楽観)。washでも「縮み=損失起因か情報起因か」の切り分け診断価値は本物。(b)帯別再配分リスク実在(exp216/exp228前例と同方向)だが、本案は重み再配分でなくtrain=testタスク整合で、正例前例はepoch fix(同じ訓練レジーム是正でstandalone−1.84かつcorr低下0.411→0.378)。どちらに転ぶかが実験の中身。(c)corrは上がる公算(前例2件で+0.016〜+0.038)、blend必測は妥当。(d)stage 1はWARPDataset 1分岐の単一差分A/Bとして成立(exp216ハーネスがexp207値をbit一致再現済み、valは元から全長推論なので評価系変更不要)。設計上の必須注意2点: ①stage 1(p_start0)はe=s+L_maxのままなのでhorizon機序を検証しない(アンカー/基準整合のみ。onset85%が2560内なので早期変位コミットは訓練される)→stage1 washをhorizon機序の反証と誤読しないこと、②stage 2全長はbatch縮小・padding激増・BN統計変化・grad-accumが同時に動き単一差分でない(length-bucketing推奨+交絡明記)。カリキュラムep70切替はcosine LR残り~2e-4で可塑性僅少、epochs120保険妥当。

- ブレンド影響: corr(WARP,PF)は上昇方向を予想: 0.378→~0.39-0.43(大変位井へのコミット増はPFの得意井と失敗を揃える。前例: exp216 MSE +0.038、exp228平滑微分 +0.016)。blend Δへの影響は二分岐: (A) standalone利得−0.3以上が本物なら(epoch fix型=訓練レジーム是正が正しく効くケース)corr微増でもblend Δは−1.60→−1.7〜−1.9に改善しうる(exp207でstandalone−1.84がblend−0.91→−1.60をもたらした比例感)。(B) standaloneがwash〜微改善でcorrだけ上がるケース(exp216型)ではΔ−1.60→−1.4前後に毀損。deploy判定はblend sweep+bootstrap(B=3000)必須で、standalone単独で採否しないこと。stage 1(アンカー整合のみ)はruler絶対登録の学習可能化を含むため、corr中立〜微減でstandalone微改善という上振れシナリオもある(GRレベル登録はPFと直交気味の信号)。

---

## Tier 2 — 即測定・アンサンブル系(高EV)

### 案3. fuse⊕sides マルチスケール推論アンサンブル(再学習ゼロ・既存重みで即測定)

> 🔴 **実施済 → NO-GO**([idea3/README.md](idea3/README.md), 2026-07-13)。fuse単体11.3089再現(gate合格)、
> primary mean{fuse,s1,s2}=11.3218(Δ+0.013, P改善0.34=wash〜微負)、**corr_PF 0.3778→0.3781(Δ+0.0003=不変)**、
> blend −1.586<−1.596。side は全て fuse より悪く相互高相関=fuse(outconv学習済1×1結合)が既に汲み尽くし、
> 側枝は新情報も脱相関も持たない。**WARPのアンサンブル上積みは内部側枝からは取れない→独立run/seed(案5/案4)へ**。

- **Tier**: Tier 2 — 即測定・アンサンブル系(高EV) ／ **軸**: both ／ **コスト**: low ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: inference-ensemble

**機序**: WARP_U2Net は deep supervision で6つの side 出力を fuse と同一ターゲット(積分後 delta)に学習済みだが、推論は d_fuse しか使っていない(warp_model.py forward は d_sides も返すのに predict_well が捨てている)。sides は粗い解像度から up-sample された『同一タスクの低周波版予測』であり、固定重み(事前宣言: 一様 mean{fuse, side1, side2} を primary)で平均すれば無償のマルチスケールアンサンブル。exp228 との関係: 平坦井の害(−1.09)の正体は高周波の架空ステップ(fig5③ ed6436d6 の架空7ft)で、粗スケール side は構造上こうしたステップを出しにくい→易・平坦帯(53%)の害を薄める筋。offset 66% には中立〜微効(sides 間で offset draw が散れば分散削減)。学習・特徴・機構は一切不変=corr への影響も最小のはずで、アームのクラス(純GR)を保つ。

**実装**: 既存アセットのみで完結: EXP/exp207/warp_raw_fold*.pt + EXP/exp204/gr_features_cache.pkl をロードし、predict_well を d_sides も返す版に差し替えた評価スクリプトを新exp(または独立小exp)に置く。各 side 単独 OOF・事前宣言した固定重み案 2-3 個(一様 mean{fuse,side1,side2} / 0.5·fuse+0.5·mean(sides) 等)の OOF を一括算出 → exp207 report() で PF corr/blend sweep、run228.py で帯別分解。ローカル MPS で数十分。★重みを OOF で tune しない(exp210 の val 選択過学習を予測合成重みで再演しないため、primary を先に宣言し他は参考値)。効けば deploy_warp.py の predict_ensemble に1行追加で出荷。

**期待効果**: 0〜−0.3。根拠: sides は deep supervision で fuse と同損失を最小化するよう既学習(補助タスクでなく同一タスク)なので単独でも 12-13ft 級と予想され、fuse との誤差脱相関(スケール差由来)があれば平均で数%削れる。ダメでも測定コストが数十分=EVが高い。平坦帯の害 −1.09 の緩和が確認できれば、exp228 で未解決の『平坦井で発火させない』問題へのゲート無し(=独断ゲート禁止の働き方制約に抵触しない)解になる。

**リスク**: ①sides が単独で大幅に弱い(粗すぎて under-warp がさらに強い)場合、一様平均は standalone を悪化させる→side 単独 OOF を先に見る(それ自体が無償の診断)。②粗スケール混合=さらなる縮約で大変位帯悪化の可能性(帯別監視)。③固定重みの候補を増やしすぎると OOF 選択の楽観が入る→候補は事前宣言の2-3個に制限。既知 NO-GO とは非衝突(5段/6段 wash は学習段数の話、これは推論合成)。

---

### 案4. 統合7: 固定則スナップショット予測平均(last-K epoch, val選択なし)+ warm-restartサイクル拡張

- **Tier**: Tier 2 — 即測定・アンサンブル系(高EV) ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: inference-ensemble

**機序**: train_ema100.log の実測で、収束後も val_raw は epoch 間で激振する(fold0 ep70-84: 9.38〜12.04、範囲2.7ft/std≈0.8ft。fold4 ep80-99: 12.31〜13.82)。現行の deploy 重みは『ノイジー val の min 選択』checkpoint で、exp210 が示した val 選択過学習(honest CV 良→LB 最悪の anti-transfer)を構造的に抱える。そこで選択を廃止し、固定則(例: ep81-100 の全 checkpoint、または 2ep おき K=10)で予測を平均する。EMA(重み平均=非線形netでは単一点に潰れる、exp207/210で非レバー確定)とは別物で、予測空間の平均=関数のアンサンブル。exp228 の誤差構造との関係: (a)平坦井の架空ステップ(易帯53%を−1.09害する)は checkpoint 固有の draw なので平均で相殺され直接効く。(b)井別 offset のうち『失敗 draw が方向ランダムに散る』分散成分を縮める。(c)系統的 under-warp バイアスは直らない(既知の壁、狙わない)。副次効果: val-min 選択の楽観バイアスも消えるため honest CV の Δ は見かけ小さくても LB 転移性は現行より良いはず(exp210 の教訓の裏返し)。拡張(第2段, last-K が gate): last-K は隣接 epoch で重みを共有しメンバー間相関が高い→canonical Snapshot Ensembles 方式で 100ep 学習(bit同一)後に短い warm-restart サイクル(3 cycle×10ep、lr 2e-4 再上昇→cosine 降下)を付加し各サイクル末を snapshot 採取。lr 再上昇が重み空間の別盆地へ member を散らし、last-K より脱相関したメンバーを追加生成=『方向ランダムな失敗 draw』の相殺力を上げる。

**実装**: 新exp(番号は docs/all_exps.md / ls EXP で要再確認)。第1段: /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp227/warp_cv_lib.py の train_fold を1点修正: ep≥E0(=80)の各 epoch で val 予測を pred_sum に加算(重み保存不要でOOFが出る)し、同時に K 個の state_dict を bundle に保存(410k params×fp16×K=10×5fold≈20MB)。同一 run から {best-val(現行再現) / last-epoch / snapshot-mean} の3 OOF を出力し clean A/B。E0/K は val を見ずに事前宣言(E0=80 は収束曲線プラトー ep70-80 の既知事実から)。第2段: train_fold 末尾にサイクル部を追加(手動: サイクル開始時に optimizer lr を 2e-4 にセット→10ep cosine 降下、サイクル末に val 予測累積+state_dict 保存)、総学習 100→130ep で T4 +30%。ベース100ep 部分が bit 同一なので {best-val / last-K mean / +cycle-snapshots mean} を同一 run で clean A/B 可。評価は exp207 train_ema.py の report()(PF corr + blend sweep vs EXP/exp201/blend_cache.npz)+ EXP/exp228/run228.py の帯別分解 + well-bootstrap B=3000。deploy は EXP/exp207/deploy_warp.py の predict_ensemble のメンバーを 5→5×K に増やすだけ(推論数分)。blend 重みは exp222 の教訓どおり据置で drop-in。multi-seed 案と直交に積める。

**期待効果**: 第1段: standalone −0.15〜−0.5(根拠: プラトー checkpoint の pooled 振れ std≈0.8ft を K≈10 平均で大部分除去。ただし比較基準 11.3089 自体が val-min 選択の楽観を~0.1-0.2 含むため見かけの Δ は −0.1〜−0.4 に出うる)。blend Δ: checkpoint ノイズは PF 残差と無相関なので固定 w の凸 blend で除去が単調に効く=−0.03〜−0.12。転移性は val 選択を含む現行 raw より改善見込み(exp210 の機序)。第2段: last-K 比で追加 −0.1〜−0.3(snapshot ensemble 文献でサイクル末メンバーは隣接 checkpoint より有意に低相関=K メンバーの実効数増)。

**リスク**: ①平均は縮約演算子なので member 間で不一致な大変位追従が薄まり under-warp(exp228 主軸)が大変位帯で僅かに悪化しうる→帯別分解で必ず監視(易帯の架空ステップ相殺が pooled を支配する読み)。②WARP 固有ノイズの除去で PF corr は 0.378→0.39-0.43 程度に上がる方向=明記、判断軸は corr でなく blend Δ 実測。③exp210 NO-GO(CVによる checkpoint 選択)とは非衝突: 選択を固定則平均で置換する案。④第2段は純粋な推論変更でなく学習スケジュールに触れる→clean A/B 原則との整合は『ベース100ep 完全同一+付加部のみ差分』で担保し、実施前にユーザ承認を得る(働き方: 指定部品を勝手に替えない)。exp145『lr は非レバー』は最終品質の lr 選択の話でメンバー生成とは別軸だが、lr 再上昇で壊れた member 混入リスク→サイクル末のみ採取+固定則。⑤第1段が wash なら第2段も見込み薄=第1段を先行ゲートに。

---

### 案5. 統合6: multi-seed deep ensemble(fold内 S=3-5 seed の予測平均)+ deploy整合OOF

> 🟢 **fold0プローブ実施 → GO**([idea5/README.md](idea5/README.md), 2026-07-13)。seed{49,1049,2049} fold0学習で
> **seed間残差 ρ=0.768 ≪ 0.95(exp203の0.966とは別クラス)**、S=3 ens=8.994 が現行deploy(seed49 9.383)を **−0.389**、
> 単seed3本すべてを下回る。理論√ρ一致でfold0床~8.57。井別offset seed std2.62ft(offsetをrun-noise側から削れる)。
> corr_PFは0.387→0.420上昇(要blend確認)。★次手=full 5-fold×S=3 の honest 773 CV([[exp145]]単一fold罠、採否はpooledで)。

- **Tier**: Tier 2 — 即測定・アンサンブル系(高EV) ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: training-regime, inference-ensemble

**機序**: 独立初期化+独立クロップ draw の seed 間は within-run checkpoint より強く脱相関するため、分散削減の上限が高い。WARP の失敗 draw は『PFと別方向にランダムに散る』(exp228: WARP>PF 38%は幾何で切れない)、平坦井の害は架空ステップ(fig5③ ed6436d6: flat1.6→WARP12.7)という run-noise 性の誤差を含み、実際 exp206 の5段A/Bは Δ0.28 が CI[−0.37,+0.87] の run-noise 内=単発 run の分散が大きい。seed平均は per-well offset の分散成分と平坦井の架空ステップを直接削る(系統 under-warp は削れない=狙わない)。独立ノイズは blend で (1-w)² 倍で残るため、除去は blend にも厳密に純益。もう一つの独立な効き筋=deploy 整合: 現行 blend Δ−1.60 は『単一 best-val モデルの OOF』で測っているが、実 deploy は 5-fold 予測平均(deploy_warp.py predict_ensemble)であり、アームの実力と OOF が乖離している。各 fold S seed の平均を OOF にすれば(各 seed とも val fold 非学習で leak-free)、本線 exp222/226 ブレンドに入る WARP アームの OOF が deploy と同じ『アンサンブル後の姿』になり blend Δ の見積りが忠実化する。重みは据置(exp222: re-tune は anti-transfer)。推論コストは実質ゼロ(tiny CNN、15モデルでも軽微)。

**実装**: exp227 warp_cv_lib.py に seed_root パラメータを追加(現行 seed=49+fold*1000 → seed_root+fold*1000, seed_root∈{49,1049,2049}。TR4形の 49+fold*1000+k*7 でも可)し、GPU NB を seed 別に3回 Run(T4 各1.5-2.5h、Kaggleで回しっぱなし可)。OOF = 井ごとに S seed 予測の平均、fold内3seed平均から pooled 集計。★事前ゲート(安価プローブ, exp177 の ρ_between 方式): fold0 のみ2 seed 学習し val 残差の seed 間相関を実測 — >0.95 なら exp203 型『共有決定論構造支配』で期待利得 −0.1 以下と判定し中止。bundle は S×5 state_dict を warp_raw_bundle.pt 形式で保存し deploy_warp.py のループを拡張。blend 検証は exp226 の制約付き追加ハーネス(比率固定)で WARP アームのみ差替。snapshot平均案と併用可(S×K メンバー)。既存 raw OOF(1seed)との差分がそのまま seed-noise の寄与測定になり、以後の全 A/B の CI 解釈にも資する副産物。

**期待効果**: standalone −0.15〜−0.6(根拠: deep ensemble の典型 RMSE 削減 3-6%、11.31 の 3-5% = 0.35-0.55。seed 間残差相関 ρ が 0.85-0.9 なら S=3 でノイズ分散を ~2/3 削減。プローブで ρ>0.95 なら期待を −0.1 以下に下方修正)。blend: アーム強化の drop-in で exp222 の『良アーム差替がそのまま利得』パターン、Δ−1.60 → −1.7 台+本線 blend への上積み微小〜−0.05。確度は高いが上限は控えめ。

**リスク**: ①exp203(PF の seed decorrelation 非レバー, seed 間 corr0.966)の類推が最大リスク: WARP も同一特徴・同一学習集合を共有するため offset の大半が seed 不変(バイアス)の可能性→fold0 プローブを必須ゲートにして安く棄却可能に。②平均の縮約で大変位帯 under-warp 悪化リスク(帯別監視)。③corr は僅かに上がりうる(ノイズ希釈分の見かけの脱相関が消える)が blend RMSE 自体は悪化しない(分散削減が上回る)、判断は blend Δ。④既知NO-GO非衝突: exp181(PFのMC seed=別物)、exp210(checkpoint『選択』のCV利用=本案は選択せず固定規則で平均)。⑤学習3-5回分は Kaggle 前提(MPS 12-15h非現実)。deploy bundle が15重みに増える(運用のみ)。

---

## Tier 3 — 新情報軸(pre-PS活用)

### 案6. 統合4: 自坑pre-PS第2ルーラー — datumズレゼロの自坑GR↔TVT辞書をcross-attn参照に追加

- **Tier**: Tier 3 — 新情報軸(pre-PS活用) ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: context-arch, underwarp-level, features-pure

**機序**: build_gr_featuresの入力は評価ゾーンのみで、pre-PS(ビルド+ラテラル、TVT_input既知+GR)の情報はtypewellルーラー以外皆無。exp228の誤差66%=井別レベルoffsetの根源は、typewellが別井でdatum(面レジ誤差 exp106、√c0≈8ft exp029、facies nugget ~9.5API exp134)を持つこと。一方、自坑pre-PSのGR↔TVT_inputマッピングは同一井・同一計器・同一facies・同一datumで、レベルoffsetが構造的にゼロの垂直ルーラー(ビルド区間は地層柱を縦断=ローカルtypewellそのもの)。実測: pre-PSラテラルのTVTカバレッジは中央値16.5ft(q90 31.9)、アンカー下方に中央10.4ft/上方2.5ftと非対称=exp228が特定した『決定的な早期変位の取り逃がし』が起きる近アンカー帯をちょうど覆う。評価ゾーンでTVTが動いてpre-PSで既にloggedした層に再入するとき、この第2ルーラーへのattentionは絶対レベルを直接与える=under-warp(縮み)の是正。加えて『この井でGR wiggleがdTVTにどれだけ応答するか(ゲイン・信頼度)』の実サンプル=in-context応答較正としても働き、応答が明瞭な井では大きくcommit・平坦な井では保守的のまま、という井別の条件付きde-shrinkが学習で実現される。exp131②(自ビルド×型井のleak-free合体でマッチRMSE改善11.66→11.12)が合体方式の先行支持。PFは自坑pre-PSを参照に使わない(canonical PFはtypewell参照)ためcorr0.378は中立〜低下方向=アームの存在価値を毀損しない。

**実装**: (1) EXP/exp204/build_gr_features.py にpre-PS自坑トークン生成を追加: kn=TVT_input notna行のうちラテラル部(|dZ/dMD|<0.09-0.17≒incl≥85, exp182のビルド汚染教訓。ビルド区間も使う場合はTVTソートで縦ルーラー化)を使用、TVTグリッド(T=192一様 or ~1ft集約で64-96token、同一TVTに複数MD到達分はmedian)へresampleし、tokens=(gr_own, tvt_rel=grid−last_tvt, σ5平滑dTVT)の3ch+短すぎる井(<100ft)は全ゼロ+有効フラグch。(2) EXP/exp204/warp_model.py に第2 TypewellCrossAttn(別重み, tw_in=3, ctx_ch=8)を追加しu_in=15+8+8=31 — 代替形として既存192 twトークンにsource-flag ch付きで連結する単一attn版も可(FP4形)。(3) 統合1の再相対化と同じアンカー追従を適用。exp227のT4学習NBで5-fold 100ep、exp207と同一fold/seed/損失のclean A/B(唯一の差=第2ルーラー)。RevINリーク教訓(exp129)遵守=評価ゾーン統計は一切使わない。判定=standalone OOF+PF corr+blend Δ+『pre-PSラテラル長×改善量』の層別(応答較正が効いているかの機序確認)。

**期待効果**: standalone −0.2〜−0.6(カバレッジ制約を重く見る保守見積りは−0.05〜−0.3)。根拠: typewellルーラー単体で−0.26(exp214)だが、own-rulerはdatum-exactでレベル情報の質が本質的に上(typewellの−0.26はdatumズレで希釈)。効く先はSSE66%のoffset成分でworst77井(SSE51.5%)のunder-warp井が主戦場、特に『1つの早い変位の取り逃がし→以降定数offset』の初動commitに近アンカー帯のnuggetゼロ辞書が刺さる。効かない場合『pre-PS応答は評価ゾーンへ非転移(exp134のnugget床がWARPでも成立)』の切り分けが得られる。

**リスク**: 既知NO-GOとの関係: exp130(own-build vs typewell=引き分け)はPFの剛体マッチでの『差替』の話で本案は『追加+学習型』=exp131②の合体先例側(ただし置換washが相補融合にも及べばwash)。exp156(own pre-PSクリギング制御点NO-GO)はUKの絶対レベル制御で機序が別。exp134のTVT非転移はクロスウェル転移の壁でwithin-wellには適用されない。exp144(cross-well特徴LB破滅)は他井特徴の話で自坑pre-PSは非該当。リスク: TVTが既知レンジ外へ動く井(下方大逸脱40-65ft級)ではルーラーが届かず無力=under-warp最悪井の一部はカバー外(a959858cはGR無反応の急降下で救えない)。GR評価ゾーン欠損31.7%区間はquery側情報が薄い。cross-attn寄与は歴史的に小さい(−0.26)。GR依存深化→PF corr微増→blend Δ要監視。

---

### 案7. 統合5: pre-PS来歴conditioning — 既知ゾーンprefix系列前置(本命)+運動量スカラー3ch broadcast(最安プローブ)

- **Tier**: Tier 3 — 新情報軸(pre-PS活用) ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: context-arch, features-pure

**機序**: 現状モデルはアンカー1点(last_tvtスカラー)以外に井の『来歴』を一切見ない: PS直前にTVTがどう動いていたか(トレンド・変動振幅)、GRとTVTの位相関係が入力に無い。exp228の2つの病理に直接対応: (a)平坦井でのWARP有害(−1.09, 架空ステップ)…prefixの平坦さは直接観測可能な井別motion scaleで『この井は動かない』を学習で抑制できる(exp228の次の一手『平坦井で発火させない』の明示ゲートなし=特徴条件付け版)。(b)early-move取り逃がし→恒久offset…PS直前に既にトレンドがある井で継続へのcommitを助ける。前身のexp089 TCN/exp129公開TCNはknown_mask+tvt_input_relを入力に持ち(WARPはこれを落とした)、known-zone条件付け自体は破綻しない実績。実装2段: 本命=prefix系列前置(トレンド・位相まで運ぶ)、プローブ=運動量スカラー3ch broadcast。★スカラー版は事前実測済み: pre-PSラテラルTVT統計(std/TV/range/|slope300|)と評価ゾーン運動量(flat_rmse/max_exc)のSpearman ρは+0.146〜+0.196止まり=自坑履歴からの運動量予測は弱い(exp100/123のdip外挿壁と整合)→スカラー版の上界を規定。系列版はGR-TVT位相関係など追加情報で上振れ余地があるが、この実測は期待値校正に必須。

**実装**: 本命(prefix系列): build_gr_features.py を全長(既知+評価)で特徴を組む形に拡張: 元15chはbit一致で保持し、+3ch(known_mask, tvt_input_rel=TVT_input−last_tvt(評価部0), dtvt_known=TVT_inputの階差(評価部0))=18ch。WARPDatasetは『prefix P=1024(既知末尾)+評価クロップ』を返し、lossマスクを評価部のみに(collate/warp_ds_lossはmask流用でそのまま)。アンカー・cumsum起点は不変。推論もprefix前置1パス。ビルド汚染対策(exp182)としてprefixはinclination≥85のラテラル部優先 or inclチャネル1本添付。exp227 T4 NBでclean A/B(唯一の差=prefix+3ch)。プローブ(スカラー): broadcast 3ch(lat_tvt_std, lat_tvt_tv, lat_abs_slope300; いずれもpre-PSラテラルのみ=leak-free)を15chに追加した18chでexp216ハーネスA/B(事前チェックコードは実測済みスニペット流用可、770/773井で算出済)。

**期待効果**: prefix系列版: standalone −0.15〜−0.4。根拠: 平坦帯[0,8)は407井(53%)でpooledを動かす感度がある(exp228追加実験の平滑微分3chは逆方向に+1.73動かした)。『動くな』信号の供給は平滑微分NO-GOの鏡像で、易帯を守りつつ動く井のcommitを助ければ帯別相殺でなく両取りの可能性。スカラー版: −0.0〜−0.15(実測ρ0.15-0.20が上界)、主価値は『自坑履歴からの運動量事前は弱い』証拠の確定で高期待の再発明を防ぐこと。tail側(under-warp)への効きはpre-PS motionの予測力次第で不確実。

**リスク**: リーク無し(pre-PSは推論時も既知、exp129のRevINリークは評価ゾーン統計の話で非該当)。exp153『井別offsetはleak-free推定不能』は空間nugget+GR不可視の話で、自坑motion来歴という第3の情報源は完全nullではない(exp104でPS距離×型井信頼度に弱い相関)。リスク: pre-PSトレンドの外挿はexp123(運動モデル傾き)で有害だった系譜=学習に任せるが平坦事前を壊す方向に転べば平坦井悪化が再発。persistence的挙動が強まる分PF corrが僅かに上がる可能性(要報告)。振幅のみ条件付け(方向情報を注入しない)スカラー版はexp123/100と同一の壁ではない。クロスウェル版の運動量事前はexp144の壁→自坑限定厳守。弱シグナル特徴追加はノイズ源にもなりうる(washならrevert)。

---

## Tier 4 — 条件付き・診断価値型

### 案8. typewellルーラーの高解像度化 — アンカー中心±128ft窓 @~1.3ft/token + tvt_relの多スケールPE + tw感度(dGR/dTVT)チャネル

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: features-pure

**機序**: 実測: 現行192トークンはtypewell全域(TVTスパン中央値907ft)を張るため解像度中央値4.75ft/token = GR wiggleスケール(1-5ft)より粗く、当てるべき逸脱量(16-38ft, worst十分位max_exc 37.9)と同オーダー。ルーラーは入力中唯一の絶対レベル情報キャリアなのに、この粗さ+ミスアンカー(統合1)の下で測られた寄与−0.26(exp214)は下界に過ぎない可能性がある。exp228の誤差66%はレベルoffsetであり、レベル情報チャネルの表現改善は誤差構造の本丸を狙う唯一の特徴側レバー。改修: (a)トークンを last_tvt±128ft のアンカー中心窓に張り直し ~1.34ft/token(worst十分位37.9ftも教科書的大外し井a959858cの65ft降下もカバー)、(b)tokenチャネルを (tw_gr, d(tw_gr)/dTVT, tvt_rel) に拡張(dGR/dTVTはdip変換の基本量 exp101/感度ゲート exp050)、(c)tvt_relに波長8..256ftの多スケールsin/cos PEを付与しattentionの精密アドレッシングを可能に、(d)窓外フォールバックとして全域粗32tokenをsource-flag chつきで併置。

**実装**: 特徴再ビルド(tw_tokens生成部のみ変更, T=192+32)+ warp_model.py の tw_in=2→(3+PE次元)の1行級変更。★必ず統合1(再相対化)の後に実施(ミスアンカーのままでは高解像度化の帰属が交絡)。exp216ハーネスでA/B。窓中心は学習時クロップアンカー/推論時last_tvtに追従(統合1の実装をそのまま流用)。

**期待効果**: offset 66%/under-warpへの直接攻撃。GRレジ標準の壁があるため不確実性は大きいが、狙いはstandalone GR測位でなく『既に機能している幾何×GRシナジーに読みやすいルーラーを渡す』こと。−0.1〜−0.5。失敗しても幾何土台とGR系統は不変で脱相関は壊れない。ルーラー寄与が−0.26のままなら『表現でなく原理的限界』という決着がつく。

**リスク**: exp215-(6)はcross-attn強化を🟡低優先と評価(exp073点測位天井~13/exp090非一意)— ただしその評価は4.75ft/token・ミスアンカーの実測前。本案はその評価を単一差分で検証する位置づけであることを明記。GR非一意性(赤色雑音)は窓を狭めても残る=attentionが誤対応にcommitするリスク → 窓±128ftと粗fallback併置で誘導を限定。exp101の壁(生GRだけではdip盲目)はdGR/dTVT chで正面から供給。

---

### 案9. 大域文脈条件付き commit-gain ヘッド(増分への per-well 学習ゲート)= 条件付きde-shrinkの最安プローブ

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: standalone ／ **コスト**: low ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: underwarp-level

**機序**: under-warpの定量像はwarp_amt≈0.27·max_exc+4(傾き≪1)。exp089の大域de-shrink(全井一律倍率)は平坦井悪化で相殺しNO-GOだったが、『倍率を井ごとに特徴条件付きで学習する』形は未検証: 大域average-pool+attn要約から g=1+softplus(MLP(·)) を出し、increments×gしてからcumsum。RMSE最適化の中でネットワーク自身が『この井は逸脱の証拠が強い→gを上げる/平坦→g≈1』を決めるため、exp089の一律倍率が抱えた平坦井の架空wiggle増幅を構造的に回避する。SCA-U2NetのSAM/CAMは局所的な変調で、増分全体の低次元スケール自由度は明示的には存在しない=安価に足す価値のあるinductive bias。exp228の誤差構造では傾き0.27を条件付きで引き上げ、offset支配井(51%)のbias(worst10%で−5.27)を直接削る狙い。

**実装**: warp_model.py forward内に3行規模の追加: h=unet中間(または入力x)のmasked global mean+max pool→2層MLP(64→1)→g=1+softplus(初期バイアスでg≈1=現行と同一初期挙動を保証)、inc_fuse*g→cumsum(sidesも同一g)。これ以外exp207完全同一の単一差分。学習後にgの分布×max_exc/flat_rmseの散布を出し『条件付きde-shrinkが学習されたか』を機序確認(g≈定数に退化したらexp089の再現=即クローズ)。exp227 T4 NBで1 run 1.5-2.5h。判定は標準ハーネス+exp228分解。

**期待効果**: gが井別に分化すれば−0.1〜−0.4(offset成分の条件付き圧縮)。分化せずg≈constに退化した場合は『de-shrinkに使える井別情報が特徴中に存在しない』ことの端的な実証=exp153の近似式天井をWARP内部でも確認したことになり、他のunder-warp系案の期待値を再校正できる。最安(実装数時間+1 run)の割に機序情報が濃い。

**リスク**: exp089(大域de-shrink NO-GO)の条件付き版であり、判別情報が乏しければ同じwashに収束する公算がそれなりにある(これは既知の壁を『踏む』のではなく『壁の位置をWARP内部で測る』設計だが、期待値は控えめに見るべき)。leak-free性は自明(入力特徴のみ使用)。gの自由度がoffsetテールを追う方向に働くとPF corr微増→blend Δ監視。exp194(per-well blend NO-GO)は事後のアーム混合重みの話で、本案はアーム内部のend-to-end学習=非衝突だがユーザへの区別説明を添えること。

---

### 案10. per-well GR標準化 — hzはpre-PSラテラル統計/twは自統計でshape単位に揃え、レベルは別チャネルに分離

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: both ／ **コスト**: low ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: features-pure

**機序**: 実測: 井別hz GR平均はq10-q90で69.5-113.3 API、hz−tw平均差の中央値7.6 API(exp134のfacies nugget ~9.5APIと整合)。現行はglobal正規化のみで、conv filterは±20API級の井別シフトへの不変性を自力学習し、cross-attnはhz GR値とtw GR値を単位不一致のまま照合している。WARPの主項は幾何×GR登録シナジー(交互作用−2.31, GR寄与は生GRch−2.58, exp214)なので、このnuisance次元の除去は登録の解像度を直接上げる。exp228のwash要因だった平滑微分と違い『動け』信号を平坦井に注入しない(純粋な単位変更)ため、平坦井有害(−1.09)チャネルを起動しない。exp215-(2)のGR振幅/offset拡張(🟢判定・未実施)と同じ不変性を、拡張でなく構成で達成する決定論版。狙いはGR応答性のある大変位井のunder-warp縮小(hz/twが共通shape単位ならregistrationがcommitしやすい)。

**実装**: build_gr_features.py の派生版で特徴再ビルド(数分): hz生GRを pre-PSラテラルのみ(|dZ/dMD|<0.17≒incl≥80-85, exp182のビルド汚染回避)の robust統計(median/IQR)で標準化 → 7 GRchを標準化GRから再計算(exp215-(2)注記どおり『7chへ一律affineは誤り・生GRから再計算』)。tw_grはtw自身のrobust統計で標準化。情報破壊回避に broadcast定数3ch(hz_med, hz_iqr, hz_med−tw_med)を追加(15→18ch)。geometry ch不変。exp216ハーネスでclean A/B(唯一の差=特徴)。IQR極小井(静かなGR)には下限ガード。

**期待効果**: standalone −0.1〜−0.4見込み。登録シナジー(主項−2.31)の質を上げる施策で、blend Δ側(現行−1.60)の維持〜微増が主目的。corrへの影響は中立見込み(GR系入力のみの変更で幾何土台不変)。nullなら『GRレベル nuisance は既にconvが吸収済み』という切り分けが得られ、exp215-(2)拡張案の優先度も同時に決まる。

**リスク**: exp131①(pre-PSからの型井較正NG)に見かけ上似るが、あれはPF尤度用に型井GRをクロス回帰で補正した話。本案は各系列を自統計で標準化するだけでクロス回帰なし=exp142/157のDILUTION罠(OLS希薄化)を構造的に回避。GR絶対レベルにfacies情報が残る可能性はbroadcast 3chで温存。平滑統計ch(gr_lstd等)のスケールが変わるためglobal norm(fstd)は再計算で吸収される。

---

### 案11. 幅・attention次元スケーリング(mid_ch16→32, out_ch64→96, attn d64→128, ctx8→16) — 純GR特化の容量検証

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: both ／ **コスト**: low ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: context-arch

**機序**: 純GR WARPは強特徴が長距離情報を運ばないため、ネット自身がGRから長距離構造を組む必要がある(exp206: feature-richでは最深poolがidleだったが純GRでは実仕事をする=exp147と機序が逆)。しかし容量系ノブは深さ(5vs6段, wash)とbackbone種(TCN, NO-GO)しか検証されておらず、幅(mid_ch/out_ch)とattention次元(d64, ctx8)は410kパラメータのまま一度も動かしていない。feature-rich文脈のexp147『容量は非律速』が純GR文脈でも成り立つかは未知で、exp207のundertraining発見(40ep→100epが−1.84)と同型の『学習リソース系の見落とし』が幅側に残っている可能性の安価な排除。

**実装**: warp_model.py のコンストラクタ引数と UNetRegConfig(mid_ch, out_ch)/TypewellCrossAttn(d, ctx_ch) の数値変更のみ(コード改変ほぼゼロ、~1.5-2M params)。exp227 T4 NB の CFG 差替で 5-fold 100ep clean A/B。lrは据置(exp145: lrは非レバー)、epochは収束確認のため120まで許容しプラトー確認。

**期待効果**: −0.1〜−0.3 or wash(期待は小さめ)。根拠: shrinkの主因が情報不足なら容量では動かない(exp228の含意)が、幾何×GR登録シナジー(交互作用−2.31, exp214)の学習が410k・d64で表現律速の可能性は未排除。T4で安価(2h級)なので消去法実験として先に潰す価値。

**リスク**: 既知NO-GO非衝突(段数washは深さ、TCNはアーキ種、本案は幅)。リスク: 容量増で過学習→平坦井の架空ステップ悪化の方向に転ぶ可能性(exp228 fig5③)。EMAで救うのは禁じ手(exp207/210非レバー)なので素のraw+同一checkpoint規則で判定。効いた場合もcorr上昇(PF類似化)は考えにくいが報告必須。

---

### 案12. MD反転 flip 拡張(系列を逆走した仮想井を学習に追加)

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: standalone ／ **コスト**: low ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: training-regime

**機序**: GRはスケール不変赤雑音(exp090)で統計的に反転対称、dTVT登録関係(dGR/dTVT)も逆走で符号整合するため、クロップ[s,e)を反転しアンカー=true[e]・ターゲット=true[e-1..s]−true[e]・符号反転(gr_d1/dzdmd/dxdmd/dydmd を負値化、azimuth+π wrap、gr_d2/rolling系は不変)とすれば物理的に正しい仮想井になる。効果は (a) 大変位サンプルの実効倍増(下降井↔上昇井の方向対称化=方向性 bias の除去)、(b) クロップ起点の被覆偏り(現行 uniform s では位置j<Lの被覆がL倍希薄)の緩和。exp228 の『大変位井の under-warp』は訓練中の大変位サンプル不足も一因でありうるため、そこに教師を足す。

**実装**: 統合1同様サブクラス __getitem__ に p=0.5 反転を追加(~20行)。符号反転は正規化前の raw 特徴空間で実施(正規化後の負値化は mean≠0 で不正)。md_since/frac/dxy/z_rel は PS 参照のまま温存(現行クロップも同じ不整合を許容しており single-diff を保つ)。e=nh の場合は反転スキップ。それ以外完全同一、exp216 ハーネスで判定。

**期待効果**: standalone 0〜−0.2(wash リスク高)。根拠: モデルは 410k と小さく 100ep で honest val 収束済=データ量律速か容量律速か不明。overfit が律速でなければ拡張は wash。一方コストが最小で、効けば他案と直交に積める。優先度は統合1/multi-seedの後。

**リスク**: ①wash 公算が最大(exp228平滑微分と同じ『動く井改善×平坦井悪化の相殺』に落ちる可能性: 反転は変位方向の多様化=『動け』信号側)→帯別分解必須。②PS参照チャネル(md_since等)の意味が反転サンプルで崩れる残留不整合(実装で明記・許容)。③backward-diff が forward-diff になる1サンプルシフト(ERF内で無視可)。既知NO-GOとの直接衝突なし(flip系は本アームで未実施、exp044のflipはSDF系で別物)。

---

### 案13. アンカー jitter 拡張(統合1が前提。疑似ドリフト下での level 再登録を学習させる evidence-conditioned de-shrink)

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: standalone ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: training-regime

**機序**: 現行クロップは常に完璧な oracle アンカー(true[s-1])で学習するため、『アンカーを信じて GR 証拠を軽視する』のがベイズ最適=persistence への縮み(under-warp)が学習される。訓練時にアンカーへ ε~N(0,σ²)(σ≈4ft、まず1点)を加え、tgt_delta=true−(anchor+ε)、ruler の TVT_rel も (anchor+ε) 基準に再参照(★統合1のルーラー再相対化が前提: ruler shift なしでは ε が観測不能なただのターゲットノイズ=純粋な害)。ε は GR↔ruler 登録ミスマッチとしてのみ観測可能なので、『GR証拠があるときだけアンカー(=推論時は累積ドリフト)を疑って level を引き戻す』増分を学習する。これは exp089 の一様 de-shrink NO-GO(平坦井の架空ステップで相殺)と異なり、証拠条件付きの de-shrink。GRが平坦な井では ε 非識別→期待値0を出す=平坦井への害を構造的に抑える設計。

**実装**: 統合1のサブクラスに ε サンプリングを追加(差分~5行)。σ は fold0 で発散域の除外のみ行い(exp145/exp216 プロトコル: 単一foldで採択しない)、採否は σ=4 の full 5-fold 1本で判定。帯別分解([0,8)易帯が悪化していないか)を必須チェックにする(exp216/exp228平滑微分の『帯別再配分 wash』パターンの早期検知)。

**期待効果**: standalone −0.2〜−0.8(不確実性大)。根拠: under-warp は worst10% で bias−5.27ft・warp量は真の逸脱の27%のみ(exp228)。訓練分布を『アンカーは不確か』に変えることは縮みの事前そのものを動かす唯一の学習レジーム側レバー。ただし帯別再配分で wash に終わる既知パターンのリスクも同程度にある。

**リスク**: ①GR証拠を強めるため PF との corr 上昇→blend Δ 縮小の懸念(要 blend 併記判定)。②exp089 大域 de-shrink NO-GO の隣接領域: 差別化は『証拠条件付き』だが、平坦井で架空補正が出れば同じ落ち方をする→帯別分解でゲート。③σ はハイパラ追加=探索コスト。統合1が negative なら本案は自動的に棚上げ(依存関係)。

---

### 案14. レベル追従型2パスattention — pass1の予測TVT軌道でルーラー座標を再中心化

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: context-arch

**機序**: 構造的欠陥の指摘: cross-attnのqueryは生入力15chのみで『いま自分がTVT軸のどこに居るか』の推定を一切含まず、ruler tokensのtw_tvt_relもアンカー相対で固定。井が20-30ft動いた後は、queryがルーラーのどの深度に照合すべきかをネットが暗黙に追跡できず、登録が外れてpersistence事前に引き戻される=exp228のunder-warp(a959858c: 初動で少し下げた後アンカーへ回帰)の機構的説明。fix: pass1で通常どおりd_fuse(積分済みdelta)を出し、pass2でq2 = q + proj(detach(d_fuse))としてqueryに現在レベル推定を注入(等価にtw_tvt_rel−d_fuseの再中心化)、軽い補正ヘッドで増分を修正。登録を大変位でも維持し続けることでwarpのcommitを持続させる。exp214でruler寄与が−0.26止まりだった一因も『レベル盲目query』にある可能性があり、自坑第2ルーラー案との相乗も見込める。

**実装**: warp_model.py のみ変更: forwardを2段化。pass1=現行そのまま→d1。pass2=xattn2(別重みor共有)で q2=self.q(x)+self.level_proj(d1.detach().unsqueeze(-1)/10.0)、ctx2を小型RSU(1段)or 1x1 conv headに通し増分補正inc2(微小初期化=pass2初期no-op)→d2=d1+cumsum(inc2)。損失はd1とd2両方にdeep-supervision(pass1の学習を保つ)。detachでexp100型の再帰発散を遮断。exp227 NBでclean A/B(唯一の差=pass2)。

**期待効果**: worst十分位(bias−5.27系統under、SSE51.5%集中帯)を狙い撃つ設計で、当たればstandalone −0.3〜−0.8のtail回収。ただし登録維持に必要なGR情報が大変位区間に無い井(GR無反応の急降下, exp228 fig6)は救えないため不確実性大。微小初期化+detachにより悪化側は初期no-opで下限が守られる(悪くてもwash)。

**リスク**: exp100(ML dip補正の再帰発散)と同系の反復構造だが、単一追加パス+detach+end-to-end学習+no-op初期化で発散経路を遮断=事前に差異を明記。exp089の大域de-shrinkとは別物(情報を運ぶ再中心化であり一律スケールでない)が、『縮み是正は情報が無ければ不能』の壁と同じ場所を攻めるため、GR手掛かり皆無の井では利得ゼロの覚悟が要る。corrは中立見込み(PFに無い機構)。実装の手数は大きめ。

---

### 案15. level+shape 二頭分解ヘッド(低周波levelは直接回帰・高周波shapeはcumsum維持)

- **Tier**: Tier 4 — 条件付き・診断価値型 ／ **軸**: both ／ **コスト**: med ／ **検証**: ⚠ 検証未完(verifyがセッション上限で中断)
- **統合元レンズ**: underwarp-level

**機序**: shape/levelの分解学習の実装形。★重要な前提修正: exp214のlog_all_direct.log(README未反映の部分実行)でall_direct(15ch, cumsum全撤去)はfold0 10.94/fold1 12.78とcumsum(9.38/10.87)に+1.5〜1.9の大差で負けており、『cumsumを外す』単純案は死んでいる=cumsumの持続性事前はGRシナジーの土台。しかしexp228はcumsumの副作用(early move取り逃がし→恒久offset、path-integralで下流が回復不能)がSSE66%のoffsetを作ることも示す。そこで両立: 教師deltaをσ≈200ftガウシアンでlevel(低周波)とshape(残差)に分解し、shapeは現行どおり増分→cumsum(持続性事前を保持=平坦井の架空ステップ抑制)、levelは第2 outconvから直接回帰(下流位置がz_rel等から自力でlevelを再推定でき、early miss後の回復経路を確保)。final=level+cumsum(shape)。offset 66%を担うlevel成分にだけ『path-integralの呪い』を外した専用経路を与え、shape床6.61ftの資産は温存する。

**実装**: warp_model.pyを拡張: SCA_U2Net_Regのfuse特徴から2つ目のoutconv(level_head, 微小初期化=level事前0)を出しd_fuse=cumsum(inc)+level。教師分解はDataset側でtarget_deltaのガウシアン平滑(σ200ft)をlevel教師、残差をshape教師とし、deep-supはlevel/shape各成分+合成の3系統masked RMSE(重み1/1/1から)。それ以外はexp207同一。fold0で平滑σ∈{100,200,400}の粗scan→full 5-fold。exp214 warp_direct.py(直接回帰ヘッドのinit流儀)とtrain_ablation.pyの重み保存付替パターンを流用。判定は標準ハーネス+exp228 offset/shape分解でlevel成分の誤差が実際に削れたかを直接確認。

**期待効果**: オラクル上限はoffset全除去で11.31→6.61だが現実の学習可能分は一部。all_direct部分実行が示す『直接回帰は単体では劣る』とexp140『direct-delta+強特徴は10.18』の間にあるハイブリッド空間で、−0.2〜−0.6を期待。levelヘッドが動かなければ統合1/2/3と合わせ『level情報限界』の三角測量になる。

**リスク**: all_direct部分実行(fold0/1で+1.5〜1.9悪)が示す通り直接回帰経路は純GR特徴では弱く、level headが実質不活性(wash)に終わるリスクが最大。二頭化はA/Bとしてはモデル変更1点だが自由度(σ, 損失重み)が増えるためfold0 scan→full採否の規律(exp145)を厳守。exp089(大域de-shrink)・exp153(事後offset推定)とは非衝突(levelは特徴条件付きの学習経路)。corr変化要計測(levelを追うとPFに寄る可能性)。

---

## 🔴 敵対検証で却下(実施しない)

### 却下案. 損失プーリングの再パラメータ化 — batch一括sqrt → n加重 per-well RMSE(井レベル勾配の均等化)

- **Tier**: 却下 ／ **軸**: both ／ **コスト**: low ／ **検証**: 履歴=🟡UNCERTAIN / 機序=🔴LIKELY_NOGO
- **統合元レンズ**: target-loss

**機序**: 現行masked_rmseはbatch全8井を1つのsqrtにプールするため、batch内の相対勾配配分はMSEと同一(井間はSSE比例)=高誤差井が同batchの易井の勾配を溺れさせる。exp216はここを更にtail寄り(MSE)にして「易井[0,8)=53%を+1.55悪化・irreducibleテールは報われず・PF corr↑(0.378→0.416)でblend価値減」でNO-GO。本案はその正反対の未検証方向: 損失を L=Σ_w n_w·RMSE_w/Σ_w n_w(井ごとにsqrt→n_eval加重平均)に変える。各井の勾配総量が井内RMSEで自己正規化されて有界になり、(a)flat井/易井の「平坦でいろ」教師が同batchの難井に潰されなくなる(exp228: flat井でWARP有害−1.09・架空ステップの是正)、(b)irreducibleなoffsetテール井(worst77=SSE51.5%)への過剰追従が減る→exp216の逆でPF corr低下→blendΔ改善が期待できる。exp215がHuberを「pooled RMSEはtail支配=metric逆行」で見送ったのは点レベルrobust化の話で、本案は井内はL2のまま井レベルのプールだけ変える別物(点レベルのshape追従は落とさない)。

**実装**: 新exp。/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp204/warp_model.py の masked_rmse/warp_ds_loss を per-sample sqrt 版に差し替えるだけ(pred,tgt,maskは(B,L)なので dim=1 で各行 sqrt(Σr²·mask/n_w) → n_w加重平均。deep-sup 7項とも同じ変更)。exp216と同じくexp207 train_ema.train_fold をimportして warp_ds_loss をmonkeypatch=損失以外完全同一のclean A/B。損失スケールはRMSEと同桁なのでlr=1e-3据置+fold0で健全性確認のみ(exp216のLR知見を踏襲、採否はfull 5-fold)。ablationとして等加重版(1/B)も1本(こちらは長井の点重みがmetricから乖離するため参考扱い)。

**期待効果**: standalone −0.1〜−0.3、blendΔ −1.60→−1.7前後。根拠: exp216の帯別分解が「tail寄り化で易井+1.55悪化/corr+0.04」を実測しており、その勾配再配分を逆向きに戻す本案は易井53%の悪化解消とcorr低下(=blend価値の源泉)を同じ機序で見込める。deploy価値の判断軸であるblendΔに最も素直に効く候補。

**リスク**: MSE(exp216)の単純な裏返しで中難度帯[8,18)(exp216でMSEが−0.65〜−1.09改善した帯=WARPの真価帯)が悪化しpooledがwashになる可能性が最大リスク。ただしexp216と違い「metricの点重みは維持したまま井間配分だけ均す」ためズレは小さい見込み。exp215のHuber見送り判断(点レベル)とは別物であることをREADMEに明記要。判定はstandaloneだけでなくblendΔ+帯別分解+bootstrapで。

**履歴検証(UNCERTAIN)**: 勾配の実態を整理すると: 現行batch一括sqrtは ∂L/∂r_i = r_i/(n·RMSE_batch) で、batch内の相対配分はMSEと同一(案の指摘どおり)。本案は r_i/(Σn·RMSE_w) となり、難井の点勾配を自井RMSEで割る=難井をRMSE_w_hard/RMSE_w_easy(易井5.3 vs 難井25.4で約5倍)ダウンウェイト。これはexp216が測った軸の反対側の点であり「同じ機序の言い換え」ではないが、「未検証の新軸」でもない。REFUTE視点の核心は2つ。①standalone期待値の過大評価: pooled RMSEはSSEテール支配(worst77=51.5%)なので、易井53%の改善はpooledをほぼ動かさず(exp216で易井+1.55悪化がpooled+0.23にしか出なかった非対称性の鏡像)、逆に中難度帯[8,18)299井(exp216でtail寄り化が−0.65〜−1.09改善した帯=易寄り化で悪化する公算が高い帯)の悪化はpooledに大きく出る。したがって案の「standalone −0.1〜−0.3」は符号ごと怪しく、現実的にはwash〜+0.2悪化。②易井の受け皿も小さい: 機序(a)の根拠「flat<4でWARP有害−1.09」は40井のみで、易帯[0,8)407井の大半はbase5.35と既に良好=up-weightの回収余地は限定的。一方でPROMISING側の残る芽は本物: corr低下→blendΔ改善の方向はexp216(tail追従でcorr0.378→0.416/blendΔ−1.60→−1.38)の鏡像として機序的に筋が通り、未検証。かつexp216のmonkeypatchハーネス(clean A/B、集計はexp207既知値bit一致再現済)がそのまま使え、損失スケールがRMSE同桁でlr据置が妥当な点も正しい=検証コストは~2.5-4.5h(MPS)またはexp227 T4で安い。総合: 既知NO-GOの再パラメータ化とは断定できない(方向が逆で未測)が、「帯別再配分はpooledでwashになる」が2回実証済みの土台の上で、standaloneとblendΔが同時に改善するという期待は二重の楽観。判定はUNCERTAIN — やるなら「standaloneはwash〜微悪を許容し、blend絶対値(9.129を割るか)とcorrを主判定にする」と事前に宣言した上での安価な1本が妥当。exp216と同じ帯別分解+bootstrap+同一w_pf sweepでの報告を必須とする。

- 衝突候補: 直接refutedの実験はなし(この構成は未検証)。ただし部分衝突4件: (1) exp216 MSE化NO-GO — 同一軸(損失プーリングのtail加重)の逆方向。逆方向自体は未検証で、exp216の帯別分解が本案の根拠でもあるが、同じ1パラメータ軸の再訪であることは事実。(2) exp215のHuber見送り理由「pooled RMSEはtail支配=metric逆行」(exp135/exp159) — 本案は点レベルL2維持だが井レベルでは全く同じ批判が刺さる: worst77井=SSE51.5%を支配するmetricに対し、その井の勾配を1/RMSE_wで系統的に減衰させる=metricとの乖離はMSE化より大きい方向。(3) exp216+exp228追加A/B(平滑微分18ch)の「帯別再配分→易井⇄中難度トレードで pooled wash〜微負」パターン — この帯間トレードのレバーは既に2回引かれて2回washで、本案は同レバーの3回目(易井向き)。(4) exp228本編 — 支配誤差=大変位井のunder-warp(SSE66%=offset, warp_amt≈0.27·max_exc)であり、本案は大変位井(RMSE_w大)の勾配を正に減衰させる=文書化済みの主要失敗機序を深める方向(exp089「shrinkは非律速」はde-shrink無効の話で、shrink強化が無害という保証ではない)。なおexp194/exp124/exp128のper-well重みNO-GOは推論時blend層の話で、学習損失の井別プールとは別層=衝突ではない。

**機序検証(LIKELY_NOGO)**: コード検証: 前提は正確(warp_model.py L69-73 masked_rmseはbatch×Lを1 sqrtにプール=batch内配分はSSE比例、exp216はbatch間スケールのみ変えた実験で、per-well sqrtはbatch内配分を変える未踏の別軸)。実装(d)も成立(exp216型monkeypatch、損失スケール~RMSE同桁でlr据置可、安価)。しかし機序の核心(c)を実データで直接検証した結果、反証された。exp207/oof_raw.npz+exp201/blend_cache.npz+exp204/gr_features_cache.pklでbaseline再現(WARP11.3089/corr0.3778/blendΔ−1.5956 bit一致)後に測定: (1)★corr(flat残差,PF残差)=0.4076 > corr(WARP,PF)=0.3778。WARPは既にpersistenceよりPF非相関で、現行点はcorr極小近傍。(2)★persistence方向シフト(λ=flat+λ(WARP−flat))はλ0.95/0.9/0.8でcorr0.390/0.400/0.418と単調上昇、blendΔは−1.578/−1.552/−1.473と単調劣化。高誤差井のみ選択shrink(本案の一次効果のより忠実なproxy)でも同方向(corr0.39-0.42、blendΔ−1.57→−1.46)。つまりexp216(tail寄り)もこの案(anti-tail)もcorrを上げblendΔを削る—「exp216の逆だからcorr低下」は軸の単調性を仮定した誤り。(3)機序(a): exp216の帯別表が「井重み↔move-commit」の結合を実証済みで、大変位井の減重はexp228の支配的誤差(bias−5.27の系統的under-warp)を深める方向。standalone上積みはover-commit刈りの−0.09(oracle λ0.9)が上限級。(4)機序(b)の帯算術は非対称に不利: flat帯[0,8)のSSEは17.9%のみで−20%誤差削減(楽観)でもpooled−0.37 oracle、一方減重される[12,18)+[18+)はSSE63.3%でexp216が実改善した−0.65〜−1.09を返上するとpooledはwash〜悪化。(5)追加欠陥: per-well RMSEはノルム型損失=井誤差→0でも勾配ノルムが減衰しない(eps=1e-8はsmoothingスケール1e-4ft)。収束時に易井53%へ「irreducibleノイズを当てろ」の一定圧が掛かり続け、狙いの架空ステップ是正が逆に悪化しうる(要大eps=未記載の自由度)。残る不確実性は「再学習はshrink族で表現できない再配分をするかも」のみだが、実測済みの隣接点(exp216)とシミュレート隣接点(persistence側)が両方ともdeploy軸を劣化させる以上、期待値は負。

- ブレンド影響: 提案の予想(corr低下・blendΔ−1.60→−1.7)と逆: 一次効果probeでは corr(WARP,PF) 0.378→0.39〜0.42に上昇、blendΔは−1.60→−1.55〜−1.46に縮小(選択shrink proxyで−1.57〜−1.46、global λ0.9で−1.55)。根拠=corr(flat,PF)0.408>0.378で、under-warp深化はPFと共有する「アンカー起点の変位取り逃がし」成分を増やすため。deploy価値(blendΔ)は改善でなく毀損の公算。

---

### 却下案. 統合3: per-well level/shape分解損失 — 恒等分解 RMSE²=offset²+shape でoffset(bias)成分をλ倍

- **Tier**: 却下 ／ **軸**: standalone ／ **コスト**: low ／ **検証**: 履歴=🔴LIKELY_NOGO / 機序=🔴LIKELY_NOGO
- **統合元レンズ**: target-loss, underwarp-level

**機序**: exp228の核心=誤差の66%がper-well定数offsetでshapeは床6.61ft(≒線形床6.70)に到達済み。しかし現行のper-batch pooled RMSEは両成分を混然と平均しており、点数の多いwiggle誤差が勾配を占有してDC(level)成分の圧が相対的に薄い。恒等式 Σr²=Σ_w n_w(m_w²+s_w²)(m_w=crop内平均残差=level項, s_w=偏差=shape項)を使い、損失を sqrt(Σ_w n_w(λ·m_w²+s_w²)/N) に再パラメータ化(λ=1で現行とbit等価=パリティ検証内蔵)。λ>1でDC成分へ勾配を再配分し『GR+幾何系列に条件づけたlevelコミット』へ容量を再配分=『学習された条件付きde-shrink』。post-hocの大域de-shrink(exp089 NO-GO)と違い入力条件付きで「証拠がある時だけ強くコミットする」ことを学習させる損失側レバー。worst帯のbias−5.27が系統的(符号=変位方向へのunder)である事実は条件付きで未回収のlevel信号が残る可能性を示す。exp216のMSE化(誤差の大きさで点を再重み付け→易井under-fit)と異なり、井単位のbias項は易井では『平坦を維持すれば最小』なので平坦井に架空ステップを足す誘因を増やさない設計。

**実装**: exp216 run216.pyの損失monkeypatch方式を流用(train_ema.train_fold import+warp_ds_loss差し替えの1点差分)。masked_rmseをper-well平均m_wと偏差s_wに分解して再合成する版に置換(数行、mask対応の行内平均、fuse+6 sidesに適用)。λ=1でexp207再現をスモーク(bit等価確認)→fold0でλ∈{0.5,1,1.5,2,4}をscan(発散域除外のみに使用、採否はfull 5-fold=exp145の罠回避)→bestλでfull。RMSEの形(sqrt)は維持しMSE化しない(exp216の教訓)。判定はexp216 analyze(standalone+corr+blend+bootstrap)+帯別分解(flat_rmse帯)で平坦井非悪化を確認+exp228ハーネスでoffset/shape比率の変化を直接観測。MPS 5-fold≈2.5h/λまたはexp227 T4。

**期待効果**: 不確実性大の探索枠: −0.3〜+0.3(現実的期待−0.1〜−0.4)。66%SSEを占める成分への直接の勾配再配分で当たれば効果が最も大きい軸。worst10%のbiasは系統的(−5.27=under-commit方向が既知)なので完全なpure-nuggetではなく『符号は逸脱方向』という条件付き構造があり損失圧で部分回収可能な種類。副次価値: λ-sweepでoffset成分がどこまで動くかが『under-warpの学習可能限界』の直接測定になる(帯別分解でどの帯のoffsetが動くかが読める)。

**リスク**: 既知の壁に最も近い案であることを明記: ①levelを追う=irreducible nugget(exp029/153)を追うになればexp216と同型(易井悪化+PF corr↑でblendΔ減、blendΔ<−1.60維持を採否条件に)、②exp089(de-shrinkは非律速・壁は信号)と同じ場所に当たる公算をexp228自身が指摘済→安価な白黒テスト(1本のfull run)と位置づけ、corr>0.40なら即撤退。損失変更のみなので既知NO-GO(MSE化・EMA・Huber)とは非衝突。優先度は統合1/2の後。

**履歴検証(LIKELY_NOGO)**: 損失形式は新規だが、破るべき壁は3方向+本レビューの新実測で「信号不在」が確定している場所。(1)理論: 恒等分解 λ·m²+s² は非制約最適解を変えない(両項とも条件付き期待値が最小化子)。λの効果は勾配配分/容量再配分のみ=収束済モデル(ep70-80プラトー, exp207)への最適化ダイナミクス賭けで、しかも再配分先のDCターゲットは実測unlearnable(exp153 GR不可視corr0.069, exp089 unleash→全ノイズ)。容量をunlearnableターゲットへ再配分=ノイズfit。(2)実測: exp207 OOFで大域k*=0.888<1。worst10%のbias−5.27は実在するが、平坦井の架空wiggle過剰commit(帯k*=0.14-0.24=易井はむしろ大幅shrinkを欲する)が正確に打ち消しており、λ>1の一様なcommit圧は測定済みの負勾配方向(k=1.1相当で+0.23)を押す。条件付きで効くにはλでなく判別信号が必要で、それが不在なのが壁の正体。oracle帯割当でも大変位帯の利得は−0.7止まり。(3)前例パターン: 「動く井を助け平坦井を壊す」シーソーはexp216(損失側)とexp228平滑微分(特徴側)で2回実測され、いずれもwash〜net負+corr↑+blendΔ減。本案は同シーソーへの3度目の別ハンドル。(4)希釈: 学習時m_wはcrop起点擬似アンカーからのcrop内driftで、deployのPS起点~4840ft levelオフセットとは別量(97.9%井がcrop学習=fable2アンカー不一致)。DC圧はdeploy量に直接当たらない。同じターゲットを狙うなら未実施の「アンカー距離是正」(fable2案7)の方が筋。提案自身がexp089/153衝突を認め「安価な白黒テスト」と位置づけるのは誠実だが、白黒は本レビューのk-sweepで既にほぼ黒が出ており(de-shrink方向の大域余地なし+条件付き信号不在の実測)、fullラン1本の価値は「λ-sweepによるunder-warp学習可能限界の直接測定」という副次計測に限られる。

- 衝突候補: ①exp216(MSE損失NO-GO): 同一容疑者(per-batch pooled sqrtの勾配ミス配分)への2度目の損失側是正。exp216で機序は正しくてもnet負(易井+1.55悪化/最難帯irreducibleで+0.64/corr0.378→0.416/blendΔ−1.60→−1.38)が実測済。本案は「点の大きさ」でなく「井内DC」軸だが、押す先(大変位井のcommit増)は同じ。②exp089(shrink非律速): de-shrink族の直接衝突。unleashで振幅は増えるが全ノイズ・level_corr崩落=「壁は信号」。★本レビューで現行WARP OOF上に新規実測: 大域de-shrink最適k*=0.888<1(モデルはpooledでは既にnet過剰commit側)、k=1.1で+0.23悪化=「系統的under-warp」は大域損失圧で回収可能な余地ゼロ。③exp153/exp029/exp105/exp208: λ圧が収益化すべき「条件付きlevel信号」は実測不在(GR-shift↔真level corr0.069=GR不可視、空間pure-nugget、符号予測不能、exp228 fig6=大変位時にGR無反応)。帯別oracle k*が必要とする判別情報=「TVTがどれだけ動くか」はまさに予測不能量そのもの。④exp228平滑微分A/B: 同じ帯別シーソー(動く井改善↔平坦井悪化で相殺+corr↑0.394)の特徴側での再現=このシーソーへの3度目のプル。⑤NO-GOリスト「大域de-shrink(exp089)」に本レビューの実測(k*=0.888)がアーム固有の裏付けを追加。非衝突(公平性): per-well level/shape分解λ損失そのものは未実施でbit同一の再試行ではない、λ=1パリティ内蔵・易井の直接項incidence(m_w≈0)がMSEと異なる点は本物。EMA/Huber/MSE化との非衝突主張は正しい。

**機序検証(LIKELY_NOGO)**: 機序の核心前提が実コードで不成立: (1)warp_model.pyはcumsum後に損失を取るため、増分inc_jへの勾配はΣ_{t≥j}r_t=下流残差和。定数offset残差は建設的に累積(∝m·(n−j))、wiggleは相殺=DC成分は既に勾配支配的で、かつSSEの66%=損失質量でも既に支配的。「wiggleが勾配を占有しDC圧が薄い」は本アーキでは逆。λ>1は既に支配的な圧の増幅にすぎない。(2)致命的な訓練/推論ミスマッチ: 97.9%の井がn_eval>2560(中央4840)でほぼ全crop切り出し+crop起点は真値アンカー(teacher forcing)。exp228の66%offsetは全井・実アンカー累積量だが、損失側m_wは窓内DCドリフトのみ。早期変位を含まないcropはm_w≈0でλ項が不活性=推論offsetを生む井区間に圧が届かず、圧は変位跨ぎcropに集中=「変位が見えたら強くコミット」に帰着し、これはexp228平滑微分・exp216で二度washが実測された共有応答関数経由の帯別再配分と同一経路。(3)「符号が系統的=条件付き信号残存」は真の変位方向で条件づけたoracle量(exp105: 符号はleak-free予測不能、exp228 fig6: 大外し井の変位期にGR無応答)。二乗損失のλ重みは情報制約下の条件付き平均最適を動かさず、容量/フィット配分の移動のみ=under-warp 0.27勾配はGR非一意性下のBayes最適縮みである公算。反面、実装(d)は完全成立: batch行=1井crop、行内masked平均でm_w/s_w厳密、λ=1 bit等価パリティ内蔵、exp216型monkeypatch単一差分、撤退基準(corr>0.40)も明示=安価な白黒テストとしての設計品質は高い。ただし「当たれば最大」の因果ストーリーが前提レベルで崩れており、期待値は3回目の同型wash。exp216との唯一の実差(易井を直接down-weightしない)がwashを回避する可能性は残るが薄い。

- ブレンド影響: λ>1はWARPのコミットを大変位井=PFの得意領域(exp228: PFが−2.39圧勝)へ寄せるため corr(WARP,PF) は上昇方向: 0.378→~0.39-0.42と予想(exp216の同型tail-chaseで0.378→0.416実測)。blendΔは−1.60→−1.35〜−1.55へ縮小(deploy価値毀損)が主予想。λ控えめ(1.5)なら変化は小さくwash寄り。λ<1側はshape床6.61到達済みのためstandalone悪化のみでblend改善の見込み薄。案自身のcorr>0.40撤退基準に早期到達する公算が高い。

---

### 却下案. β-NLLヘテロ分散ヘッド(学習されたper-position減感 — 分布ヘッドだが単峰でMTP非衝突)

- **Tier**: 却下 ／ **軸**: both ／ **コスト**: low ／ **検証**: 履歴=🟡UNCERTAIN / 機序=🔴LIKELY_NOGO
- **統合元レンズ**: target-loss

**機序**: irreducibleな井別offset(空間pure-nugget, exp029/153)を含むデータでは、二乗系損失は回収不能な位置にも勾配を割く。fuseに1chのlog σ²ヘッドを足し、fuse項をβ-NLL(L=[r²/σ²+log σ²]·detach(σ^2β), β=0.5)化すると、ノイズの大きい(=offsetが乗って報われない)井/位置はσが上がって自動的に減感、易井・平坦井は逆に増感される=per-well RMSE化と同方向の再重み付けを手作業の閾値なしにデータから学習する版。予測は平均ヘッドのままで推論経路は不変。exp228の構造(テール77井がSSE51.5%を占めるが縦シフトでしか消えない=学習で追っても報われない)に対し「追わない」ことを損失が自分で学ぶ。副産物のσは診断用(deployには使わない=per-well blendゲートNO-GO exp194に踏み込まない)。

**実装**: 新exp。/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp204/warp_model.py のWARP_U2Netに logvar 用 1x1 conv を1本追加(outconvと同じ6ch concat入力、微小初期化)、warp_ds_loss のfuse項のみβ-NLL化・6 sides はRMSEのまま(差分最小化)。σはinc空間でなく積分後delta空間に付ける(offsetの自己減感が狙いのため)。exp216流A/B、β∈{0.5,1.0}をfold0で確認→full 5-fold。パラメータ増は数百でruntime影響≈0。

**期待効果**: standalone −0.1〜−0.3(per-well RMSE案と同方向・学習版なのでper-position適応の分だけ上振れ余地)、blendはcorr低下方向で−1.60維持〜改善。根拠: exp216が示した『irreducibleテールを追うと易井が犠牲になりcorrも上がる』の対偶を、閾値設計なしで実装する筋。

**リスク**: 分布ヘッドだがexp148 MTP NO-GO(誤差が多峰でない)とは非衝突(単峰Gaussian・平均予測は不変)。リスク: ①NLLはσの学習が速すぎると平均がunder-fitする既知病理(β-NLLのdetach重みで緩和するが要監視)、②減感がWARPの真価帯(大変位井+8.23)まで及ぶとwashリスク、③損失スケールが変わるためfold0でlr健全性確認要(採否はfull、exp145)。per-well RMSE案と機序が重なるため、その帯別結果を見てから片方に絞るのが効率的(易帯改善/中難帯悪化なら本案のper-position適応に切替価値)。

**履歴検証(UNCERTAIN)**: REFUTE試行の結論: 完全な既踏でないためLIKELY_NOGOにはしないが、提案の中核仮定2つに履歴ベースの疑義がある。①「σがirreducibleなoffset位置を選択的に減感する」仮定 — σは平均ヘッドと同じ15ch+typewellトークンしか見えず、井別offsetはその入力から leak-free 予測不能(exp029/105/153/189で確立)。σが実際に学習できるのは粗い変位量プロキシ(warp_amt相当)まで=「per-position適応」は実質的に帯別重み付けに退化し、exp216(鏡像方向NO-GO)/exp228-A/B(wash)で2回試された軸の3回目になる公算。②期待利得−0.1〜−0.3のSSE算術が合わない — 易帯[0,8)407井はRMSE5.35で改善ヘッドルーム小(flat<4井のWARP害は−1.09のみ)、一方引き抜かれる中難帯[8,18)はSSEレバレッジ~3.4倍。両立には減感が中難帯でゼロコストである必要があるが、exp216がその帯の重み応答性を実証済で矛盾。現実的な事前分布はstandalone wash〜微負(exp216/exp228-A/Bパターンの再現)。他方、擁護材料: 方向自体は未検証(exp216はMSE方向のみ棄却、「全LRでRMSEを超えない」はMSE側の結論)、β=0.5のdetach重み+fuse項限定(sides据置)で病理と効果量が有界、exp216のA/Bハーネス(exp207 bit一致検証済)が再利用可能でコストは真に低い。fold0でβ∈{0.5,1.0}+帯別分解+corr追跡を先に見る設計は妥当。kill基準を明確化して回すなら安い賭けだが、期待値はブリーフ記載より低く見積もるべき。

- 衝突候補: 直接の再実験(literal re-tread)は無し — NLL/heteroscedasticヘッドは全EXPコードgrepで未実装、all_exps.mdにも該当なし。ただし部分衝突が3件: (1) exp216 MSE化NO-GO=同一アーム・同一軸(損失による帯別再配分)の鏡像方向。exp216の帯別表は中難帯[8,18)(299井)が損失重みに実応答する(重みを上げると−0.65〜−1.10改善)ことを実証済=そこから重みを引き抜くβ-NLLは「タダの減感」でなく中難帯悪化のコストを払う。(2) exp228追加A/B(平滑微分18ch)=特徴側の帯別再配分もwash(+0.06)で、結論が「律速はshapeでなくlevel offsetゆえ帯間再配分では動かない」と明記=同じ綱を3回目に逆向きに引く形。(3) exp020 Rung0.5 per-state σ=学習された状態依存ノイズσがこのデータで過学習した先例(PF文脈で弱い衝突)。さらに機序的緊張: exp228が特定した系統的失敗=under-warp(warp_amt≈0.27·max_exc+4、persistence事前への縮み)に対し、β-NLLは残差の大きい大変位井でσ↑→平均勾配↓→縮み圧を増やす方向で、このアーム唯一の実証レバー(exp207 epoch40→100=warp圧増加で−1.85)と逆向き。非衝突は提案の主張通り確認: exp148 MTP(多峰前提で別機序、単峰σヘッドは非該当)、exp194/105/124(σ非deploy)、exp210 EMA/checkpoint(不変)。

**機序検証(LIKELY_NOGO)**: コード実読(warp_model.py / train_warp.py / train_ema.py / build_gr_features.py / exp140 src/model.py L157-196)に基づく反証。

(a) offset 66%に効くか → 効かない公算大。exp228の誤差解剖では offset の中身は under-warp(warp_amt≈0.27·max_exc、系統的under-commit)。cumsum構造上、早期変位の取り逃がしは下流全点に定数残差として蓄積し、その蓄積ペナルティこそが「commitせよ」という唯一の学習圧。β-NLLの1/σ²減感は、まさに残差が大きい(=under-warp中の)井/位置の勾配を落とすため、この圧を選択的に除去し、平衡のwarp量傾き0.27をさらに下げる=offset SSEを増やす方向。また「報われない位置を追わない」という前提はテールの誤ラベル: WARP worst十分位(21.5ft)で同じGRを使うPFは7.76を出しており、テールの大半は回収可能な信号(epistemic)であって aleatoric noise ではない。真にirreducibleな井別nugget(√c0≈8ft, shape床6.61)はWARPテール誤差より小さい。β-NLLはepistemicなunder-commitをaleatoricとして学習で固定化する。

(b) 帯別再配分 → 構造的にその鏡像版。易帯[0,8)は407井(53%)だが SSE比~12%のみ(407·5.35²/全94.5k)。ヒロイックに−0.35改善してもpooled−0.09。一方 [18+)67井が+1.07悪化(exp216の逆符号スケール)でpooled+0.2。pooledはテール支配(worst77=51.5% SSE)なので、テールから重みを逃がす再配分は算術的に上限が低く下限が深い。期待値はexp228平滑3chと同様のwash〜微負であり、claimの standalone −0.1〜−0.3 に根拠がない。

(c) corr/blend → 後述(blend_impact)。「corr低下=blend改善」は片面のみ。blend Δはcorrとstandaloneの積構造で、σ_warp↑とρ↓は概ね相殺。

(d) 実装 → A/B自体はexp216 harness流用でクリーンに組めるが、指定どおりの実装には3つの機序的欠陥がある。①配線の自己免罪ループ: outconv入力はside1-6の増分予測そのもの(model.py L157-164, L193のcat[d1..d6])。logvarヘッドを同入力に付けると、σが「モデル自身の予測増分」の関数になり、大きな動きを出すほど自分のσが上がり自分のペナルティが下がる(β-NLLのdetachは重み係数の勾配を切るだけで、この関数的結合は切れない)。動きへのcommit全般(真も架空も)が一様に減感=under-warp促進。②σモデルの表現力不足: 1x1 convでは残差分散の主構造(delta空間でmd_sinceとともに成長するpath-integral構造, exp154)も井別ノイズ水準も表現できない。③希釈: 損失はfuse+6 sidesの等重み7項(warp_ds_loss L76-81)で、fuseのみNLL化してもトランクの学習圧の大半は素RMSEのsides 6項が握る=処置が届かず最尤の結果はwash。加えてlogvar微小初期化だとσ≈1に対し残差O(10ft)でNLL項が初期に他項の~100倍となり、bias初期化≈log var(target_delta)かclampが必須(proposal未言及)。fold0スクリーンにはexp145非転移の但し書きも要る。

総合: 機序の核(「追わないことを学ぶ」)が誤差の生成機序(under-commitの蓄積ペナルティが唯一の是正圧)と正面衝突し、帯別再配分パターンの3回目、かつ指定配線に自己免罪・希釈の欠陥。低コストなのは事実で、どうしても軸を潰したいならσ入力をside増分でなくdecoder特徴(or 入力特徴)にし、logvar bias初期化を直し、fold0でwarp_amt傾きとflat_rmse≥12帯Δを先行指標に見る形が最小反証実験だが、期待値はwash〜微負。

- ブレンド影響: corr(WARP,PF)は横ばい〜微減(0.378→~0.35-0.38)と予想: テール井の予測がpersistence側に縮み、persistence残差はPF残差と低相関のため。ただしWARP standaloneは+0.0〜+0.4悪化方向(価値帯flat_rmse≥12の+8.23が侵食)で、pairwise blend Δは−1.60→−1.45〜−1.60(改善せず。exp228平滑3chが逆方向からcorr+0.016/Δ−1.54に劣化したのと対称)。claimの「corr低下でΔ維持〜改善」はσ_warp増を無視した片面評価。さらにdeployの本線5-6アームblend(exp222/226)には既にpersistence-hedge成分がspan内に存在(exp220 armR、HGB/stack系)するため、flat寄りに縮んだWARPは既存spanと冗長化し、限界upliftはpairwise値以上に縮む公算。blend Δ改善の見込みは薄い。

---

### 却下案. 平坦域増分スパース化の補助損失(真がflatな位置でのみ |inc_pred| をL1ペナルティ、ゲート無し)

- **Tier**: 却下 ／ **軸**: both ／ **コスト**: low ／ **検証**: 履歴=🔴LIKELY_NOGO / 機序=N/A
- **統合元レンズ**: target-loss

**機序**: exp228: ほぼ平坦井(flat_rmse<4, 40井)でWARPは有害(−1.09)、fig5③のed6436d6は架空の7ftステップで自滅、易帯[0,8)は53%を占めpooledを支配。exp228追加実験(平滑微分特徴)も「動く井改善+平坦井悪化で相殺wash」であり、次の一手として「平坦井で発火させない」が示唆されたがゲートは未実施。本案はそのゲート無しの損失版: 増分 inc_pred = diff(d_fuse)(cumsumの差分で厳密復元=モデル改変不要)に対し、真の増分が局所的に≈0の位置(|dtvt_true|の±10ft膨張窓maxが閾値ε未満)でのみ λ·|inc_pred| を足す。真に動いている位置は一切罰しない片側マスク付きスパース化なので、「動くな」の教師を平坦位置に限定注入し架空ステップだけを抑える。under-warp(動く井の縮み)を悪化させない設計。架空wiggleはWARP固有の失敗(PFは共有しない)なので、除去はWARP固有誤差の削減=corrを上げずにstandaloneを削れる筋。

**実装**: 新exp。損失のみの単一差分: /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp204/warp_model.py の warp_ds_loss に aux項を追加(inc_pred=torch.diff(d_fuse,dim=1,prepend=0)、flat_mask=1[max_pool1d(|diff(tgt_delta)|, k=21)<ε=0.05]、L_aux=λ·Σ|inc_pred|·flat_mask·mask/Σ)。tgt_deltaから計算するので学習時のみ・leak無し。exp216流のmonkeypatch A/B、λ∈{0.1,0.3}をfold0で絞り採否はfull 5-fold(exp145の単一fold罠回避)。

**期待効果**: standalone −0.1〜−0.3(易帯53%の平坦井有害−1.09の部分回収+動く井の平坦区間のノイズ減)、blendは中立〜微改善(WARP固有ノイズの除去はPF corrを上げない)。根拠: exp228で平坦井有害とその実例(架空ステップ)が定量・可視化済で、攻撃対象が明確。

**リスク**: exp215案(C)「増分損失hybrid」は🟡『drift直撃だがflat-TVTゆえ脱相関潰す両刃』と警告済 — 本案は全域L2 hybridでなく平坦位置限定・片側L1なので同一ではないが、λ過大だと予測全体がflat-TVT側へ寄りWARPの脱相関価値(corr0.378)を潰す同型リスクがある(λ小から、corr監視必須)。また真のステップ近傍のタイミング誤差を二重罰しないよう膨張窓が必要(実装済み設計)。ε/λ/窓幅と3ノブあるのでfold0絞り→full1本に節制。

**履歴検証(LIKELY_NOGO)**: 機序の言い換え判定: 本案=「増分ドメインの縮小正則化を真増分でマスク」だが、ε=0.05では真増分がほぼ全点で閾値未満(TVTは0.02ft/ft級の緩慢な累積で動き、離散ステップは少数)のためマスクが実質外れず、exp215が両刃と警告した全域増分損失に数値的に一致する。εを本当に平坦のみに絞る(~0.01以下)とマスク対象=40平坦井の架空ステップ等に縮み、その完全成功のoracle天井がpooled−0.067(自前計算, exp228 wells.csv)で、期待利得−0.1〜−0.3は自称機序に対して1.5〜4.5倍過大。さらに固有の技術穴: ±10ft膨張窓は真ステップ近傍しか保護しないため、ステップ取り逃がし後の遅れ挽回(真が既に平坦な位置で主損失が「動け」と要求する局面)をaux項が抑圧し、under-warp(SSE66%・max_exc>15かつ低勾配の井=SSE86%)の回復経路と勾配衝突する。また「WARP固有ノイズ除去はcorrを上げない」という主張は方向として誤り: アーム固有(PF非相関)分散の除去は cov据置きでσ_W縮小→corr上昇が数学的帰結で、実際この モデルへの介入2件(exp216/exp228)は両方ともcorrを上げた。総合: 正確な形(学習時oracleマスク片側L1)は未実施であり安価ではあるが、①利得天井が主張の下限未満、②同一モデルで2回実測済みのシーソーwashパターン、③flat強制ファミリのNO-GO群、④支配誤差(縮み)と同方向の正則化、の4点で機序衝突が濃い。εを絞った低λ版が「無害・微小」で終わる公算が支配的で、実験価値は低い。

- 衝突候補: (1) exp215 fable2 案(3)「増分損失hybrid」🟡の再パラメータ化 — ★決定的な数値事実: exp228/wells.csv の tv/n から mean|dTVT| は全773井で <0.05 ft/ft(大変位井 max_exc>25 でも中央値0.019)。提案の ε=0.05+±10ft max-pool マスクは「平坦位置限定」のつもりでも実際は全井のほぼ全点を被覆(局所勾配≥0.05の点の±10ft以外すべて)= exp215 が『評価ゾーンはflat-TVTゆえ増分損失は実質flatness/persistenceペナルティ』と警告した近全域増分損失そのもの。「平坦限定だから同一でない」という差別化が数値的に崩壊。案(6)|真増分|重み版も同族(相補マスク)で🟡止まり。(2) exp228自身の結論と2重衝突 — (a)第1の利得源「平坦井有害−1.09の回収」: flat_rmse<4は40井・全SSEの1.5%で、oracle天井(該当井を完全にflat化)を実測すると pooled −0.067。claimed −0.1〜−0.3 の下限にすら届かない。(b)第2の利得源「動く井の平坦区間ノイズ減」: それはshape誤差であり exp228 が『shape追従は既に6.61ft(≒線形床6.70)、ここを削っても効果は薄い』と明記済み。(c)支配誤差は under-warp=過剰縮み(SSE66%, warp_amt≈0.27·max_exc, bias−5.27)で、増分スパース化=縮小正則化は支配誤差と同方向に押す。(3) 帯別再配分washの3回目 — exp216(MSE: 中難帯改善/易帯+1.55悪化/net+0.23, corr0.378→0.416, blendΔ−1.60→−1.38)と exp228平滑微分(動く井−2.33改善/易帯+1.73悪化/net wash, corr→0.394, blend→−1.54)で、同一モデル上の帯間シーソーが両方向で実測済み。本案は同じシーソーを平坦側から引く3回目。(4) flat強制ファミリのNO-GO — exp193(PF flat-TVT attractor: over-drift井救済と真dip井破壊ba48188d 6.7→46.7が相殺wash、機序=どの井がdipか入力から予測不能)、exp173(persistence level事前: 773で+0.185悪化)、exp151(flat vs move は入力から過少決定)。学習時oracleマスクは推論に持ち越せず、モデルは曖昧なGR文脈への「平均的慎重さ」=under-warp増としてしか汎化できない構造。(5) exp089: shrink軸は非律速(両方向とも)。

---
