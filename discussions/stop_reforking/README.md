# Discussion 整理: "Stop reforking — where the error actually lives"

- **Topic id**: 712037 / **Author**: Georgy Mamarin / **Votes**: 15 / **Comments**: 23
- **Posted**: 2026-06-22（最終更新 v2 / コメント最新 2026-06-30）
- **URL**: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/712037
- 生データ: [raw_table.txt](raw_table.txt)（OP本文+ツリー）, [raw.json](raw.json), [comments_full.txt](comments_full.txt)（全23コメント全文）
- 図: [fig_oracle_ladder.png](fig_oracle_ladder.png)（後述の核心論点を可視化）

---

## 0. 一行サマリ

> **「公開NBをフォークし合って~7.2に群がるのをやめろ。残差のどこまでが配布データから回収可能かを held-out で測れ」**という"負け筋の地図"スレッド。
> 結論は**我々の160実験とほぼ完全に一致**する（per-well の誤差構造・GR の天井・CV→LB の蜃気楼・seed 変動）。
> 一方、v2 の楽観的主張（heel較正でdatum 80%回収 / GR回転デノイズ / 「datumは易・shapeが難」）は**我々の実測と正面衝突**する。Tucker の「per-well-only 単一モデルで pooled ~5ft」は**未検証の強い主張**で、我々の床では否定できない（§4 訂正）。

---

## 1. OP（Georgy Mamarin）の主張

公開解の大半は1本の強いパイプラインをフォークして ~7.2 に固まっている。新しいフォークを足す代わりに、**「残った誤差のうち配布データから回収可能な分はどれだけか」を held-out で測定**した。

1. **per-row のターゲットは 1 well あたり 1 つの数（drift slope）に縮約される**（面は ~99% 線形）。
2. その slope は**legal な特徴から unseen field では学習不能**（field-grouped OOF R² < 0、shuffle-control 済）。
3. 理由: **GR は粗い信号は運ぶ（PF で ~16→~10ft）が、fine な per-well slope を legal calibration で pin できない**＝測定された縮退（degeneracy）であって追うべき性質ではない。
4. 進捗に見えて罠な2つ: **(a) CV→LB の蜃気楼、(b) seed / refork 変動**。
5. fork-and-go harness（`oracle_ceiling` + `wall_test`）を同梱。自分の OOF を入れれば天井と wall test が読める。
6. 「**field-grouped・leak-free で per-well drift を当てる信号を見つけたら本当に見たい。harness に掛ける**」と公開招待。

### v2 アップデート（OP冒頭 + コメント C01）での2つの訂正

- **(訂正A) リーク撤回**: 「public board は train コピーの3井でリーキー」は**誤り**。data page 通り、example test/ は採点時に ~200 隠しテスト井に差し替わる。リークは無い。honest CV が論点。
- **(訂正B) 「legal wall」は壁でなかった**: datum scan は flat-surface 較正だと 8% しか当たらないが、**known heel で gain/offset を合わせると ~80% 回収**（oracle 82% にほぼ一致）。「8% は較正のせいでデータのせいではない」。さらに **Tabish の "GR回転デノイズ" で 84% に**。結論を反転して「**datum は legal に pin 可能、難しいのは per-well の shape の方**」。

---

## 2. コメントツリーの主要論点

| # | 誰 | 要点 |
|---|---|---|
| C02/C08 | **Tucker Arrants** (+10/+5) | **「単一モデルで CV ~5ft、4ft 未満も可」。pooled per-row RMSE で、per-well データのみ（cross-well/空間/external tops なし）**。公開NBは LB を seed ノイズで過学習してるだけ。 |
| C07/C10/C12 | Georgy | Tucker の ~5 は自分の per-well-line oracle(~6.6ft pooled) より下＝wiggle まで当てている。だが**自分は per-well holdout で PF ~10ft 止まり、CNN+GBM でも残差 corr~0.6 で blend 効かず ~5 に届かない**。「君のモデルが何か違うか、public test が皆に甘いかのどちらか」。 |
| C13 | Ioannis M (+1) | リーク誤解の指摘（public scoring=3井 ではなく、~200 テスト井の26%）。→ Georgy 撤回（C15/C16）。 |
| C03/C04/C06/C18/C19 | Rishikesh/Cody_Null 他 | **BirdCLEF+ アナロジー**: 終盤に private が小さくノイジーで、blend が seed 運でリシャッフル。fork-farming と seed-noise reshuffle は同じコインの裏表。 |
| C01 | Georgy | **bimodal-tail hedge（pilkwang 提案）**: worst-decile 井で2つの GR-misfit 谷から mode weight を読み、commit せず **posterior mean** を出す → datum 誤差 5.8→5.1ft（固定midpoint に勝つ）。 |
| C20/C21/C22 | lucian kucera | 7.2 停滞は「皆が他人のNBを混ぜてるだけで新規性なし」。Georgy: 7.2 は根本的な壁とは言ってない、これは1つの具体的な負け結果（GBDT は held-out field で drift slope を当てられない）。 |
| C00 | wharekawa (-2) | 別チームの独立再現。**Georgy の 9.07/6.59/3.00 と 15.9 null を完全再現**。cross-well ANCC 再構成が leave-field-out で失敗する機序＝**誤差 ~ dip-rate × 井間距離（0.035 ft/ft × 1–5kft ≈ 35–175ft）＝測量密度の限界、手法の限界ではない**。identity **TVT = ANCC − Z + b_well**、b_well を anchor で pin すると残差は近傍が解けない differential dip。 |

---

## 3. 我々の実験との突合（ファイル照合・敵対検証済）

> 4 reader agent が claim ごとに該当 EXP/memory を**実ファイル読み込み**で照合し、CONFLICT/NOVEL は別 agent が再照合（全て CONFIRMED）。

### 3.1 CORROBORATES（強い一致 — 独立収束）

| スレッドの主張 | 我々の実測（exact） | 出典 |
|---|---|---|
| TVT = ANCC − Z + b_well（面 99% 線形） | **TVT = EGFDL − Z + C_well を残差 std 0.0066ft で厳密証明**。6地層は平行（std 0.01ft）。dTVT=−dz（corr −0.971） | [exp116] |
| drift slope は field-OOF で学習不能（R²<0） | per-well 自由係数 a の近傍IDW **OOS R²=−0.05**、level offset は spatial **pure-nugget(NNcorr −0.008)**・GR不可視(corr 0.069) | [exp116][exp105][exp153] |
| GR は粗いのみ(16→10)、fine slope は pin 不能 | PF GR on/off=**18.56→90.37**（GRが72ft救出）だが standalone GRレジストレーション天井 **honest 12.8–13ft**、corr(GR shift, true level)=**+0.03≈0** | [exp095][gr-registration-ceiling] |
| cross-well 再構成は dip-rate×井間距離で失敗＝測量密度限界 | 面レジストレーション誤差は PS距離で成長(<100ft 0.77→>4000ft 14.35ft)。nugget √c0≈7.9ft、neural kriging 13.64 が UK 11.16 に勝てず＝irreducible | [exp104][exp106][exp029][exp110] |
| 2つの罠（CV→LB蜃気楼 + seed/refork変動） | PF honest 11.08 vs public LB 9.15（**Δ−1.93ft の favorable draw**）。発散は **14.5%の井が SSE の56.7%**、frac_seed_div で R² 0.06→0.43 | [pub-rebuild-lb7295][exp096][feedback-thin-tail] |
| oracle ladder: null 15.9 / per-well-line oracle ~6.6 | **null 15.91（exp001、公式CV一致）/ 線形oracle 6.70**（true level+true linear dip） | [exp001][exp154][exp087] |
| リーク撤回（public は draw であってリークでない） | override 除去版を提出 → LB 7.244≈7.295（**A/B でリーク否定済**、原因は PF/selector heavy-tail favorable draw） | [pub-rebuild-lb7295] |

### 3.2 我々が拡張（EXTENDS / WE_EXTEND_THEIRS）

- **「slope が学習不能」を分解**: dip slope b は**実は学習可能**（近傍drilling-azimuth投影で OOS R²=0.983）。だが**無価値**——井はベッドに沿って steer-out するため net drift≈0、かつ lever-arm（残差 b 誤差 × 最大6500ft）が増幅して raw 適用は persistence より悪化（a=−1,b=0→107.5 / b=neighbor-dip→28.6）。**genuinely unlearnable なのは a（自由係数）と level offset**。[exp116]
- **「within-field hold-out が欲しい open piece」＝我々は既に持っている**: 我々の harness 全体が within-field 型（typewell-group GroupKFold / per-well tail）。persistence pooled=15.9099 が公式 15.8 と一致して妥当性確認済。これで deployed stack **honest 8.15（LB 8.4）**、best blend **8.019（LB 8.160）** に到達——Georgy の field-OOF ~10 より遥かに下。**ただし逆の罠も実測**: cross-well 空間特徴は within-field CV で楽観化し test 周縁井で壊れる（[exp144] kitchen-sink CV 8.60→LB 11.673、+3.1ft 破滅）。[exp001][exp152][exp144]
- **bimodal hedge**: posterior-mean は pooled では **NO-GO**（in-loop postmean=45.65 vs baseline 11.31）。divergent 井は救う(−3.0)が healthy 757 井を壊す(+1.1)。さらに **bimodal率は「どの井が失敗するか」を予測できない**（Spearman −0.07）ので leak-free な gating ができない。Student-t robust kernel も thin-tail だが**LB には転移した（8.999、[exp149] t8 と同型）**。Georgy は worst-decile に限定し datum 誤差だけ報告するので我々の結果と矛盾せず——**難所は「どの井を hedge するか」の leak-free 選択**。[exp121][exp125][exp159][exp149]

### 3.3 ⚠️ CONFLICTS（我々の実測と正面衝突 — 要注意）

1. **heel較正で datum ~80% 回収（v2 訂正B）** ↔ 我々は **NO-GO**。
   - [exp131]①: own pre-PS GR で typewell offset 較正 → corr(Δ_known, Δ_eval)=**−0.115**、match RMSE 11.629→**12.652（+1.0 悪化）**、最適 shrink α*=0.02（≒何もしないのが最良）。[exp134]: pre-PS lateral registration は全設定で悪化。
   - **和解の鍵**: Georgy の 82% は「true shape に centring した datum-scan」＝**oracle 構成**（true shape を条件付け）で、我々の exp073 oracle（true TVT 既知で persistence+level → 4.89ft）に相当。**oracle なら一致するが、heel から legal に fit する経路は我々が実測して非転移**。「8% は較正のせい」は deploy 可能ケースでは楽観的すぎる。

2. **Tabish の "GR回転デノイズ" で 84%（v2 訂正B）** ↔ 我々は **GR センサー回転仮説を6独立テストで否定**（CONFIRMED）。
   - [exp091]: RPM 回転は Nyquist の 16–1200倍で**原理的に観測不能**（観測帯域に 0%）/ 残差ハンプは赤色雑音 surrogate で再現(obs/surr=1.03)＝地質 power-law misfit であって周期線でない / typewell(非回転) > horizontal(LWD回転) で残差ピーク（p=4e-16）＝**回転予測と逆**。除去すべき回転アーティファクトが存在しない。
   - **留保**: Tabish の実装そのものは未検証、exp091 T6（強可変ピッチ matched filter）は "inconclusive"。だがその残存ギャップにも抽出可能な構造はゼロ。**+2pp（84%）はフィルタ記憶 / 曖昧テール指標上の draw / oracle条件付きスキャンを一般 smoother が助けたもの**と読むのが妥当。

3. **「datum は易・shape が難」（v2 結論）** ↔ 我々は**難易度が逆**。
   - 我々: **datum/level offset こそ irreducible**（15.91 のうち level RMS 13.10、spatial pure-nugget、GR不可視）。shape/warp は tractable だが天井が低い（within floor 9.04、true level を与えても warp は 11.20 止まりで wander を救えない）。
   - deploy レベルでは**どちらが壁かで対立**。我々の実際のスコア改善は **level を geometry/近傍井から取る**経路（[exp070] geom 13.0、combined 10.41、stack+CNN で 8 台）。GR は ensemble の一部 / WHEN 検出に使うのみで、standalone datum driver にはしない。

4. **Tucker「per-well-only 単一モデルで pooled ~5ft」** ↔ **未検証の強い主張**（※「6.70 床で否定」は §4 訂正に伴い撤回）。
   - 我々の strictly per-well-only 最良（typewell GR PF）= **honest pooled 11.08**（[exp135]、persistence 15.9099 一致）。Georgy も per-well holdout で ~10ft、CNN+GBM でも届かず——**独立に我々の数字に収束**。我々の deployed 最良でも 8.0。だから pooled ~5 は**我々の到達点から大きな飛躍**。
   - **pooled vs per-well の罠**: 我々の PF **per-well median は 5.63**（p25=3.43、半数の井が <5.6ft）で Tucker の「5」とほぼ一致。pooled 11.08 との乖離は**worst 39井(5%)が SSE の51%**を持つテール。Georgy 自身が C07 で「pooled か per-well 平均か？30%違う」と突いた → Tucker は C08 で「pooled per-row」と回答。
   - **判定（訂正後）**: honest pooled ~5 を**情報床で否定することはできない**（6.70 は線形クラス床で、非線形形状を当てれば下回り得る、§4）。可能性は3つ——(a) 我々が捉えられていない**井内非線形 wiggle を legal に当てている**、(b) **per-well median を pooled と混同**、(c) **CV のリーク**（within-field 空間リーク等）。**OOF を見るまで決められない**。我々の per-well-only PF が 11 で頭打ちなのは事実だが、それは「不可能」の証明ではない。

### 3.4 NOVEL / 未照合（我々に直接対応なし）

- Georgy ladder の **9.07 と 3.00 の段**は我々に直接対応する値なし（我々の近傍段は deployed stack ~8.15 と dip-formula 12.15）。
- C00 の「dip-rate × 井間距離」という**neighbor-spacing 視点**の定式化（我々は PS距離 × typewell信頼度の anchor-distance 視点 [exp104]——同じ測量密度機序の別表現で互換）。

---

## 4. 5.6 は到達不能か？ → **6.70 は床ではない**（2026-07-01 訂正）

> ⚠️ **当初このセクションは「5.6 < 6.70(oracle床) ⟹ leak/draw」と書いたが、これは誤り**（ユーザ指摘で訂正）。

- **6.70 の正体**: [exp087] linfit ＝真TVT に対する **per-well 最良直線の残差**＝真TVT の**非線形成分の RMS**。分解 **TVT ≈ level(13.1) ⊕ MD線形傾き(6.1) ⊕ 非線形残差(6.70)**。
- これは **線形（≒z方向シフト persistence）モデルクラスの床**にすぎず、**情報理論的 oracle 床ではない**。実際の eval TVT は直線でない。
- ∴ **井内の非線形 wiggle を読む非線形予測器は 6.70 を下回り得る**（曲率が legal に回収可能なら）。むしろ 6.70 は無制約 oracle の**上界**に近い。**「5.6 < 6.70 ⟹ leak」は不成立**。
- Georgy 自身の表現「**reaches the wiggle, not just offset+slope**」＝直線で表せない非線形形状を当てている、ということで**整合的**。
- **本当の問い（未決）**: 井内の非線形形状（＝既知 Z を引いた後の地層面うねり）は legal に回収可能か？ 我々の [exp106]/[exp110] は cross-well 面再構成が大半 irreducible nugget と示す＝**「難しい」証拠だが「不可能」の証明ではなく、6.70 はその境界を与えない**。

→ 図 [fig_oracle_ladder.png](fig_oracle_ladder.png) 参照（6.70 は線形クラス床として図示）。
→ 検証アクション（我々の利益）: 上位陣の OOF が手に入れば、5.6 が **honest pooled per-row で本物か**を harness で測る。ただし「6.70 を割る＝leak」という判定基準は**撤回**。pooled で本物なら「井内非線形形状が legal 回収可能」という我々の未証明の問いに答えが出る、という意味で重要。

---

## 5. このスレッドから我々が取るべきもの

1. **方向性の確証**: per-well 誤差構造・GR 天井・CV→LB 蜃気楼・seed 変動は**独立チームが同じ結論**＝我々の地図は正しい。安心して thin-tail を public LB で判定しない方針を継続。
2. **罠の再確認**: 「better fork が seed band 内に収まる」＝我々の thin-tail 非転移（[exp132/133] ramp が honest 改善でも LB flat）と同じ。**final sub を public LB で選ばない**。
3. **やらない物の確認**: heel較正 datum 回収（[exp131/134] NO-GO）、GR回転デノイズ（[exp091] 否定）、bimodal posterior-mean の global 適用（[exp121] NO-GO）——スレッドの楽観に追随しない。
4. **追う価値のある唯一の糸**: **上位陣（Tucker 等）の OOF**。honest pooled で ~5 が本物なら、**井内非線形形状が legal に回収可能**（我々が困難と測ったが未証明の領域）か、**leak** のどちらか——**どちらでも極めて重要**。Georgy が「harness に掛ける」と公開招待しているので、OOF 共有が起きたら我々も即検証する。

---

## 6. 付録：生データの読み方

- [raw_table.txt](raw_table.txt) … OP **本文全文** + コメント**ツリー構造**（返信の親子は ├─ で可視化）。コメント本文は `...` で切れる。
- [comments_full.txt](comments_full.txt) … 全23コメントの**本文全文**（HTML除去・整形済）。C09/C17 は退会者で空。
- [raw.json](raw.json) … 機械可読。`topic` に本文は無い（OP本文は raw_table のみ）。
- 取得コマンドは [discussions/kaggle_api.md](../kaggle_api.md) 参照（`show`=table で本文、`--format json --page-size 200` でコメント全文の両取り）。
