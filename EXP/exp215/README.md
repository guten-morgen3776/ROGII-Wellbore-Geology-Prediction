# exp215 — fable1(U2Net アーキ改善案)の調査 + 知見ベースの潜在力アセスメント

fable に純GR WARP([[exp204]]/[[exp207]] の `WARP_U2Net` = SCA_U2Net_Reg + typewell
cross-attn + dTVT cumsum 積分)のアーキ改善を依頼した出力([fable1.md](fable1.md))を、**実コードと
過去 exp 知見に照らして**評価する。**学習は回さない**(採否の前段=優先順位付け)。

判定図: [`fable1_assessment.png`](fable1_assessment.png)

---

## 0. 大前提(この評価の軸)

WARP アームの **deploy 価値は standalone でなく PF との脱相関ブレンド**([[exp207]] PF×WARP −1.60、
[[exp213]] で warp が最脱相関 ρ0.46-0.51 の最大利得源)。standalone RMSE(現在 ~11.3)は PF(10.72)/
full-U2Net(10.18)に劣るが、それは問題でない。従って評価軸は 2 つ:

1. **収束/最適化を改善して standalone を下げられるか**。[[exp207]] で実証された唯一の大レバーは
   **epoch 数(undertraining 是正、40→100 で −1.84)**。「強いアームが脱相関を保つと blend が倍増」
   (exp207)ゆえ、同じ最適化系の改善は価値が高い。
2. **脱相関(PF との別クラス性)を壊さないか**。★重要な罠: **アームを "平滑化/頑健化" する施策
   (Huber・増分損失・robust集約)は、PF から誤差をズラしている deviation 自体を潰し、
   persistence/PF に寄せてしまう**恐れがある(standalone が同じでも blend 利得が減る)。

また [[exp214]]: WARP の 11.3 は **GR でなく sequence-CNN+cumsum アーキ由来**(同一入力の point-wise
HGB は 14.7〜16.0 で無力、GR importance≈0)。土台は **−Z 幾何 + persistence アンカー**、GR は収束時に
その上へ乗る弱い補正。→ **GR/cross-attn を強化する施策は "弱い方の寄与" を叩いており天井が低い。**

---

## 1. 現状のコードの事実確認(fable の前提の答え合わせ)

| fable の指摘 | 実コードの事実 |
|---|---|
| side出力に損失をかけているか? | **YES。既に deep supervision 済**。[warp_ds_loss](../exp204/warp_model.py#L76) = fuse + 6 side、全て重み1.0、cumsum 積分後の delta に masked RMSE |
| cumsum 後のみに損失か? | **YES**。増分(inc_fuse)への直接損失は無し |
| 正規化は? | **BatchNorm1d**([REBNCONV](../exp140/src/model.py#L19))。活性化は **ReLU** |
| cross-attn に位置エンコは? | **無し**。ただし tw_token に `(tgrid − last_tvt)`(相対TVT座標)、query 特徴に `z_rel/md_since/frac` があり位置情報は入力chとして部分的に既在 |
| kv を2回計算? | **train 版は1回**([warp_model.py:36](../exp204/warp_model.py#L36))。2回計算は deploy 推論版のみ=精度無関係の些末 |
| EMA | **既にテスト済([[exp207]]/[[exp210]])= 非レバー**(収束後 raw と wash〜僅か悪、LB でも順序保存) |
| データ拡張は? | random crop のみ(L_max=2560)。振幅scale/noise/ch-dropout は無し |
| スケジュール | CosineAnnealingLR、**warmup 無し**。AdamW wd=1e-4、grad clip 1.0 |

→ **fable の目玉①「deep supervision」と⑥「EMA」は既に決着済み**(前者は実装済、後者は非レバー確定)。
fable は現行コードを知らずに一般論を挙げているため、この2つは上乗せ余地ゼロ。

---

## 2. 施策別アセスメント(見込み順)

### 🟢 試す価値あり

**(1) BatchNorm1d → GroupNorm / LayerNorm** — 最も筋が良い。
- **具体的懸念が実在**: 学習は batch=8 の**可変長パディング**(collate で 0 埋め+mask)。だが REBNCONV の
  BN は mask を見ず **padding のゼロを込みで batch 統計を計算** → running_mean/var が汚染される。一方
  **推論(`predict_well`)は井を単体・全長・pad 無しで処理** = 学習時 BN 統計と推論時分布が
  ズレる(fable の「train/eval 統計差」がこの実装で現実に起きている)。GN/LN は per-sample なので
  batch 汚染と train/eval mismatch を消せる。
- 天井の注意: 律速は情報([[exp143]]「壁は信号」)なので RMSE 天井は破らない。だが**収束の質**は
  exp207 の実証済みレバーと同系統で、standalone を数十 cent 下げ blend を厚くする芽はある。低コスト。

**(2) GR 振幅/offset のデータ拡張** — 物理的に筋が通り、かつ脱相関安全。
- GR は**スケール不変な赤色雑音**([[exp090]])、hz↔tw の GR は TLS 傾き 1.0([[exp142]])。井ごとに
  絶対 GR レベル/ゲインは較正差で動く。**GR を学習時にランダムに振幅スケール/レベルシフトすれば、
  絶対レベルへの依存を断ち "GR shape で対応付け" を強制**でき、物理(scale-free)と整合。
- flat-TVT や幾何の deviation は壊さない拡張なので**脱相関を潰しにくい**。random crop に足すだけで安価。
- 注意: **ch-dropout は幾何ch(z_rel/dzdmd/md_since)を落とすと anchor 条件付けが壊れ有害**
  ([[exp214]]: 幾何=土台)。やるなら GR 系7chに限定。

### 🟡 中(条件付き・小幅テスト)

**(3) 増分にも損失(hybrid: cumsum + 増分)** — drift 機序に直撃するが両刃。
- README が明記する失敗機序「**長尺 cumsum drift で val 振動**」に対し、増分への局所損失は
  各点独立の勾配を与え累積 drift を抑える理屈([[exp154]]「誤差=経路積分 offset」とも整合)。
- ★両刃: 評価ゾーンは flat-TVT(真の増分 ≈0)ゆえ**増分損失は実質 flatness/persistence ペナルティ**。
  drift は減るが、**PF から誤差をズラしている deviation まで潰し脱相関を減らす**恐れ(§0 の罠)。
  weight を小さく(例 0.1〜0.3)して A/B、blend 利得まで見て採否。

**(4) 容量 mid_ch 16→32** — 純GR は容量感度があるが epoch で大半回収済。
- [[exp206]]: 純GR WARP は最深 pool が実仕事(feature-rich と逆)= 容量感度はある。だが
  [[exp207]] の大レバーは epoch で、undertraining 是正で headroom の大半は回収済みの公算。
- [[exp144]] の「容量 CV 利得が LB 非転移(破滅井)」は **cross-well 特徴の過学習**が機序で、純GR WARP は
  cross-well 特徴を持たないため**その破滅機序は非該当=比較的安全**。mid_ch32 の小幅テストは可。過学習は要監視。

**(5) warmup / ReLU→GELU・SiLU** — ほぼ無料だが決定打でない。積み上げ程度。100ep 収束土台で微差測定。

**(6) cross-attn 強化(位置エンコ / FiLM 多段注入)** — GR マッチ天井に衝突。
- typewell への GR registration は**点測位の天井 ~13**([[exp073]])、GR 非一意の物理理由=scale-free
  ([[exp090]])。cross-attn は設計上「弱い ruler」([[exp204]])。強化しても GR-localization の壁に当たる。
- [[exp214]] の通り GR は**弱い方の寄与**。位置情報も入力chに部分的に既在。優先度低め。

### 🔴 低〜負(見送り推奨 or 逆効果懸念)

**(7) ボトルネック self-attention** — 誤差の正体と噛み合わない。
- 誤差の主成分は **per-well level offset = 空間 pure-nugget**([[exp029]]/[[exp153]])で、
  井内の大域 shape 不整合ではない。global attention は nugget offset を回収できない。

**(8) TTA / 多シード** — cumsum は **PS アンカー起点の方向構造**を持ち、系列 reversal は
アンカー意味を壊すので不可。多シードは 5-fold ens 済みでコスト増の薄利([[exp181]]「seed 増 no gain」)。

**(9) Huber 損失** — metric 逆行。
- pooled RMSE は**テール(worst 井)が SSE を支配**([[exp135]]/[[exp171]])。外れ値を down-weight する
  Huber は、まさに効くべき井の重みを下げる。robust kernel は履歴的に NO-GO
  ([[exp159]] Student-t は thin-tail、[[exp200]] robust 集約は両刃)。

**(10) 双方向 cumsum / 複数アンカー** — 過少決定を悪化。
- **既知アンカーは PS 点(last_tvt)ただ1つ**。遠端に真値アンカーは無い(評価ゾーンは全て未知)。
  逆方向積分は自由端を持ち込み過少決定を増やす([[exp151]])。前方 cumsum(flat-TVT パラメータ化)が
  正しい条件付け([[exp123]]: pos 追従は flat-TVT に大敗)。

### ⚪ 決着済み(上乗せ余地なし)

- **deep supervision(side損失)**: 既に `warp_ds_loss` で実装済。fable の①は現状追認。
- **EMA**: [[exp207]]/[[exp210]] で非レバー確定(LB でも順序保存)。fable の⑥ EMA は棄却済。
- **kv 2回→1回**: train 版は既に1回。deploy の些末な速度最適化のみ。

---

## 3. 結論と推奨する進め方

1. **fable の推す順(①deep-sup→②GN→③EMA…)は現状と半分ズレている**: ①と③(EMA)は既に決着済みで
   上乗せ無し。**生きている目玉は② BN→GN だけ**。
2. **知見ベースの優先順**: **(A) BN→GN/LN → (B) GR 振幅/offset 拡張** の2本が本命(どちらも
   低コスト・脱相関安全・実証済みレバー=最適化/収束の系統)。次点は **(C) 増分損失 hybrid(小weight)**
   と **(D) mid_ch32** を小幅 A/B。cross-attn 強化・self-attn・Huber・双方向 cumsum は見送り/後回し。
3. **判定は必ず 100ep 収束土台**([[exp207]]: 40ep 土台の Δ は undertraining ノイズに埋もれる)、
   **773 フル honest OOF**([[base-is-exp117-not-dist-top4]] の鉄則と同様、部分集合で採否しない)、
   かつ **standalone RMSE だけでなく PF×WARP blend 利得**まで見る(アームの価値はそこ)。
4. これは調査のみ。実際に回すなら別 exp を切る(exp215 内で完結させず、施策ごとにフォルダを立てる)。

---

## 4. fable2(再提案)の検証 — [feable2.md](feable2.md)

§1-3 の検証(誤差=per-well nugget offset / metric=worst井支配 pooled RMSE / 効き先=blend)を
fable に返した所、案を練り直してきた([feable2.md](feable2.md))。判定図: [`fable2_assessment.png`](fable2_assessment.png)。
今回は**実コードを2点あらためて検証**した結果、fable の目玉2つ((3)損失・(7)アンカー)が
**実装上の事実として裏付けられ**、逆に(4)は**我々が既により良く実装済み**と判明した。

### ★実コード検証(2点)

**検証① 損失は per-batch でプールされた RMSE**([warp_ds_loss](../exp204/warp_model.py#L76)/[masked_rmse](../exp204/warp_model.py#L69)):
`(((pred−tgt)²)·valid).sum()/n` を**batch 全8井まとめて1つ sqrt**(n=batch 総有効点)。
→ 残差 r_i の勾配 = r_i/(n·RMSE_batch)。**同じ大きさの残差でも、それが属する batch の RMSE が大きいほど
勾配が 1/RMSE で縮む**。worst 井を含む高誤差 batch の勾配が系統的に過小 → **pooled SSE(=metric の中身)と
勾配の向きがズレる**。**fable (3) の指摘は実コードで正しい**。

**検証② L_max=2560 だが実際は 97.9%の井が crop され、実PSアンカーはほぼ使われない**:
`n_eval` 中央値=**4840**(min407/max10052/97.9%が>2560)。[__getitem__](../exp204/train_warp.py#L48) は
nh>2560 で `s=randint(0, nh−2560)` の窓を切り、`anchor = last if s==0 else true[s−1]`。中央井で P(s=0)≈1/2281≈**0.04%**
→ **学習のほぼ全ての crop が「真値の擬似アンカー true[s−1] から ≤2560 点の短距離外挿」**。一方
推論(`predict_well`)は**実PS(last_tvt)から全 ~4840+ 点を一気に外挿**。しかも crop 特徴 `md_since/frac` は
**実PS基準で precompute** されているのに target は擬似アンカー基準 = 幾何ch と cumsum target の**基準不一致**も伴う。
→ **train=易(短距離・良アンカー)/ infer=難(長距離・実PSのみ)の乖離が 98%の井で発生**。README が
WARP の失敗機序に挙げる「**長尺 cumsum drift による val 振動**」の一因はここにある可能性が高い。
docstring の「ERF~150点なので L_max=2560 で情報損失なし」は **conv の局所受容野には正しいが、
cumsum drift は系列長に依存する大域現象**なのでこの正当化は drift には効かない。→ **fable (7) は
"少数の長井の話" でなく 98%の井に効く本質的な train/infer 不一致**(§2 での私の「second-order」評価を上方修正)。

### 施策別(fable2)

| # | 施策 | 判定 | 知見・検証根拠 |
|---|---|---|---|
| **(3)** | 損失 masked RMSE→**MSE 化** | 🟢**最有力(新規・ほぼ無料)** | 検証①で per-batch sqrt を確認。MSE(sum/n, sqrt無)化で勾配が pooled SSE と整合。過去に未検証。★注意: 損失スケールが ~RMSE(11)→~MSE(130)で 10倍超 → **LR を相応に下げる**か正規化(clip 1.0 は既存)。CVaR/worst-k は fable も保留=正しい([[exp105]]/[[exp153]] nugget は情報的に予測不能で worst 井を頑張っても報われない) |
| **(1前)** | **Precise BN 診断** | 🟢**優秀な安診断** | 再学習ゼロで BN running統計を pad無・全長・井単体 forward で取り直し、padding 汚染が効くか切り分け。数cent 動けば GN 期待大/動かねば GN 優先度下げ。方法論として妥当(推論は batch=1・BN eval で running統計使用ゆえ整合) |
| **(7)** | **アンカー距離の拡張** | 🟢**上方修正(98%井の問題)** | 検証②の通り train/infer 乖離が実在。L_max 引上げ(全長に近づける)or 実PSアンカーから遠窓を教師する等で、学習の「アンカーからの距離」分布を推論(~4840+)に寄せる。arm の既知失敗(drift)に直撃。ERF~150([[exp146]])ゆえ長距離は precompute ch が運ぶ=その ch の train/infer 分布一致が肝 |
| **(2)** | GR 振幅/offset 拡張 | 🟢(§2(B)再掲) | 物理整合・脱相関安全。★実装の要点: 7ch は生GRの導関数/移動統計([hgr,d1,d2,env,sm5,sm15,lstd](../exp207/deploy_warp.py#L233))なので**7ch へ一律 affine は物理的に誤り**(offset は diff/std ch を動かさない)。**生GR を拡張→7ch を再計算**が正。gain は log-uniform ×[0.7,1.4]、typewell 側独立変換で hz/tw ゲイン不一致を模擬=exp142(TLS1.0)的には稀だが shape 強制に無害〜有益 |
| **(1)** | BN→GN 本移行 | 🟢/🟡(診断陽性なら) | G は out64→8〜16/mid16→4、mid 細で G 過大注意は妥当。BN→GN で最適 LR 変化=[[exp145]]「LR 非レバー」は BN 前提の話ゆえ GN で再確認要。length bucketing/mask 乗算(pad 量削減)は正規化独立で有効・安価 |
| **(5)** | blend-aware FT / NCL | 🟡**新規・後回し** | 脱相関(我々の価値源)を明示最適化=筋は通る。過去未検証。但し standalone 悪化と引換え、PF OOF 残差との負相関ペナルティは leak 注意(PF は OOF 使用)。thin-tail リスク([[exp124]])。blend 利得まで測る評価系(exp207/[[exp213]] harness)がある前提で weight 小・最後に |
| **(6)** | 重み付き増分損失 | 🟡 §2(3)の改良 | \|真増分\|重みで flat 区間を無効化し bend の drift だけ叩く=素の増分損失より両刃度は下がる良改良。★但し増分大の点=**断層ステップ**([[data-tvt-contains-fault-steps]] 24%井)は GR から予測不能な地質 offset ゆえ、そこを重く当てに行くと逆に苦しい可能性。要 inference 長で評価 |
| **(4)** | 信頼度ヘッド→適応 blend | 🟣**機序は真だが本線で実装済=冗長** | ★重要: これは我々が最も探索した領域。**smooth な per-well blend 重み回帰は NO-GO**([[exp194]] 学習不能 nugget/[[exp128]] 選択が壁/[[exp124]] joint gate は CV8.06→LB8.831 REFUTED thin-tail)。**効く形は discrete な崩壊井 rescue ゲート**で、それは既に**blend 層で、しかも WARP 内蔵より強い信号(アーム不一致 AUC0.98 [[exp168]] / 崩壊検出 AUC0.754 [[exp211]])で実装済**([[exp211]] LB8.271/[[exp213]])。WARP 内部の信頼度(cross-attn エントロピー等)は [[exp164]](z_span/n_eval は AUC≈0.5 不可信)/[[exp125]](内部 confidence 弱較正)から**弱い代理**で、アーム不一致に劣り冗長。fable の「情報天井を破る唯一の経路」は**過大評価**=天井を迂回する唯一の経路という認識は正しいが、その経路は既に本線で開通済み。相関を先に見るだけ、は安いので否定しないが結論は概ね見えている |

### fable2 の優先順への評価

fable の優先順(3→1前→2→1本→4→6→5)は**(4)を上位に置く点だけ知見と乖離**((4)は本線で実装済=WARP に足すのは冗長)。それ以外は妥当。**知見+検証を踏まえた推奨順**:

1. **(3) 損失 MSE 化**(1行+LR調整、metric 整合、新規、ほぼ無料)
2. **(1前) Precise BN 診断**(再学習ゼロで GN 仮説を判定)
3. **(7) アンカー距離の是正**(98%井の train/infer 乖離=arm 既知 drift 失敗に直撃、最も"効く先が明確")
4. **(2) GR 拡張**(生GRから再計算で実装)/ 診断陽性なら **(1) BN→GN**
5. (5) NCL・(6) 重み付き増分は blend 評価系で後追い
6. **(4) はスキップ推奨**(冗長)。ただし「cross-attn エントロピー ⟂ 井別誤差」の相関を見るだけの安い確認は可

いずれも **100ep 収束×773 フル honest×PF×WARP blend 利得**で判定(§3)。実行は施策ごと別 exp。

## ファイル
- [fable1.md](fable1.md) / [feable2.md](feable2.md) … fable の元出力(改善案・再提案)
- [make_fig.py](make_fig.py) → [fable1_assessment.png](fable1_assessment.png) … fable1 潜在力アセスメント図
- [make_fig2.py](make_fig2.py) → [fable2_assessment.png](fable2_assessment.png) … fable2 潜在力アセスメント図(実コード検証込み)
