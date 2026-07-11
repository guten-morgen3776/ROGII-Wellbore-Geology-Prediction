# Writeup調査③: 「SEGN — Autoregressive Cost-Map View of TVT」照合調査報告

> **対象writeup**: [segn_cost_map_tvt.md](segn_cost_map_tvt.md)（2026-07-07, Vishal Kishore @kishorevishal, 報告 public LB 6.1）／要約は [summary_segn_cost_map_tvt_ja.md](summary_segn_cost_map_tvt_ja.md)。
> **手法**: SEGN の9施策・6データ知見を、我々の exp001〜exp218 の中核結論と機序レベルで突き合わせ、NEW / CONTRADICTED(割引) / REFINED / CONFIRMED に分類。
> **自己検証済み**: 引用 EXP(exp127/128/142/153/208 等)は all_exps.md/MEMORY.md で実在・数値を確認。`public 6.1` は我々の docs/cv_lb_scores.md に無い(我々の実 LB 最良は exp213 の **7.348**、public 最良推定 exp179 ~7.02)= **我々の環境では未到達領域**だが作成者は別環境なので実測は否定しない。
>
> **⚠️ 前提**: この writeup は**第三者(競合)の独立成果**。作成者は我々の実験を知らず、我々も彼らの環境を知らない。本報告は「添削」でなく、**我々(読み手)が彼らの主張から何を学び、どれを信用し、どれを割り引くか**の競合インテリジェンス。物理/統計の一般論に基づく指摘と、我々の独立実測との相対比較を区別して読むこと。

---

## 総括

SEGN は**別参加者(@kishorevishal)が独立到達した成果**でありながら、我々の EXP 群の中核結論と**驚くほど高い機序整合性**を持つ。特に「**誤差=shape でなく井別 level/gain**」(exp002/116/029/106)、「**その gain は test 時特徴から回帰不能=情報律速**」(exp100/105/153/196/197/208, 彼らの r=−0.107 は我々 exp208 の corr−0.11 とほぼ一致)、「**選択(selection)が壁: oracle-K は強いが selector は転移しない=representable not selectable**」(exp127/128/199)、「**脱相関メンバーがブレンドを動かす**」(exp178/201/211/213)は、我々が複数 EXP で独立に到達した結論と一致 = **我々の方向性の外部独立再現**。

一方で**額面通りに取るべきでない点が3系統**。第一に、彼らの中核設計「**cost-map + mean デコード**」は我々が **PF(exp011/160/180)+ 尤度加重 + 事後平均**で既に踏破しており、そこから見ると SEGN の 5.8/6.1 は「新機構の勝利」でなく **PF/尤度族の既知の枠内**にある可能性が高い(mean デコード=尤度加重平均=我々の pf_ens/likpf)。第二に、彼らの「**prefix-fit slope 0.735 → 1.36× under-scaling**」の一部は、mean デコード固有の収縮であり、我々の exp089(shrink を弱めても改善せず=壁は信号)と併せると「gain 補正で埋まる」保証は薄い。第三に、彼らの「**CV より public を信じる**」方針は、我々の user が exp185 以降**明示的に LB特化を終了し本線を private-robust な 773 CV に置いた**方針と**真逆**であり、public 6.1 は honest CV と対で見れば favorable-draw の色が濃い(彼らの sp45/fleongg ブレンド=公開成果物依存の LB 最適化)。

最重要の**新規レバー候補**は「**AR chunked(5.8)vs full-sequence DP/Viterbi(8.0)の直接 A/B**」と「**K仮説アンカーを再帰的に持ち越す**」枠組みの2点。我々は WARP を AR で持つ(exp204/207)が、DP/warp との clean A/B は未実施で、SEGN の 8.0 は我々の「full-sequence アライン系は scale 不定で不利」(exp154)の**別手法での初の定量ダメ押し**。逆に、彼らが「有望・保留」とする K仮説 selector について、我々は既に exp127/128 で「後から選ぶは参照精度で頭打ち(oracle 7.80 でも blend を −0.26 のみ)」と測っており、さらに崩壊検出の gate を **cross-method arm 不一致(exp168 AUC 0.98, 実 LB 転移済)** で持つ = **我々が一歩先を握る領域**。

---

## 新しい発見(我々のEXPに無い/取り込み候補)

### 1. AR chunked(5.8)vs full-sequence DP/Viterbi(8.0)の直接 A/B(value=high)

- **何が新規か**: 我々は「full-sequence アライン系は井別 scale が不定で外挿破綻」を exp154(問題=経路積分外挿)・exp029(井別 nugget)・exp123(target=pos 化は flat-TVT に大敗)で**論として**確立したが、「同一 trunk で DP/Viterbi デコード vs chunked AR デコード」の**clean A/B(8.0 vs 5.8)は未実施**。SEGN のこの 2.2ft 差は、我々の主張の**別手法による初の定量ダメ押し**。
- **繋がる EXP**: exp204/207(純GR WARP=dTVT 積分 NN、AR デコード)。我々の WARP は既に AR だが、DP との対照は持たない。SEGN の「**方向相関 0.93–0.97 は強いが倍率 1.05–6.55× が不定**」は、exp154 の「誤差=PS からの経路積分(井別 nugget)」・exp153「井別 offset は空間 pure-nugget & GR 不可視で式回収不能」と**機序完全一致**。倍率不定 = 我々の言う井別 gain/nugget が読めないこと。
- **取り込み方**: 我々の WARP(exp207)や PF デコードで、DP/Viterbi 系を**アンチパターンとして明示**でき、AR 継続を補強。ただし SEGN の 5.8 自体は彼ら環境値なので数値移植でなく設計論として使う。

### 2. K仮説アンカーの再帰的持ち越し(value=medium)

- **何が新規か**: 我々の exp127/128 は「**1本の PF 経路群を後から独立予測器で選ぶ**」(post-hoc selection)。SEGN の施策5 は「**K 個のアンカーを再帰の各ステップで持ち越し、局所ヘッジする**」= 選択を最後でなく各深度で行う点が異なる。oracle K選択が **true 単一アンカー(4.13)すら上回る(3.84)** という「複数候補が局所ヘッジで単一真値を超える」現象は我々未測。
- **繋がる EXP**: exp128(best-of-K oracle 7.80 が blend 8.06 を −0.26 のみ)、exp199(lik 加重 ens の winner-take-all seed 選択が真因、34.8→2.9 救済可)、exp163/164(selector 分解)。
- **留保**: SEGN 自身が「selector 学習ノイズが実推論アンカー誤差と不一致で**未出荷**」と明記 = 我々の exp128「representable not selectable」の壁を彼らも同じ位置で踏んでいる。**機序は新規だが配備価値は我々の結論(選択が壁)を追認**。取り込むなら「各ステップヘッジ」を PF の粒子多様性維持(exp172 init_spread=2)側に読み替える形。

### 3. previous_delta の train/eval skew という再帰特徴バグ(value=medium, 実装知見)

- **何が新規か**: AR デコードで「学習時に見た再帰特徴 ≠ 推論時に生成される再帰特徴」という skew が**誤アンカー→誤特徴→漂流のループ**を作る、という具体的な実装 pitfall。我々の PF/WARP は再帰特徴の train/eval 整合を明示検証していない。
- **繋がる EXP**: exp129(TCN RevIN リーク=公開 CV が正解統計で楽観)、exp151(発散=過少決定+momentum 漂流)。RevIN リークと同型の「train/eval で統計が変わる」罠。
- **取り込み方**: 我々の WARP(exp207)や AR 系アームを追加する際、再帰入力特徴の train↔eval 分布一致を**チェックリスト化**する価値。

### 4. その他の NEW 定量(補強候補)

- oracle affine 補正 6.24→**2.44** / bias-only 6.24→**8.31**(難井 tail)= 誤差が乗法 gain である直接対比。我々は exp196/197 で UK 収縮/κ を測るが、この「同一 tail cohort で affine vs bias」の対は未持ち。
- CRPS の fusion 重み崩壊定量(costmix 37→71%、MLP 21.4→5.2%)。
- deployed 0.60 cutoff vs oracle 0.90 cutoff の感度(7.01–13.57 → 2.67–4.70)= アンカー位置の価値。

---

## 額面通り信じるべきでない/我々の実測と食い違う主張(CONTRADICTED・割引)

> 第三者 writeup なので「訂正」でなく、**我々がどれを信用しどれを割り引くか**の判断材料。★1 は統計一般論、★2–★4 は我々の環境/経験に基づく相対比較。

### ★1. prefix-fit slope 0.735 →「1.36× under-scaling が必要」は mean デコード固有の収縮で、gain 補正で埋まる保証は薄い(value=high)

| 量 | SEGN 主張 | 我々の照合 |
|---|---|---|
| slope(予測 vs 真 offset) 0.735 | 実配線の系統的 under-scaling、~1.36× 補正必要 | mean 事後デコード=Σp·z は**構造的に中心へ収縮**(SEGN 自身 §3 で「mean は mode より収縮小」と認める)。slope<1 の一部はこの読み出し収縮 |
| gain 補正 z=anchor+g·Δ̂+b | 出荷(anchor-shift head 9.35→8.87) | 我々 exp089(shrink not the cap): CNN の収縮を弱めても改善せず、**壁は shrink でなく信号/過少決定**。「振幅を 1.36× 戻せば埋まる」は我々の環境では成り立たなかった |

- **なぜ効く指摘か**: SEGN の gain 補正は **oracle gain では 6.24→2.44 と劇的だが、実 gain は r=−0.107 で見えない**と彼ら自身が結論。つまり「slope 0.735」を deployable に 1.36× へ戻す術は**彼らにも無い**。よって「under-scaling」は診断としては正しいが、**レバーではない**(我々 exp153/100/105/196/197 と同結論)。
- **我々の扱い**: WARP/CNN の振幅収縮を「gain 補正で戻せる」と誤解しない。振幅は信号が許す範囲までしか回復せず(exp089/207)、残りは井別 nugget = irreducible。

### ★2. cost-map + mean デコードは「新機構」でなく PF/尤度族の既知枠内(value=medium)

- SEGN の中核(候補 z 上の cost `C_t(z)` → `p=softmax(−C)` → 事後平均)は、我々の **PF(粒子=候補 z、weight=尤度)+ 尤度加重平均**と**数学的に同型**。exp143(likpf が強特徴)・exp099(pf_ens)・exp201(decorrelated PF blend)で我々が踏破済の枠組み。
- **含意**: SEGN の standalone ~6.1(ブレンド)/trunk ~6.7 を「cost-map 化の勝利」と読むのは誤り。むしろ**評価点(evidence)の質と外部脱相関ブレンド**が効いており、我々の exp201/211/213(decorr blend)と同じレバー。彼らの mean デコードの利得(15.17→11.36)は「mode の脆さを避けた」だけで、我々が PF で最初から尤度加重平均を採る理由と同じ。
- **割り引き方**: SEGN の機構的新規性は低い。学ぶべきは**チャネル多様性(bilinear + cosine)と学習 soft gate**の部分(下記 REFINED 参照)。

### ★3. 「CV より public を信じる」方針は我々の現行方針(本線 773 CV)と真逆(value=high, 方針差)

- SEGN §13.5「CV↑ public↓ = 過学習 → public を信じる」は、我々の user が **exp185 以降 LB特化を明示終了し、本線を private-robust な 773 CV に置いた**方針と正面から食い違う。
- **なぜ食い違うか**: 我々は exp175 で **public は 2軸ノイズ(軸1 PF favorable sampling / 軸2 UK spatial shift)**と分解済で、public slice(24%=約52井)は**標本ノイズが大きく private 非転移しやすい**(exp124/132/133/149 が thin-tail で LB 改善せずを実証)。SEGN の public 6.1 は honest CV と対で見れば **favorable-draw の色**(彼らの sp45/fleongg=公開成果物ブレンドで public 最適化)。
- **我々の扱い**: SEGN の「public を信じる」を**そのまま採らない**。ただし standalone UK 族は public 罰が実在(exp195/197)するので、**arm 種別で使い分ける**我々の運用(batch 系は anchored-corr、UK 族は LB で判定)は既に確立済。SEGN の教訓は「両軸で検証」までは同意、「public を優先」は我々の private 志向とは相容れない。

### ★4. public 6.1 / trunk 6.7 は我々環境で未到達 = favorable-draw の可能性込みで読む(value=medium)

- 我々の実 LB 最良は exp213 **7.348**(team 最良)、public 最良推定 exp179 ~7.02。SEGN の 6.1 は**別環境の実測で否定不能**だが、①公開成果物 sp45/fleongg のブレンド依存、②CV と対の LB−CV ギャップが不明、の 2 点で「額面通りの新規到達」とは扱わない。前 writeup(tail, public 6.955)と同じく **honest CV と併記されない public 単独値は割り引く**(exp210 の教訓: honest CV は arm 比較には有効だが checkpoint/選択規則の ranker には不適 → 逆に public 単独も選択規則の証拠にならない)。

---

## 補強できる点(REFINED)

### 1. 「チャネル 2/5 が localize、bilinear + cosine が強い」→ 我々 likpf の内訳(exp143)
SEGN の「bilinear(TCN×typewell)と multi-head cosine が鋭い谷、他は diffuse」は、我々 exp143「likpf(128-seed lik-PF)が U2Net>HGB の正体」と整合。likpf = cosine/NCC マッチ族の 1 実装。**取り込み**: 我々の HGB/U2Net 特徴に **bilinear TCN×typewell 相互作用 ch** を明示追加する余地(現状 likpf は cosine 側のみ)。ただし exp144(全特徴 kitchen-sink U2Net は LB 失敗)の教訓で、追加 ch は cross-well 汎化を必ず LB で検証。

### 2. 「GR NCC top-1 12.4%」→ 我々 exp159/tail writeup と三者一致
SEGN の GR–typewell NCC top-1 **12.4%(15×random)**・top-5 チャンス・方向符号 54.6% は、我々 exp159(NCC 窓 rank-of-truth 0.506=ランダム)・exp073(GR マッチ天井)・exp122(dGR 谷は非一意、oracle でも 3.5ft 外す)と一致し、さらに**前 writeup(tail, toe NCC top-1 も 12.4%)と三者独立で同値**。= GR 自己相似性の情報床が複数チームで再現された強い確証。exp090(GR=スケール不変赤色雑音)がその物理理由。

### 3. 「学習 soft routing がハード if/else に勝つ(5.71→5.13)」→ exp168/191/194 で機序精緻化
SEGN の「連続 trust gate > ハードルール」は我々 exp168(per-well blend gate=崩壊井 rescue)・exp191(multigate GATE1 が base 破る)・exp194(per-well blend は global 壁割れずだが gate rescue が唯一の実利)と一致。**我々の優位**: SEGN の gate 入力は「谷の鋭さ/matcher 確信/距離/局所品質」だが、我々 exp168 は **arm 間不一致(AUC 0.98, leak-free 崩壊予測)** をゲート信号にしており、SEGN 自身が §16 で「level/gain drift は谷の鋭さに不可視」と認める弱点を我々は**別手法 arm 不一致で補える**。→ SEGN gate に **cross-arm 不一致 ch** を足すのが自然な上積み。

### 4. 「DP デコードは flat より約6ft 悪い」→ exp127/128/159 の選択の壁
SEGN の DP 却下(自己相似ハードコミット、flat アンカーより 6ft 悪)は、我々 exp128(oracle 天井 7.80 でも実選択器 9.5–11)・exp127(真経路を残すは可能 best-of-16=13.8 だが選択の価値関数がボトルネック)・exp159(多角照合 NO-GO)と機序一致。SEGN の mean デコード採用=**ハード選択を避けて分布平均でヘッジ**は、我々の「winner-take-all seed 選択が真因」(exp199/200)への処方箋と同じ方向。

---

## 裏が取れた点(CONFIRMED、要約)

| SEGN の主張 | 我々の独立到達 EXP | 一致度 |
|---|---|---|
| 誤差 = shape でなく井別 level/gain(谷が 27–35ft シフト) | exp002(誤差正体=level offset std12.7)/exp116(TVT=EGFDL−Z+C, 誤差は切片 b)/exp029(nugget=井固有 offset)/exp106(面レジ誤差 6–8ft) | ★★★ |
| 必要 gain は test 時特徴から見えない(r=−0.107) | exp208(leak-free 推定 corr−0.11 反相関)/exp153(井別 offset は空間 pure-nugget & GR 不可視で式回収不能)/exp100(dip 補正 OOF R² 負, 学習不能)/exp105(offset 符号予測不能) | ★★★(r 値まで一致) |
| 選択が壁: oracle-K 強いが selector 非転移 | exp128(oracle 7.80 が blend −0.26 のみ, 後から選ぶ NO-GO)/exp127(選択の価値関数がボトルネック)/exp199(winner-take-all seed 選択が真因) | ★★★ |
| GR マッチは自己相似で偽マッチ多発、ハード DP 失敗 | exp073/exp122/exp159/exp090(スケール不変赤色雑音) | ★★★ |
| full-sequence アラインは井別 scale 不定で不利、AR が実配備と一致 | exp154(経路積分外挿)/exp029(nugget)/exp123(pos 化は flat-TVT に大敗=flat が正しいパラメータ化) | ★★★ |
| 面回帰(XGB)単独は log マッチ証拠を捨て ~12 | exp141(U2Net>HGB は per-well offset)/exp143(likpf)/exp195/196(UK vs 面)/exp202(exp195 特徴を HGB へ) | ★★ |
| 脱相関メンバーがブレンドを動かす(SEGN が唯一の脱相関) | exp178/exp201(decorr PF blend LB−0.325)/exp211(decorr を Blend C に注入 LB8.271)/exp213(WARP 脱相関アーム team 最良7.348) | ★★★ |
| 学習 soft routing > ハード if/else | exp168/exp191/exp194 | ★★ |
| mode デコードは脆い、平均でヘッジ | exp199/exp200(winner-take-all seed 選択が真因)/exp121(二峰平均) | ★★ |
| CRPS 的な分布損失の副作用 | exp216(MSE 損失化 NO-GO: 機序は正しいが net 負) — 損失関数いじりが fusion/blend を壊す同型 | ★ |

---

## 同じ問いに我々が持つ、彼らに無い結果(我々の差別化点)

1. **崩壊検出ゲートの信号源**: SEGN gate は谷の鋭さ/距離(level drift に不可視と自認)。我々 exp168 は **cross-method arm 不一致(AUC 0.98)** で level drift を含む崩壊を検出し、**実 LB 8.929→8.901 に転移済**。SEGN の弱点を我々は既に別信号で埋めている。
2. **honest CV の適用範囲**: exp210 で「honest CV は arm/特徴比較には有効だが checkpoint 選択規則(early-stop/EMA/best-over-N)の ranker には不適(LB anti-transfer)」を実証。SEGN の「public を信じる」判断も、この「選択規則は CV でも public 単独でも危険、両軸+機序で」の一般則の一事例として整理できる。
3. **public の 2軸分解(exp175)**: SEGN の「CV↑ public↓」現象を、我々は軸1(PF favorable sampling, private 縮む)/軸2(UK spatial shift, public 罠)に機序分解済。SEGN は現象を観測するのみ。
4. **実 deployed ブレンドの team 最良 7.348(exp213)**: SEGN の 6.1 は公開成果物依存だが、我々は自前アーム(PF exp211 + WARP exp207 + HGB exp202)で 7.348 を honest CV 対で確定。private-robust 志向で構築。
5. **K仮説選択の壁の定量**: SEGN が「保留」の K selector を、我々は exp127/128 で「oracle 天井 7.80 でも blend を −0.26 のみ」と天井まで測り切っている。

---

## user の戦略への含意 — この writeup をどう使うか

- **採る**: ①AR chunked vs full-sequence DP の対照を、我々の WARP(exp207)や PF デコードの設計論として明文化(DP/Viterbi はアンチパターン)。②fusion gate に **bilinear TCN×typewell 相互作用 ch** を追加検討(exp143 likpf は cosine 側のみ)。ただし exp144 の教訓で追加 ch は必ず LB 検証。③gate 信号に我々の cross-arm 不一致(exp168)を SEGN 流の連続 trust と組み合わせる。
- **採らない**: ①「1.36× under-scaling を gain 補正で戻す」(exp089/153: 振幅は信号床までしか戻らず, gain は不可視)。②「public を CV より信じる」(user は exp185 で本線 773 CV に確定, public は 2軸ノイズ)。③cost-map 化そのものを新機構と見なす(PF/尤度族の既知枠 = exp143/201)。
- **確証として使う**: SEGN は「誤差=井別 level/gain」「gain は test 特徴不可視(情報律速)」「選択が壁」「脱相関ブレンドがレバー」という我々の 4 中核結論を、**別の設計(cost-map/AR/学習 gate)から独立再現**した。前 writeup(tail, anchors)に続く**3件目の独立再現**であり、我々の方向性(井別形状/脱相関アーム/leak-free 崩壊検出)が正しいことの外部確証。
