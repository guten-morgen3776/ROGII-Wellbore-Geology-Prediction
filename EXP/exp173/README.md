# exp173: PF の再定式化 ―― 局所逐次 `p(s_t|s_{t-1})` → 大域条件付け（filtering→smoothing）

- **status**: 🔴 **Plan A 実行済 → NO-GO**（773 honest CV, §9）。設計・理論は §0-8、実測結果は §9。
- **出典**: Kaggle discussion [700424 "Share an UI visualizer" C5](../../discussions/PF/threads/700424_share_an_ui_visualizer.md)（hengck23, 2026-06-03, v5）。抽出は [discussions/PF/](../../discussions/PF/README.md) §2-C。
- **base エンジン**: [[exp160]] 高速 PF（`pf_numba`, grid=True, honest CV 10.7248 / LB 8.929）。改造はこの上に載せる。
- **関連**: [[exp151]][[exp171]]（誤差累積＝運動漂流の実測）/ [[exp126]][[exp127]]（早すぎる枝刈り）/ [[exp155]]（batch平滑化＝本案の一実装）/ [[exp158]]（雲拡張は破滅）/ [[exp149]]（KDE提案PF）。

---

## 0. 一行サマリ / 狙い

> **標準PF は「因果・一次マルコフ・前向き」フィルタで誤差を単調累積する**。hengck23 の提案は
> **`p(s_t|s_{t-1})`（1つ前のサンプル状態だけ）→ `p(s_t | s_{t-1}までの分布)`（belief全体）→ `p(s_t | s_t を除く分布)`（過去＋未来の全体, ＝平滑化/双方向/拡散）** へと条件付けを広げること。
> 状態空間モデルの言葉では **filtering を smoothing に置き換える**。
> **攻める先は「誤差累積（＝デコーダの病理）」**であり、新情報を作るわけではない。よって
> **[[exp171]] E帯の "良い事前を捨てる漂流" と [[exp126]] "早すぎる枝刈り" には効く見込み、[[exp171]] D帯の "真が雲の外(under-determination)" と 井別levelオフセットには効かない**。
> 期待利得の上限は「PF誤差のうち累積由来の割合」。まず**最小コストの粒子スムーザ（後ろ向きパス）**で 773 honest CV を測る。

---

## 1. 出典と原文

[700424 C5](../../discussions/PF/threads/700424_share_an_ui_visualizer.md)（hengck23）:

> the public notebook (recent lb 8.63) uses meta-heuristics to decide k-beam or pf. this means some information is embedded at **"whole well level"**, e.g. len of csv, min and max of well z, etc…
> problem of PF is that it is **local and sequential (error accumulation): `p(s_t|s_{t-1})`**.
> how about: **`p(s_t | distribution up to s_{t-1})`**. or even **`p(s_t | distribution excluding s_t)`**.
> reference: **DiffusionBlocks**（block-wise NN training via diffusion interpretation, http://pub.sakana.ai/diffusionblocks ）

短いが、**PFの構造的欠陥を1行で突き、逃げ道を2つ提示している**。以下で解剖する。

---

## 2. なぜ標準 PF は「局所・逐次」で誤差を累積するのか

PF（逐次モンテカルロ）が推定するのは、時刻 t までの観測 `y_{1:t}` を条件とした状態事後分布で、以下の**再帰**で更新する:

```
p(s_t | y_{1:t})  ∝  p(y_t | s_t) · ∫ p(s_t | s_{t-1}) · p(s_{t-1} | y_{1:t-1}) ds_{t-1}
                     └─ 尤度 ─┘     └ 遷移(Markov) ┘   └─ 1つ前の事後 ─┘
```

本コンペ実装（[699853 C16](../../discussions/PF/threads/699853_multi_trajectory_prediction_mtp_with_deep_cnn_for_.md) / [[exp011]] / [[exp160]]）では:
- 状態 `s_t ≈ (pos_t, vel_t)`（位置・速度）、`tvt_t = pos_t - z_t`
- 遷移 `vel_t = 0.998·vel_{t-1} + noise`, `pos_t = pos_{t-1} + vel_t·dm + noise`
- 尤度 `∝ exp(-½·((GR_typewell(tvt_t) - GR_obs_t)/σ)²)`

構造的制約が **2つ**:

1. **一次マルコフ遷移 `p(s_t|s_{t-1})`** — 各粒子は「自分の1つ前の状態」しか見ない。belief（粒子雲）の形（分散・多峰・裾）も、遠い過去も、well全体の大域情報も遷移に入らない。
2. **因果・前向き（filtering）** — t の推定に使えるのは `y_{1:t}`（過去だけ）。未来観測 `y_{t+1:T}` を使わない。

この2つで **誤差累積** が起きる: 粒子が一度ドリフトすると次ステップはその誤位置から出発し、ズレが単調に膨らむ。GR が無力な区間（自己相似で尤度が平坦）では補正が効かず、運動モデルの慣性で**一方向に漂流**する。
これは我々の実測と一致:
- [[exp151]]: 無断層発散78% ＝ 過少決定 ＋ **momentum一方向漂流93%**。
- [[exp171]]: 尾（E+F=129井）の機序は **impotent（GR無力の運動漂流）が多数派**（E58%/F70%）、alias でも seed発散でも断層でもない。

**"whole well level" 情報**（csv長＝well長、well-z の min/max＝縦の広がり）は、公開NBでは **k-beam/PF を切り替える meta-heuristic のスイッチ**として外付けされ、**逐次再帰の内部には入っていない**。「大域情報をスイッチでなく条件付けに畳み込め」が hengck23 の問題意識。

---

## 3. 再定式化① `p(s_t | s_{t-1}までの分布)` ―― belief条件付け／非マルコフ

「1つ前の**サンプル状態**」でなく「t-1 までの**分布（belief 全体）**」で条件付ける。

- 標準PFでは各粒子は自分の履歴しか持たない。**粒子雲の統計量（平均・分散・モード数・裾）を遷移の条件に使う**と、雲が二峰なら提案分布もそれを踏まえ「多峰を潰さず運ぶ」ことができる。
- 数理的には **marginal particle filter** や高次（非マルコフ）遷移に対応。実務的には **`p(s_t | s_{1:t-1})` を全履歴 attention で学習する Transformer** がまさにこれ。
- hengck23 自身が [699853 C08/C37/C38](../../discussions/PF/threads/699853_multi_trajectory_prediction_mtp_with_deep_cnn_for_.md) で **transformer-MTP（history全体から dtvt を予測）**を試作＝**再定式化①を部分実装済**。ただし「良い verifier さえあれば」と留保。
- 効く理由: マルコフPFが捨てる**長距離依存**（well全体の range 制約・大域dip・PS前の既知prefix）を遷移が参照できる。特に [702474 C10](../../discussions/PF/threads/702474_ml_to_learn_generator_for_forward_simulation.md)「最悪PFは min-max幅最大の OOD軌跡＝**end を制約すれば容易に解ける**」は、**大域 range 事前を条件化**する効用の直接例。

---

## 4. 再定式化② `p(s_t | s_t を除く分布)` ―― 平滑化／双方向／拡散デノイズ

より過激で本質的。「**s_t 以外の全部（過去＋未来）**で条件付ける」＝**因果性を捨てる**。

- 古典的な **filtering → smoothing** の移行そのもの:
  - filtering `p(s_t | y_{1:t})`：過去だけ（＝PFがやっていること）
  - **smoothing `p(s_t | y_{1:T})`：観測系列の全体（過去＋未来）**を使う
  - **粒子スムーザ**（FFBS: forward-filtering backward-smoothing、two-filter smoother）はまさにこの誤差累積を直すために存在する。
- **未来の高信頼アンカーで過去のドリフトを遡って直せる**。これは section I の traceback/reset-anchor（[699853 C51-C54](../../discussions/PF/threads/699853_multi_trajectory_prediction_mtp_with_deep_cnn_for_.md)）を、ヒューリスティックでなく**大域推論として定式化**したもの。
- 「s_t を除く全部」で各点を予測 ＝ **擬似尤度／Gibbs／マスク予測**。最終的に **拡散デノイズ**へ: 軌跡全体を1つのノイズ付きオブジェクトとして持ち、各位置を「他の全位置を条件に」反復デノイズする。**左→右に伸ばさず軌跡全体を同時精製**するので、原理的に前向き累積誤差が生じない。参照の **DiffusionBlocks** は、系列をブロック単位で拡散として学習/推論する枠組みで「逐次生成でなくブロック大域の精製」という同じ思想。
- **なお [[exp155]] LM-EnRML/ES-MDA（アンサンブル・スムーザ）は、本再定式化②の一実装**。hengck23 の言語化と独立に同じ場所へ着地している。

---

## 5. 統一像

| | 条件付け | 情報の向き | 誤差累積 | 代表実装 |
|---|---|---|---|---|
| 標準PF（現状） | `p(s_t\|s_{t-1})` | 過去のみ（因果） | **する** | [[exp160]] pf_numba |
| 再定式化① | `p(s_t\|s_{1:t-1}分布)` | 過去全体（非マルコフ） | 低減 | transformer-MTP（[699853 C37]） |
| 再定式化② | `p(s_t\|s_{≠t})` | 過去＋未来（双方向） | **しない** | 粒子スムーザ / 拡散 / [[exp155]] EnRML |

貫くテーマ: **「誤差を累積する因果・一次マルコフ・前向きフィルタ」から「well全体を条件に持つ大域バッチ推論（平滑化／双方向／拡散）」へ**。

---

## 6. 何に効き、何に効かないか（[[exp171]] 帯別解剖との突合）＝スコープ

**この再定式化が攻めるのは「誤差累積」＝デコーダの病理であり、新しい情報は生まない。** 期待利得は「PF誤差のうち累積由来の割合」で上限が決まる。

| 失敗モード（実測） | 大域条件付けで直る? | 根拠 |
|---|---|---|
| **E帯 impotent 漂流**：良い事前を捨て慣性ドリフト | **○ 直る見込み** | [[exp171]] E帯LOSTの**72.5%で persistence が PF に勝つ**＝前向き累積が主因。双方向/平滑化で良い事前を保持 |
| **impotent drift（尾の主犯）**：競合仮説すら無く慣性で漂流 | **○ 直る見込み** | [[exp171]] 尾の多数派(E58%/F70%)。GR非依存の大域事前(range/dip)＋下流アンカーで漂流停止。"選ぶ"問題でない |
| **早すぎる"枝刈り"（beam-keep側）**：onsetで真は雲内95% | **○ 一部**：beam を常時維持＝smoothing の前提 | [[exp126]][[exp127]] commitせず経路を残すのは可 |
| **terminal "選択"の壁（GR選好decoy）**：残せても選べない | **× 直らない**（§6.1） | [[exp127]]全選択器21-28/[[exp128]] oracle7.80も blend+0.26のみ。後ろ向きも**同じ盲目GR尤度** |
| **D帯 under-determination**：真が雲の外・GR尤度が型井全幅に一様 | **× 直らない** | [[exp171]] D帯LOSTの**81%で真は雲(p10-p90)の外**。[[exp158]] 雲拡張は decoy蘇生で破滅 |
| **井別 level オフセット**：空間 pure-nugget・GR不可視 | **× 直らない** | [[exp116]][[exp153]] デコーダ非依存の情報床 |

- [[gr-registration-standalone-ceiling]] より、本路線は「GRレジストレーション」クラス内の改善で **standalone 天井 ~12.8-13ft は動かない可能性が高い**。
- つまり **「デコーダ律速の尾（E帯・早すぎる選択）」を刈るのには筋が良いが、「情報律速の尾（D帯・offset）」には無力**。[[exp171]] で尾は E+F=SSEの73%、うち accumulation由来と under-determination由来が混在 ＝ **この配分が期待利得の上限**。
- 実装の主目的は **standalone スコアの底上げ**というより、**[[exp168]]/[[exp169]] の rescue arm を PF一族内で強化**する（＝ E帯 impotent 井を "漂流停止した PF" に置換）ことにあると位置づける。

### 6.1 ★[[exp127]]/[[exp128]] の「残せるが選べない」壁との関係（重要）

**問い（ユーザ）**: 以前ビーム/PFで「正解経路を残すことはできても選択できない」と結論した。本案でその壁はどうなる?

**答え: 本案はその壁を破らない。が、その壁は本案の主戦場ではない。** 3点で切り分ける:

1. **smoothing は「選択」でなく soft な周辺化だが、同じ盲目GR尤度を使う。**
   平滑化は K本から1本を選ぶのでなく各 t で `p(s_t|y_{1:T})` を後ろ向き再重み付けする。だが**再重み付けの尤度は同じ点GR尤度**。
   **前向きで真とdecoyを区別できないGRは後ろ向きでも区別できない** → [[exp128]] の「GR選好が誤り」なサブクラス（[[exp126]] 救済可能中**62%が GR選好問題**）には本案も無力。**壁はそのまま**。
   （[[exp128]] の決定打: oracle選択7.80ですら deployed blend8.06を **−0.26しか上回らない** → terminal selector 路線は本案でも追わない。）

2. **だが [[exp171]] が尾の正体を「選択問題」でなく「drift」と再診断した。** これが肝。
   [[exp127]]/[[exp128]] は「残したのに選べない（**競合仮説の選択**）」枠だったが、後の [[exp171]] は step 解剖で
   **alias（GR支持の競合decoy）は尾を駆動しない**（lost43%≒全体43%・相関≈0）、**尾の多数派は impotent（GR無力の運動漂流, E58%/F70%）＝競合仮説すら無く良い事前を捨てて流れている**（E帯LOSTの72.5%で persistence が PF に勝つ）と示した。
   → **尾の主犯は「選択ミス」でなく「選ぶ対象すら無く漂流」**。ここは "選ぶ" 必要がなく **"漂流を止める"** だけでよい ＝ **GR非依存の大域事前（well-range/PS前dip）＋下流アンカーへの平滑化**の仕事で、[[exp127]]/[[exp128]] の selector とは**別レバー**。

3. **本案側の別の壁（過信しないための境界）。**
   平滑化が漂流を直すには**後ろ向きに掴める下流の高信頼アンカー**が要る。[[exp171]] 回復率 A帯97%→**F帯~0%（end-stuck）**＝最悪井はアンカー皆無で平滑化も掴めない。さらに真が雲の外（D帯81%）は拾えず、雲拡張は [[exp158]] で破滅。

**帰結**: 攻略可能集合 = **「前向きに漂流したが下流アンカー or 大域事前で引き戻せる中位井（C/D/E の drift-then-late-recover）」**。
除外 = F帯（アンカー皆無）／GR選好decoy（[[exp127]]/[[exp128]] の選択の壁）／D帯雲外。
**この中位帯が有意な SSE を持つかは Plan A で 773 honest + 帯別dSSE を実測してから採否**（[[exp171]] で E+F=SSEの73%だが、その内訳＝"回復可能drift" vs "アンカー皆無/雲外" の比が期待利得の実上限）。

---

## 7. 実装プラン（最小コスト順に3段階）

### Plan A（最小・第一手）粒子スムーザ（後ろ向きパス／FFBS）
- **[[exp160]] PF を1ビットも変えず**、前向きで残した per-step 粒子履歴（[[exp171]] の `pf_trace.py` が既に per-seed×per-step preds を bit一致で取得済）を使い、**末端の高信頼状態から後ろ向きに再重み付け**（FFBS or fixed-interval smoother）。
- 出力 = 平滑化 TVT。**E帯の "良い事前を捨てる漂流" を直接是正**するのが狙い。
- コスト最小（既存 trace 再利用、PF再実行ほぼ不要）。まずこれで 773 honest CV を測り、**帯別 dSSE（特に E帯）で効くか**を見る。

### Plan B（中）belief条件付け遷移（再定式化①）
- 遷移 `p(s_t | s_{1:t-1})` を **well大域特徴（well長, z-range, PS前 prefix の dtvt統計, 大域dip）** で条件化。
- 最小形: 提案分布の drift/scale を belief統計＋well大域量の関数にする（学習不要のルール版から）。
- hengck23 の transformer-MTP（[699853 C37/C38]）に **well-level 特徴を明示条件**として足す版も検討。

### Plan C（大・未踏）拡散デコーダ（再定式化②）
- TVT軌跡全体を潜在にした **1D diffusion デノイザ**（各位置を他の全位置＋GR尤度を条件に反復デノイズ）。
- ⚠ hengck23 は拡散を **noise modeling**（[702474 C27](../../discussions/PF/threads/702474_ml_to_learn_generator_for_forward_simulation.md) PDDM）にしか使っておらず、**軌跡デコーダとしての拡散は discussion 内でも未実装＝最も未踏**。当たれば大きいが工数大。

---

## 8. 評価プロトコル & ガードレール

- **測定は必ず 773 井フル honest CV**（[[exp160]] と同一集計・pooled ΔTVT RMSE）。部分集合で採否判断しない（CLAUDE.md 鉄則、[[exp135]] の楽観罠）。検算＝flat persistence pooled が 15.9099 に一致するか。
- **bit-parity**: PF 部分を触らない Plan A では、smoother off（＝恒等）時に [[exp160]] と SSE 完全一致を確認してから機能を入れる。
- **転移判定は diffuse でなく dSSEテール／帯別**（[[exp171]] E帯に効くか、D帯・易井を壊さないか）。thin-tail 前提で **52井 bootstrap** の P(改善)/p5/p95 を見る（[[feedback-thin-tail-is-variance-not-zero-expectation]]）。
- **やってはいけない（反証済）**: 雲を広げる系（AMCL的多様性注入）は [[exp158]] で破滅（under-determined 井で decoy蘇生→健全井破壊）。②は「広げて拾う」でなく **大域整合で絞る/滑らかにする**方向に限定。seed発散ゲート・GR尖鋭化・断層/平坦トリガも [[exp171]] で反証済。
- **易井 no-harm を最優先**（[[exp168]]/[[exp169]] の原則）。standalone で易井を割るなら、rescue arm 化（E帯限定注入）に切替える。

---

## 9. 結果 ―― Plan A（GR非依存 level 事前, 一律＋ゲート）= 🔴 NO-GO

Plan A の最小形（各ステップで tvt を持続性アンカー `last_tvt` へソフト誘引する **level 事前**、margin M・scale S、重み乗算）を実装し 773 honest CV で評価。
実装 [pf_numba_prior.py](pf_numba_prior.py) / 実行 [run773_prior.py](run773_prior.py) / 解析 [analyze773.py](analyze773.py) / 図 [fig_exp173_planA.png](fig_exp173_planA.png)。

![Plan A 結果](fig_exp173_planA.png)

### 9.1 健全性 & bit-parity（合格）
- **persistence pooled = 15.9099**（[[exp001]] 公式と一致＝集計は公式773CVと同一）。
- **base(prior off) pooled = 10.7248**（[[exp160]] と一致）。per-well SSE も exp160 `cv773_numba_grid.csv` と **max diff 0.000e+00**（12井 smoke）。→ エンジン改造は無害、事前OFF＝exp160。**4観点の敵対監査 = leak/parity/analysis SOUND, gate CONCERN, blockerゼロ**（[audit](../../discussions/PF/README.md) は本 exp のワークフロー）。

### 9.2 一律事前は 773 で NET悪化（smoke の −0.17 は部分集合の蜃気楼）
| 設定 | 60井smoke | **773 honest** | Δ vs base |
|---|---|---|---|
| base | 9.3271 | **10.7248** | — |
| M40S15 | 9.1562(−0.17) | **10.9096** | **+0.185** 🔴 |
| M40S20 | 9.2193(−0.11) | **10.8703** | +0.145 🔴 |
| M55S20 | — | **10.7865** | +0.062 🔴 |

**smoke60 で −0.17 に見えた M40S15 は 773 では +0.185 悪化**＝CLAUDE.md 鉄則（部分集合は楽観、採否は773フル）の実例。易井への害 SSE は M40S20 で **+9.3M**（254易井中）。

### 9.3 ゲートで救済と害を分離できない（＝壁の定量化）
一律が害す原因は「真が実ドリフトする易井（03a935ae型: 真−54ft, PFはGRで正しく追従）を持続性へ引き戻して壊す」こと。これを **legal 発散信号でゲート**して発散井だけに事前を当てれば no-harm 救済できるはず、を2信号で検証:
- ゲート信号: **seed_disagree**（128seed間の予測std, [[exp171]]/[[exp164]]）と **base_exc**（=mean\|base_pred − last_tvt\|, PF自身の持続性からの逸脱）。両方 test-time computable（真不使用）。
- 救済SSEで重み付けした信号分位は 0.74 / 0.70（>0.5＝救済井は高信号側に**やや**寄る）。だが害井も同じ高信号帯にいる:
  - **seed_disagree 上位15%(114井)の内訳 = 改善58井(−24.4M) と 悪化46井(+34.3M) が混在、net +9.9M**。
  - どの τ でも青(改善)と赤(悪化)が分離不能（図右上: 散布に縦の分離線が引けない）。
- 運用点3種（[analyze773.py](analyze773.py)）:
  - **no-harm境界**（易井dSSE≤0 を満たす最攻め）: どの信号でも **~4井しかゲートできず pooled ≒ base（Δ+0.001〜+0.02）**。
  - 固定 q=0.85（114井ゲート）: 易井を大破壊（易dSSE +0.7〜27M）、pooled 悪化。
  - min-pooled（★真でチェリーピックの**上限**）: seed_disagree|M40S20 で **10.698（Δ−0.027, 26井, 易+1461）** が最良 —— 上限ですら −0.03ft、しかも no-harm 非準拠。
- **oracle（井ごとに base/prior の良い方を選択）= 10.2055（−0.52ft）** だが **実現ゲート ≒ base（天井の 0% 回収）**。

### 9.4 結論：Plan A は NO-GO。機序＝ユーザ指摘の「残せるが選べない」壁そのもの
- **level 事前は "救済" を生成できる**（発散井 01869cd4 を −969k、58井で計 −24M）——[[exp171]] の impotent drift（良い事前を捨てる漂流）が実在する裏付け。
- **が、"いつ当てるか" を legal に選べない**。判別軸は「真が持続性からドリフトするか」で、これは**テスト時に未知**（[[exp116]][[exp153]] 井別offsetは空間pure-nugget・GR不可視）。救済井（真は持続性近く）と害井（真が実ドリフト）は seed_disagree/base_exc の同じ帯に混在するため、no-harm ゲートは ~4 井しか拾えず利得ゼロ。
- これは [[exp127]]/[[exp128]] の **「正解経路を残せても選択できない（後から選ぶ価値関数がNO-GO, oracle天井も deployed を僅少差でしか超えない）」壁の再現**であり、§6.1 で予告した通り。持続性事前は「GR非依存の別チャネル」だが、**発火判定は結局同じ選択問題**に帰着する。
- oracle −0.52 と実現 0 の差 = 全部この選択の壁。**[[exp158]]（雲拡張NG）・[[gr-registration-standalone-ceiling]] と整合**。

### 9.5 Plan B/C への含意
- **FFBS 平滑化（旧Plan A step2）/ belief条件付け（Plan B）も同じ壁**に当たる見込み: 後ろ向き再重み付けの尤度が GR なら [[exp171]] の confident-drift 尾（アンカー皆無）を掴めず、GR非依存の平滑化（持続性へ寄せる）は本 §9 と同じ選択問題。**下流アンカーが存在する中位井でしか効かず、その集合が small**（[[exp171]] 回復率 F帯~0%）。
- **転移する唯一の道は依然 [[exp168]]/[[exp169]] の異手法 rescue**（PFでなく UK 等、別の誤差構造）。同種（PF持続性）内の rescue は本 exp で天井が確認された。
- 拡散デコーダ（Plan C）は未踏で唯一「新情報でなく大域整合を学習で入れる」可能性が残るが、コスト大・優先度低（同じ情報床 [[exp154]] に縛られる）。

**採否: 🔴 Plan A（in-loop persistence 事前 一律/ゲート）NO-GO。** deploy PF は [[exp160]] 据え置き。価値＝ユーザ指摘の選択壁を PF-持続性文脈で定量化（oracle−0.52 / 実現0）。

---

## 10. 参考

- discussion 抽出: [discussions/PF/README.md](../../discussions/PF/README.md) §2-C（本案）, §2-A/B（PF基盤）, §2-I（traceback）
- 出典コメント: [700424 C5](../../discussions/PF/threads/700424_share_an_ui_visualizer.md)
- DiffusionBlocks: http://pub.sakana.ai/diffusionblocks
- 状態空間: FFBS（forward-filtering backward-smoothing）, two-filter particle smoother, ES-MDA/LM-EnRML（[[exp155]]）
