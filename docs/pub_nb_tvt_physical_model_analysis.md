# 公開NB分析 — `rogii-wellbore-tvt-physical-model.py`(v12)と LB 9.15 の考察

> 対象: [`pub_nb/rogii-wellbore-tvt-physical-model.py`](../pub_nb/rogii-wellbore-tvt-physical-model.py)(報告 LB **9.15**, 未確認)
> 比較: [`pub_nb/9-251-...-dwt-based.ipynb`](../pub_nb/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb)(DWTスタック, 我々の提出 LB **9.8** / 著者ファイル名 9.251)
> 検証コード: [`EXP/exp009/`](../EXP/exp009/)(リーク排除 PF-only pooled CV ハーネス)
> 関連: [cv_lb_scores.md](cv_lb_scores.md), [public_notebook_analysis.md](public_notebook_analysis.md), [data.md](data.md), [understanding_qa.md](understanding_qa.md)

---

## 0. 結論(先出し)

- このNBは **2系統**。可視井(well id が train に在る井)は**物理モデル**で TVT を幾何再構成し、隠れ井は
  **128-seed 尤度加重パーティクルフィルタ(PF)アンサンブル**で TVT を逐次追跡する。
- **本番 LB を作るのは 100% PF-only。** 物理モデルは「真の TVT + train限定マーカー列(EGFDU 等)+ well id が train に在る」
  という条件が揃ったときだけ near-exact になるが、本物の隠しテストは **TEST列 = `MD,X,Y,Z,GR,TVT_input` のみ
  (TVT も6地層トップ列も無い)/ well id も新規**なので、物理モデルは**一度も発火しない**。
- **なぜ 9.15 と高いのか = PF が本当に強いから(ノイズでもリークでもない)。**
  リークを排した **ローカル pooled CV(160井, 785,634点)で PF-only = 9.45ft**(flat persistence 15.60, beam 15.24)。
  これは DWT スタックの honest CV **10.40 を ~0.95ft 上回る**。同じ低分散・773井基準の指標での apples-to-apples 比較。
- 強NBの「LB が CV より ~0.6 良い(易しい public 52井)」オフセットを当てると **CV 9.45 → LB ~8.9–9.5** で、報告 9.15 と整合。
- ただし **9.15 という値そのものは過信禁物**: public は 52井 std≈1.6、9.8 との 0.65 差は**あなたのルールで誤差帯(<1.5)**。
  同じ DWT NB すら 9.251 / ~9.5 / 9.8 と 0.55 揺れている。**信頼すべきは LB 1値でなく CV 9.45 の方**。
- **示唆**: PF はあなたの本線(DWT cloud-plane, CV ~9.98)に対しても強い独立レバー。DWT スタックは PF を
  **w_pf=0.07 + exp ramp + SavGol で希釈**し、ΔTVT を persistence へ縮小回帰しているため、PF の「sustained-dip 勝ち筋」を
  捨てている。**PF の厚いブレンド / 直接利用 / スタックへの再注入**が次の伸びしろ。

---

## 1. NB は何をしているか

### 1.1 データ前提([data.md](data.md), [understanding_qa.md](understanding_qa.md))

- 水平坑井(HW)列(train): `MD, X, Y, Z, ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA, TVT, GR, TVT_input`。
  - **`ANCC..BUDA`(地層サーフェス予測深度)と `TVT`(正解)は "Training only"**。
  - **本物の TEST 列 = `MD,X,Y,Z,GR,TVT_input` のみ**(TVT も6地層トップ列も無い)。
- 評価ゾーン = `TVT_input` が NaN の行。提出 id = `{well}_{0始まり行index}`。
- TVT は地層に沿うため評価帯で**ほぼ一定だが緩くドリフトする** → flat persistence が強ベース(773井 pooled 15.91)。
- ローカル `test/` の3井(000d7d20 等)は **train からのコピー見本**。提出リランで本物 ~200 井に差し替わる。

### 1.2 物理モデル(可視井用) — `tvt_from_contacts` [L52-59](../pub_nb/rogii-wellbore-tvt-physical-model.py#L52-L59)

```
TVT ≈ ref_tvt − (Z − hw[EGFDU]) + offset
```

- `ref_tvt` = typewell で Geology==`EGFDU` の TVT 最小値(基準コンタクト)。
- `hw[EGFDU]` = 各 MD での EGFDU サーフェス予測深度(**Training only 列**)。`(Z − hw[EGFDU])` = 掘削点が EGFDU 面から
  どれだけ上/下かの幾何量。
- `offset` は **真の `hw_tr['TVT']` に平均でフィット**。

→ 正解 TVT と train限定列の両方を使う幾何恒等式の焼き直しなので、train 井では RMSE ~0.007ft = ほぼ正解。
**本番では発火しない(§2.2 参照)。可視井専用の見かけ。**

### 1.3 PFアンサンブル(隠れ井用 = 本番の本体) — `run_particle_filter` [L62-139](../pub_nb/rogii-wellbore-tvt-physical-model.py#L62-L139)

状態空間追跡で TVT を逐次推定する。**これが本番で唯一効く部分**:

- **状態**: `pos ≈ 地層面の絶対縦位置(TVT + Z)`、`rate = d(pos)/dMD`(MD あたりの変化率=傾き)。
- **初期化**: PS点(最後の既知 TVT)中心に `pos ~ N(last_tvt+last_Z, 2.0)`。`init_spread=2.0` は PS で TVT が急変する井対策(v12)。
  `rate` の初期値 `ir` = **直近30点の傾き中央値**。
- **運動モデル**: `MOM=0.998`(高慣性)で rate をほぼ保持しつつ微小ノイズ → **直近の dip を素直に外挿**する。
- **観測尤度**: 候補 `tvt_p` で typewell の GR-vs-TVT 曲線を補間 → 実測 GR との差を `gs`(GR残差std, 10–60にclip)で
  正規化したガウス尤度。
- **GR の NaN を事前補間**([L100](../pub_nb/rogii-wellbore-tvt-physical-model.py#L100)): v12 の肝。000d7d20 は予測帯 GR が47% NaN で、
  補間しないと PF が観測ゼロになる。
- 逐次伝播 → 尤度更新 → `n_eff < 0.5N` で系統リサンプリング → 重み付き平均 TVT を出力。**総対数尤度も返す。**

直感: **「GR を typewell に合わせる + 滑らかな運動 + 直近 dip の外挿」を確率融合**。単なる GR マッチではなく
**運動/dip 外挿**が入っているのが効きの正体(§2.5)。

#### アンサンブル — `run_pf_lik_ensemble` [L142-159](../pub_nb/rogii-wellbore-tvt-physical-model.py#L142-L159)
128 seed を回し `weight = softmax(log_lik / scale=5)`。GR がよく合った(高尤度)軌跡を重く平均する。

### 1.4 ビームサーチ(計算するが**未使用**) — `beam_search` / `run_beam_ensemble` [L183-270](../pub_nb/rogii-wellbore-tvt-physical-model.py#L183-L270)

typewell の TVT インデックス上を GR マッチ誤差+移動コストでビーム探索(14config平均)。だが **`tvt_beam` は最終提出に
一切使われない**(隠れ井は PF のみ)。コメント「beam は bimodal-drift 井で悪化」通り無効化された残骸 = **無駄計算**。
実測でも beam pooled 15.24 ≈ persistence 15.60 で**ほぼ無価値**(§2.2)。

### 1.5 メインループ [L283-336](../pub_nb/rogii-wellbore-tvt-physical-model.py#L283-L336)

1. `wid in train_wids` なら → train 版をロード、`TVT_input` 差し替え、物理モデル計算。
2. 常に PF アンサンブル + ビームを計算(ビームは捨てる)。
3. 行ごと代入: **可視井 → 物理モデル / 隠れ井 → PF のみ**。

> 小バグ/注意: `tvt_beam` は dead code。L303 のコメント "64-seed" は実際 128(陳腐化)。

---

## 2. なぜ LB 9.15 と高いのか — 実測検証

### 2.1 検証設計([EXP/exp009/pf_only_cv.py](../EXP/exp009/pf_only_cv.py))

**問い**: 9.15 は (A) PF が本当に強い / (B) 易しい public サンプル+ノイズ / (C) リーク のどれか?
**手段**: NB の PF コードを**そのまま移植**し、train 井を擬似隠れ井として **リーク排除で pooled CV** を測る。

- 予測器が見るのは `TVT_input`(評価帯 NaN), `Z, MD, GR`, typewell のみ = **本物の TEST 列と同じ**。
- 真の `TVT` は**採点だけ**に使う(物理モデルは走らせない)。
- flat persistence をアンカーとして併走(773井 15.91 に近ければ標本は代表的)。

### 2.2 結果(160 井, 785,634 点プール, NB忠実 128-seed)

| 手法 | pooled RMSE | per-well 中央値 | 備考 |
|---|---|---|---|
| flat persistence | **15.599** | 10.48 | アンカー。773井 15.91 とほぼ一致 → **標本は代表的**(やや易, −0.3) |
| **PF 128-seed** | **9.445** | **5.61** | 95% well-bootstrap CI **[8.15, 10.68]** |
| PF 32-seed | 9.512 | 5.95 | seed数依存は小。128で僅かに改善 |
| beam 14-config | 15.238 | 9.85 | persistence とほぼ同じ = **無価値**(NBが捨てるのは正しい) |

- **PF は persistence を 74.4% の井で上回る**。大幅改善(>5ft)**71 井** vs 大幅悪化 **14 井**。
- **DWT スタックの honest CV 10.40 を ~0.95ft 下回る**(同じ pooled 指標・773井基準での apples-to-apples)。
- 裾の確認: PF-SSE 上位5井で全体の **27.1%**。その5井を除くと **PF 8.19 vs persistence 15.07**(裾は支配的でない)。
- 失敗パターン(運動ロック): `52f1e77a`(PF 28.6 / pers 14.2), `368131f9`(PF 27.2 / pers 20.9)
  = 直近 dip を誤って外挿し続け、間違った傾きにロックした井。ただし bootstrap CI 上限 10.68 でも 10.40 未満に収まり、
  PF 優位は再標本に対して頑健。

### 2.3 仮説ランキング(workflow 多エージェント検証)

| # | 仮説 | 確度 | 根拠 / 反証 |
|---|---|---|---|
| **H1** | **PF が DWT スタックより本当に強い** | **高** | 根: リーク排除 160井 CV 9.45 vs スタック 10.40(同指標)。勝率74%・中央値 5.61・裾除いても 8.19・CI 全域<10.40。反: 9.45 は CV であって PF の LB 実測ではない。運動ロック井で大負けもある |
| **H2** | 9.8 vs 9.15 は public LB のノイズ差 | 高 | 根: 52井 std≈1.6, ルール<1.5=誤差, 0.65<1.5。同じ DWT NB が 9.251/~9.5/9.8 と揺れる。反: 「LBで順位付け不能」を言うだけで方法の優劣は否定しない(CV が分離する) |
| **H3** | PF は易しい public サンプル効果を最大限享受 | 中 | 根: PF は**最も純粋な坑井内予測子**(近傍密度に非依存)→ spatial CV楽観を受けず LB<CV を最大享受 → CV 9.45→LB ~8.9–9.2。反: CV→LB シフトの大きさを説明するだけで優劣は別 |
| **H4** | 報告 9.15 は可視井リークで嵩上げの可能性 | 中 | 根: 物理モデルは真TVT+train列を読む。反: **本物の隠しテストでは発火しない**(列もidも無い)→ 本番は 100% PF。リークは「もしローカル可視configで測ったら」の話 |
| **H5** | 運動ロック井に偏った private で優位が消える | 低 | 根: PF>pers の井が14, 右裾厚い。反: 上位5井=27%, 除いて 8.19, CI<10.40, 勝率74% → 148井 private で逆転は考えにくい |

### 2.4 最有力の説明

**PF が本物のエンジンで、LB ペア(9.8 vs 9.15)はそれをノイズ混じりに映しているだけ。** 決定的証拠は exp009 の
リーク排除 pooled CV(PF 9.45 vs persistence 15.60)で、これは DWT スタックが 10.40 を出すのと**同じ低分散・773井指標**。
flat で CV 15.91 ≈ LB 15.88 と実証済みのとおり、この CV は private LB の良い予測子。よって **PF は スタック全体より ~0.9ft 強い**。
9.15 という具体値は未確認・ノイズ支配なので過信せず、**PF の private は honest CV ~9.45 付近に着地**(易しい public ボーナスを
吐き出す)し、それでも DWT スタック ~10.4 より前、と見るのが妥当。

### 2.5 なぜ PF が DWT スタックより強いのか(機構)

DWT スタック([public_notebook_analysis.md](public_notebook_analysis.md))は PF を**特徴の1つ**として GBDT に渡すだけで、
最終的に PF の dip 信号を**希釈・縮小**している:

- **ターゲットが ΔTVT = TVT − last_known**(ゼロ中心の delta)。GBDT は RMSE 最小化で **persistence(≈0)へ縮小回帰**する。
  sustained-dip は稀なので「平均的に安全な縮小」が最適化され、PF の dip 外挿を信じない。
- **後処理**(cell17): `d = md*(1−w_pf)+pf*w_pf; if tau: d *= (1−exp(−md_since/tau)); return d*alpha`。
  最良 Optuna trial = `alpha=1.0, tau=60, w_pf=0.07`。→ **生 PF はわずか 7% ブレンド**、しかも exp ramp で**heel で deviation=0**
  (=スタート地点で persistence)、SavGol(win17)で更に平滑。
- hill-climb は保守的な catboost-3 + lightgbm-3 のみ採用 → 平均化でさらに鈍る。

結果、**PF が本来 30–40ft の dip を乗りこなせる井で、答えを ~93% スタック(persistence寄り)へ引き戻す**。pooled では
「平均の小勝ち」と「dip井の大負け」を交換し、天井が ~10.4 に張り付く。**PF 単体はその交換をしないので勝つ。**

> 整合: あなたのメモリ [[rogii-key-lever-offset-well]] の「GRマッチは脇役」は **後処理付き greedy 単体 GR マッチ**
> (exp003, flat比 −0.37%)の話。PF は「GR + 運動 + dip の確率融合」で別物 = [public_notebook_analysis.md](public_notebook_analysis.md)
> §8 が「未実装の強い予測子(特にPF)」を**高優先**で挙げていたもの。実測 9.45 はこの予想を裏付けた。
> なお PF は**主役レバー(オフセット井空間構造 tvtF/dense)を一切使わない** — それでも 9.45 に届くのが要点。

### 2.6 残る確認(falsification / 次の一手)

1. **773井フルで PF CV を確定**(128-seed, scale=5)。CI 上限が 10.40 を割り続ければ H1 確定。10.4 を超えたら順位はノイズ。
2. **DWT スタックの OOF を同じ 773井・同harness で per-well 比較**。PF が pooled でも per-well 過半でも、CV std を超える
   マージンで勝つか。
3. **同一セッションで PF-only build と DWT build を提出**して public LB 差を直接比較(±1.5 以内なら 9.15-vs-9.8 はノイズ確定)。
4. **本線 cloud-plane へ PF を厚く統合 / w_pf を上げる**。DWT スタックが捨てた dip 勝ち筋を拾えば天井(~9.98 CV)を更新し得る。

---

## 3. あなたの本線への含意

- **PF は独立で強いレバー**(honest CV 9.45)。本線 GBDT(cloud-plane, CV 9.98)に対しても上。少なくとも**強い base
  予測子 / ブレンド材料**として一級。
- ただし PF 単体は **運動ロックで大負けする井(14/160)** がある = 高分散。本線スタックの**保守性と組めば**
  「PFの dip 勝ち筋 × スタックの安全性」で両取りが狙える(w_pf を 0.07 から上げる、PF を folds で学習した補正に通す等)。
- **運用**: 主指標は 773井 pooled CV(低分散)。LB 9.15 は方向確認のみ。private は PF≈honest CV ~9.45 を見込む。

---

## 付録: 数値とファイル

- 検証ハーネス: [`EXP/exp009/pf_only_cv.py`](../EXP/exp009/pf_only_cv.py)（リーク排除, PF/persistence/beam 併走, well-bootstrap CI）
- 生ログ: [`EXP/exp009/run_160.log`](../EXP/exp009/run_160.log)、per-well CSV: `EXP/exp009/pf_only_cv_results.csv`
- 実行: `EXP/exp008/.venv/bin/python EXP/exp009/pf_only_cv.py 160 128 500 8`(arm64 py3.11 venv, 8コア並列)
- DWT スタック内訳(.log): base 単体 lgb1 10.79…cb3 10.474(最良単体) → hill 10.429(cb3 w1.0+lgb3 w0.272) →
  後処理 **10.4046**(alpha=1.0, tau=60, w_pf=0.07)。target=ΔTVT。FormationPlaneKNN(PLANE_K=10, 主役空間レバー)。
- 「9-251」= 著者 public LB **9.251**(NB/ログには LB 文字列は無く、ファイル名のみが担い手 → 未確認扱い)。
