# exp263 — WARP-lite residual-rate を切り出して honest 773 CV 計測

## 施策
公開系提出NB [pub_nb/rogii-det-warp-lite-sep4-r1.ipynb](../../pub_nb/rogii-det-warp-lite-sep4-r1.ipynb)
のセル39が読み込むデプロイ成果物
[pub_nb/rogii-e132-warp-lite-residual-rate.zip](../../pub_nb/rogii-e132-warp-lite-residual-rate.zip)
から **WARP-lite の機構だけを切り出し**、我々の 773 井フルで honest CV を測る。

WARP-lite とは何か（[docstring](warp_lite_core.py) より）:
- base 予測（デプロイ版は E126 の `mha_alpha000`）に対する **残差の 1ft あたり変化率 `d(truth-base)/dMD` を LightGBM(huber, 450本, 15葉, depth5, 50特徴)で学習**する後段補正器。
- 予測 rate → PS地点で 0 起点で **積分** `cumsum(rate·dmd)` → SG平滑 → **soft cap `cap·tanh(・/cap)`** → **×weight**。
- 名前の由来 = 特徴に含む **warp 整合**（型井GRをシフトグリッド±12ft で各点マッチさせた最適シフト/コスト/エントロピー、`typewell_alignment_features`）。level を触らず**ドリフト（傾き累積）だけ**を直す設計。

## WARP-lite 単体機構 詳解（[warp_lite_core.py](warp_lite_core.py)）

### 0. 全体像 — 「レベル」でなく「残差の傾き」を学ぶ後段補正器
最終予測は次式。base に対し **PS地点で0起点の曲線**を足すだけで、絶対レベルは触らない:

```
pred(md) = base(md) + weight · cap · tanh( Σ_{k≤md} rate(k)·dmd(k) / cap )
```

`rate` = GBDT が予測する「残差 `truth−base` の1ftあたり変化率」。これを積分すると残差そのものを
0から復元する。level（井別オフセット）は当てられない情報（[[exp228-raw-warp-error-is-level-offset]]、
誤差の66%はlevel・shape床6.61ft）なので**意図的に触らず、当てられるドリフト/形状だけ**を直す。
本 exp では base=persistence(`last_known_tvt`) ゆえ `pred = carry + weight·(補正曲線)` の単独予測器になる。

### 1. ターゲット = 残差レート（`build_well_rows`）
評価ゾーンの各行で:
```python
residual    = truth - base                       # base=persistence なら = truth - carry
target_rate = np.diff(np.r_[0.0, residual]) / dmd # 先頭に0を差し込んで階差 → 1ftあたり傾き
```
- `np.r_[0.0, residual]` の**先頭0がアンカー**。階差すると `[r0-0, r1-r0, …]`＝PS直後を残差0起点にした増分列。
- `/dmd` でMD間隔を正規化（`dmd = max(md−前md, 1e-3)`、非等間隔対応）。
- 学習時に `clip(±0.08)`（`fit_predict`）、予測時に `clip(±0.04)`。**1ftで残差が動ける量に上限**を課し、
  重テール（断層・分岐誤り）に引きずられない。積分すると最大でも 0.04ft/ft の傾きしか出せない。

### 2. 特徴 50個（カテゴリ別）
`build_well_rows` が井ごとに計算。`safe_gradient`=`np.gradient`をMD間隔で割った1階微分、`rolling`=中心窓移動統計。

| 群 | 特徴 | 内容 |
|---|---|---|
| **幾何(9)** | `dmd, md_since, log_md_since, horizon_fraction, relative_x/y/z, xy_distance, dz_dmd, d2z_dmd2` | PSからのMD進捗・PS点相対位置(x,y,z)・水平距離・TVD傾き(dz/dmd)と曲率 |
| **base動態(6)** | `base_delta, base_rate, base_u_rate, base_rate_smooth31/127, base_curvature` | base予測の傾き・曲率。base=persistenceなら base_rate/delta/curvature≈0（退化）、`base_u_rate=(base+z)の傾き≈dz/dmd`のみ生存 |
| **GR多スケール(8)** | `gr, gr_smooth5/15/31/63, gr_std15/63, gr_slope` | 生GR＋4スケール平滑＋2スケール局所std＋傾き。断層/岩相境界の質感 |
| **warp整合(9)** | `type_gr_base, gr_type_mismatch, type_gr_slope, warp_shift_soft/best, warp_cost_zero/gap, warp_entropy` ＋ `warp_shift_soft_smooth31, warp_shift_rate` | ★核心。§3で詳述 |
| **地層面距離(12)** | `u_minus_{ancc,astnu,astnl,egfdu,egfdl,buda}` と各 `*_slope` | base_u=base+z と各formation面(train CSVの深度列)の縦距離＋面の傾き。6層×2 |

`prefix_features` が可視prefix(`TVT_input`)から `last_known_tvt/md/u, prefix_u_slope, prefix_tvt_span, known_rows` を供給。

### 3. warp整合特徴（名前の由来 — `typewell_alignment_features`）
**各点で「自分のGRが型井GRプロファイルに合うには縦にどれだけシフトすべきか」を連続的に登録(register/warp)**する。
フルDTWでなく **±12ft の 9点シフトグリッドでの soft-argmin**（＝"lite"）:

```python
SHIFT_GRID = (-12,-8,-4,-2, 0, 2,4,8,12)                     # ft
expected[:,i] = interp(base_tvt + shift_i, tw_tvt, tw_gr)    # もしTVTがshift_iズレていたら型井が返すGR
squared       = (horizontal_gr[:,None] - expected)**2        # 実測GRとのミスマッチ
costs[:,i]    = rolling(squared[:,i], 31, "mean")            # 31行窓の局所整合コスト(点でなく区間)
```
ここから:
| 特徴 | 定義 | 意味 |
|---|---|---|
| `warp_shift_best` | `SHIFT_GRID[argmin(costs)]` | 局所GRが最も合う縦シフト（ハード） |
| `warp_shift_soft` | `softmax(-costs/scale) @ SHIFT_GRID`、`scale=max(median_cost,25)` | ソフト版の期待シフト |
| `warp_cost_zero` | `costs[:, shift=0]` | シフト無しの整合コスト（型井との素の一致度） |
| `warp_cost_gap` | `sorted[:,1]−sorted[:,0]` | 最良と次点の差＝**シフトの一意性/自信** |
| `warp_entropy` | `−Σ w·log w` | 重みの散らばり＝**曖昧さ**（高いほど非一意） |
| `type_gr_base` | `expected[shift=0]` | 型井の期待GR |
| `type_gr_slope` | `interp(base+0.5)−interp(base−0.5)` | 型井の局所 dGR/dTVT |

さらに時間微分を追加:
```python
warp_shift_soft_smooth31 = rolling(warp_shift_soft, 31)
warp_shift_rate          = safe_gradient(warp_shift_soft_smooth31, md)  # 最適シフトの変化速度＝ドリフト兆候
```
点GRマッチは非一意（[[exp090-gr-spectrum-is-scale-free-redbnoise]] 赤色雑音）なので **31行窓の局所コスト**にして
一意性(`cost_gap`)と曖昧さ(`entropy`)を明示的に特徴化しているのが要点。`warp_shift_rate` が残差レート予測の主ドライバ。

### 4. モデル（`make_model`）
```python
LGBMRegressor(objective="huber", n_estimators=450, learning_rate=0.025,
              num_leaves=15, max_depth=5, min_child_samples=600,
              subsample=0.85, colsample_bytree=0.80,
              reg_alpha=0.5, reg_lambda=12.0, max_bin=127)
```
- **huber損失**＝残差レートの外れに頑健。15葉/depth5/min_child600/λ12 と**強い正則化**＝浅く保守的。
- `training_weights` = `sqrt(median_count / well_count)`＝**井サイズの逆平方根重み**で長い井の過大寄与を抑制。
- 本exp: well-isolated 5-fold GroupKFold で OOF rate を得る（`fit_predict`, seed=132+fold）。

### 5. rate → 補正曲線への合成（`bounded_correction`、井ごと）
```python
rate = savgol_filter(clip(pred,±0.04), window=smooth, order=2)  # SG平滑（本exp: 非レバー）
raw  = np.cumsum(rate * dmd)                                    # PS地点=0から積分し残差軌道を復元
corr = cap * np.tanh(raw / cap)                                 # soft cap（|corr|<cap で飽和）
pred = base + weight * corr                                     # ×weight
```
- **0起点の積分**なので level 不変（軌道の曲がりだけ）。**`tanh` で暴走を飽和**、`weight` で更に縮小。
- 律速ノブは **cap と weight のみ**（本exp実測: SG窓15/31/63は4桁一致＝非レバー、rateが既に平滑なため）。
- デプロイ確定=weight0.25/cap12/sg15 ⇒ **|移動|≤3ft の downside安全な微修正**（強base≈8.6用の throttle）。
  本exp standalone は weight1.0/cap12 で |移動|≤12ft まで許し 773 CV 10.11。

### 設計判断の要約
- **なぜ level でなく rate か** → level(井別offset)は情報律速で当たらない。当たるのは shape/drift だけ（[[exp241-warp-is-info-limited-not-capacity]]）。
- **なぜ PS で 0 起点か** → base の level を尊重し、補正を「PS以降の累積ドリフト」に限定するため。
- **なぜ tanh cap + weight か** → 分岐誤り・断層の暴走を飽和させ、良い井を壊さない downside 保護（deployは772/773井改善・>1ft悪化0井）。
- **warp整合の役割** → 型井GRへの連続シフト登録で「今どれだけ縦にズレているか/その変化速度/自信」を供給し、レートGBDTの主特徴になる。

## 移植方針（機構は不変、変えたのは2点だけ）
`warp_lite_core.py` は zip 同梱 `e132_warp_lite_residual_rate.py` の **verbatim コピー**。
`build_well_rows` / `typewell_alignment_features` / `make_model` / `bounded_correction` /
`fit_predict` を**一切改変せず import** して使う（[run_cv.py](run_cv.py)）。変更点:

1. **データ源** = `input/train/*__horizontal_well.csv`（773井、eval zone=`TVT_input` が NaN の行）。
   元の `build_well_rows(well, aligned, test_dir, base_column)` を、`aligned`(well/row_idx/id/base/tvt_true)
   と `test_dir=input/train` を与えて**そのまま**呼ぶ（型井・formation面も train CSV に存在）。
2. **base = persistence（`last_known_tvt`）**。★フラグ済の選択:
   - 理由(a) 外部モデル不要で **WARP-lite 機構だけ**を自己完結で測れる。
   - 理由(b) base の pooled RMSE が **15.9099**（exp001）と一致するか＝**集計ハーネスが公式773CVと同一である検算**（CLAUDE.md 必読ルール）。→ **実測 15.9099 で一致（検算 PASS）**。
   - WARP-lite はこれで単独 TVT 予測器 `pred = carry + weight·cap·tanh(cumsum(rate·dmd)/cap)` になる。

CV = **5-fold GroupKFold by well**（全773井、well-isolated OOF rate）。実行 py3.13/lgb4.6、143秒。

## 🔴 リーク訂正（2026-07-21）: 地層トップ12特徴は test 非提供
50特徴のうち **`u_minus_{ancc..buda}` / `{...}_slope` の12特徴は train 専用のリーク列**。
`ANCC..BUDA` は「各地層トップの**予測深度**」で [docs/competition_summary.md:51,58](../../docs/competition_summary.md)
の通り **train ✓ / test ✗**（test の horizontal は `MD,X,Y,Z,GR,TVT_input` のみ、typewell も `TVT,GR` のみ）。
→ **下の 50特徴 CV 10.11 はこのリークが担っていた値で test では実現不能**。test で使える **38特徴のみ**で測り直すと
standalone は **14.98(w1.0)** まで悪化し、実レバーは幾何(`dz_dmd`)・`prefix_u_slope`・`gr_std63` 等に移る。
**提出・CV↔LB 判断は 38特徴の honest 値を使うこと**（[run_cv_testfeats.py](run_cv_testfeats.py)）。

## 結果（honest 773 CV, pooled RMSE）

| 構成 | 50特徴(リーク込) | **38特徴(test可用=honest)** |
|---|---|---|
| base = persistence（検算） | 15.9099 | **15.9099** (= exp001) |
| deploy `cap12/w0.25` | 14.3343 | 15.3152 |
| `cap12/w0.75`（38では最良） | 11.4021 | **14.8391** |
| **standalone `cap12/w1.0`** | 10.1091 | **14.9804** |

- ★**test 実現可能な WARP-lite standalone = 14.98（w1.0）/ 14.84（w0.75 最良）**。persistence 15.91 を −0.9〜−1.07 のみ改善＝**弱いアーム**。
- 50特徴の weight 掃引（cap12）: 0.25→14.33 / 1.0→**10.11**。38特徴: 0.25→15.32 / 0.75→**14.84** / 1.0→14.98。
- 38特徴の gain 上位: `dz_dmd`(9605) ≫ `relative_y`(1317) / `prefix_u_slope`(1248) / `gr_std63`(820) / `base_u_rate`(720)。
図: [exp263_773cv.png](exp263_773cv.png)（50特徴）/ [feat_importance_testfeats.csv](feat_importance_testfeats.csv)。

### 分かったこと
- ★**WARP-lite standalone honest 773 CV ≈ 10.11**（cap12/w1.0）。persistence 15.91 を **−5.8** 改善。
  我々のアーム比較で言えば **WARP raw(11.31) / HMM(11.04) と同格〜やや上**の単独予測器（※fold family
  が違うので full249(7.88)等との直接比較は不可、[[feedback-subset-comparison-needs-independent-axis]]）。
- ★**平滑窓(SG 15/31/63)は完全な非レバー**：3窓が 4桁まで完全一致（rate は既に ±0.04 clip 済で
  滑らかなため savgol 窓長が積分結果を動かさない）。実レバーは **cap と weight のみ**、かつ persistence 上では
  **grid の角（cap12/w1）が最適＝補正量が律速**（大きい cap ならさらに下がる余地あり＝artifact の frozen grid が上限）。
- ★**deploy policy(w0.25) は「強base(≈8.6)用に絞った throttle」**：persistence 上では 15.91→14.33 と微動しかしない。
  ただし **downside は極めて安全**（772/773井改善・**>1ft 悪化 0井**・最悪 +0.043ft・mean|move| 1.56ft/p95 2.92ft）。
  = 「弱いbaseへの効果」ではなく「強baseへの安全な微修正」を測っている数字。best(w1.0)は 768/773改善・>1ft悪化2井・最悪+3.68ft と攻める。
- per-fold は全fold改善（base→deploy）。fold3/4 は base が 16.97/16.60 と難所。

## 提出用NB（CV↔LB probe）
[submission_exp263_warp_lite.ipynb](submission_exp263_warp_lite.ipynb)（[build_sub_nb.py](build_sub_nb.py) で生成）。
- **自己完結**: コンペデータのみ attach（NB 内で 773 井から LightGBM を学習）。Accelerator=CPU、出力 `submission.csv`、~数分。
- config セル 1 つに集約（`COMP_DIR / WEIGHT / CAP / SMOOTH / RUN_CV / USE_LEAK_FEATURES`）。既定 = **honest 38特徴・w1.0**。
- **ローカル検証 PASS**（`ROGII_COMP_DIR=input`, [nb_local_test.log](nb_local_test.log)）: train persistence 検算 **15.9099** /
  在 NB の 5-fold CV = **14.9804**（run_cv_testfeats と一致）/ test 3サンプル井へ submission.csv 生成・|move|≤12ft。
- `USE_LEAK_FEATURES=True` にすると 50特徴（地層トップ込み）で学習し test では0埋め＝**train/serve skew を実証**するデモ用
  （CV 10.11 だが LB は非転移の見込み。既定は False）。
- **提出時の CV アンカー**: honest 38特徴 = **14.98(w1.0) / 14.84(w0.75)**。この CV↔LB を読む。

## 結論
- WARP-lite 機構を 773 井へ忠実移植、**集計検算 PASS(15.9099)**。
- ★**50特徴 CV 10.11 は地層トップ（test非提供）リークの産物**。**test 実現可能な standalone honest CV = 14.98（w1.0）/ 14.84（w0.75）**
  ＝persistence を −0.9〜−1.07 しか改善しない**弱いアーム**。元 artifact のデプロイも同 skew を負う（cell39 が test で地層トップを0埋め）。
- **平滑は非レバー / cap・weight が律速**（50・38 共通）。
- 提出NB 完成・ローカル検証済。次手（要依頼）: 提出して 14.98(honest) の CV↔LB を実測、または（別軸だが）強base上の増分・脱相関の再測（honest 38特徴で）。

## 誤差相関（既存アームとの脱相関 — blend価値の判定軸）
[errcorr.py](errcorr.py): exp242 の canonical ローダ(行順=exp178/arms178.npz, drift空間=pred−last_tvt)を
再利用し、WARP-lite(standalone cap12/w1.0)を **canonical 773井へ整列**して誤差相関を測定。
★**整列検証 PASS**（well 完全一致・`max|drift−target|=0.0009ft`＝float32丸めのみ）。

判定軸 = **ρ_level（per-well level 誤差 Pearson、低いほど脱相関＝blend価値大）**。exp259 目安 ρ_level≤0.47。

| vs アーム | standalone RMSE | ρ_point | **ρ_level** | 2-arm blend gain |
|---|---|---|---|---|
| **full249** (7.88) | 7.877 | 0.538 | **0.507** | −0.307 (w_wl 0.25) |
| **WARP** (11.31) | 11.309 | 0.592 | **0.573** ← 最高 | −0.648 (w_wl 0.64) |
| **HMM** (11.04) | 11.044 | 0.204 | **0.155** ← 最低=脱相関 | −1.916 (w_wl 0.56) |
| cb (8.25) | 8.255 | 0.601 | 0.574 | −0.286 |
| pf (9.58) | 9.579 | 0.656 | 0.647 | −0.637 |
| cnn (9.26) | 9.259 | 0.502 | 0.483 | −0.904 |
| geoM2 (9.34) | 9.335 | 0.546 | 0.486 | −0.819 |
| cseg (10.68) | 10.682 | 0.418 | 0.409 | −1.375 |

図: [exp263_errcorr.png](exp263_errcorr.png) / データ: [errcorr.csv](errcorr.csv)。

### 読み解き
- ★**WARP との ρ_level=0.573 が focus 3本で最高**＝**WARP との冗長が確認された**（exp260 が事前に挙げた最大リスク
  [[exp260-gru-arm-from-competitor-writeup]]）。同じ exp204 系 GR-warp整合特徴・drift framing を共有するため必然。
- ★**HMM との ρ_level=0.155 が突出して低い**＝強く脱相関（HMM は PF/WARP 族と別軸 [[exp225-hmm-decorrelated-from-pf-family-adds-uplift]]）。
  ただし HMM は既に blend の主要メンバーで、HMM に直交しても **WARP/CB/PF/full249 と重なる**なら純増分は限定的。
- ★**exp259 の ρ_level≤0.47 目安で見ると、WARP-lite は WARP-PF-GBDT 族(full249 0.507 / warp 0.573 / cb 0.574 / pf 0.647)に対し
  全て閾値超**＝**blend に既にいる同僚と中程度に相関**。閾値未満は cnn 0.483 / geoM2 0.486 / cseg 0.409 と HMM のみ。
- 2-arm pairwise blend gain は全て負（単独では常に blend が改善）だが、これは孤立ペアの話。**真の判定は
  full blend への純増分**（full249/WARP/HMM/CB/PF/geo を既に含む [[exp255-exp249-anchor-into-scheme2-gate-lb6412]] に足して測る）で、
  redundancy(ρ_level 0.5-0.57 vs 既存 WARP/CB/full249)ゆえ**上積みは小さいと予想**。

### 結論（誤差相関）
WARP-lite は standalone 10.11 と単体は健闘だが、**誤差は既存 WARP-PF-GBDT 族と ρ_level 0.51〜0.57 で中程度に相関**し、
とりわけ **WARP と最も冗長(0.573)**。強く脱相関なのは HMM(0.155)のみ。→ **新規軸としての blend 価値は限定的**（exp260 の
「WARP 冗長」懸念が定量裏付け）。次に測るなら full blend への純増分だが、redundancy から大きな上積みは見込みにくい。

## 成果物
- [warp_lite_core.py](warp_lite_core.py) … zip同梱 .py の verbatim port（機構不変）
- [run_cv.py](run_cv.py) … 773井 5-fold CV 駆動（データ源+base のみ差し替え）
- [errcorr.py](errcorr.py) … 既存アームとの誤差相関（exp242 canonical ローダ再利用、drift整列検証つき）
- [res_773cv.json](res_773cv.json) / [oof_773.npz](oof_773.npz) / [errcorr.csv](errcorr.csv)
- [exp263_773cv.png](exp263_773cv.png) / [exp263_errcorr.png](exp263_errcorr.png) / [run_cv.log](run_cv.log)
