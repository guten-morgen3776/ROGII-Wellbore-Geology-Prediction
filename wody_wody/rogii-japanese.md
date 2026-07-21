# wody_wody(新チームメイト)成果物 解説書 [日本語版]

作成日: 2026-07-21 / 対象: `wody_wody/` 配下すべて
出典: `rogii.md`(中文原文) `rogii-english.md`(英訳) + **`ROGII.rar` / `kaggle_infer_v3.1.rar` の実コード精読**

> 本書の書き分け:
> - 【W】= 本人の writeup に書かれている主張(数値は本人申告)
> - 【C】= こちらがソースコードを読んで**確認した事実**(writeup に無い/食い違う点を含む)
> - 【判断】= 我々のチーム(既存 exp 群)から見た評価・次手の提案

---

## 0. 3行サマリ

- 手法は **「typewell GR × 水平井 GR/幾何」を (T×H) の 2D 画像に組み、UNet で TVT の SDF(符号付き距離場)＋経路セグメンテーションを回帰し、Viterbi/argmin で TVT 経路を復号する」** という完全 CNN 系のアーム。我々の U2Net(exp137/140)や WARP(exp204/213)とは**表現も出力も違う第7の脱相関アーム候補**。
- 本人申告 CV は **10.2878 → 8.0**。効いたのは 1つ、**GRNoise 転移拡張**(他井の GR 残差を移植して合成井を4本作る)。他の細工(PFE/flip/savgol窓/bin offset)は合計で 10.29 まで。
- 成果物は**そのまま Kaggle で回せる状態**(5-fold の重み 5個 + 推論コード + manifest、推論 **約2分**)。ただしローカル CV 8.0 は **best-epoch on val 選択**が入っており、我々の honest CV とは**そのままでは比較できない**(→ §7 の注意点)。

---

## 1. フォルダに何が入っているか

```
wody_wody/
├── rogii.md                  … 本人の手法メモ(中文, 139行)
├── rogii-english.md          … その英訳(144行)
├── ROGII.rar        (3.0MB)  … 開発リポジトリ一式(コード + 学習/分析ノート)
└── kaggle_infer_v3.1.rar (306MB) … Kaggle 提出用バンドル(コード + 5fold重み)
```

### 1.1 `ROGII.rar` の中身(開発リポジトリ)

| パス | 行数 | 内容 |
|---|---:|---|
| `config/cnn_sdf_config.py` | 188 | **全ハイパラ**(画像サイズ・拡張・loss・PFE・MTP・DDPM 実験用まで) |
| `src/dataset.py` | 1240 | 特徴レジストリ / 画像化 / CV分割 / **GRNoiseAugDataset** ← 本体の要 |
| `src/model.py` | 519 | `GeoSteerNet` (UNetResNet+ASPP+SEブロック) / 学習GR相関 / loss |
| `src/train.py` | 722 | 学習ループ / **Viterbi復号** / 原解像度への写像 / OOF集計 |
| `src/infer.py` | 209 | テスト推論 → `submission.csv` |
| `src/pf_prior.py` | 172 | PF(粒子フィルタ)による TVT 事前分布(MTP 実験の名残) |
| `src/kaggle_env.py`, `code/setup_path.py` | 183/110 | Kaggle 上の sys.path/バンドル自動探索 |
| `notebook/cnn_sdf.ipynb` | — | **学習の入口**(`run_training_all_folds`) + 可視化 + 予測CSV出力 |
| `notebook/cnn_sdf_analyze.ipynb` | — | 難サンプル(RMSE>8ft)の SDF ヒートマップ解剖 |
| `notebook/physical_model.ipynb` | 2558 | **PF/beam セレクタ系の別系統**(我々の exp163 相当。§8参照) |
| `scripts/*.py` | — | PFE の TVT マージン統計 / GRNoise donor 再現 / Kaggle バンドル作成 |

### 1.2 `kaggle_infer_v3.1.rar` の中身(提出バンドル)

```
kaggle_infer_v3.1/
├── run_infer.py            … これ1本叩けば submission.csv が出る
├── manifest.json           … version v3.1 / checkpoint=best / 各重みのsha256
├── code/{config,src,setup_path.py}   … ★ ROGII.rar の同名ファイルと bit 一致(diff確認済)
└── weights/fold_{0..4}_best.pth      … 各 65,885,597 B ≒ 16.4M params (fp32)
```

【C】`code/` 側と開発リポジトリ側の `dataset.py / model.py / train.py / infer.py / config` は **完全同一**。つまり **バンドルを読めば学習コードもそのまま読める**(再学習も可能)。
【C】重みは 2026-07-19〜20 生成、`manifest.json` の `history_tvt_input_mode=legacy_cross`(ただし後述のとおり Config 側で history チャネルは OFF なので実効的に不使用)。

---

## 2. 手法の全体像

```
                      ┌──────────────── typewell(垂直井) ────────────────┐
                      │ TVT を 0.5ft 刻みに再サンプル → GR 列 (T=272行)   │
                      └───────────────────────┬─────────────────────────┘
                                              │ 行 = TVT (地質的縦位置)
  水平井 (MD 1ft刻み)                          ▼
  GR / X / Y / Z / MD  ──24点で bin──►  列 = MD (H=520列, 内 93列が PS 以前)
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    │  12ch の (T×H) 画像を組む                          │
                    │   t_gr / h_gr(アフィン較正) / gr_diff              │
                    │   dz,dx,dy,dmd (PS相対) / sin,cos dip / sin,cos dir│
                    │   + 学習GR相関 (1D dilated CNN の cosine 類似度)    │
                    └─────────────────────────┬─────────────────────────┘
                                              ▼
                        UNetResNet(4段) + ASPP + デコーダ4段
                                              │
                       ┌──────────────────────┴──────────────────────┐
                       ▼                                             ▼
              ch0: SDF = (h_tvt - t_tvt)/40                  ch1: 経路セグ logits
              (ゼロ交差＝真の TVT 行)                        (GTライン, 太さ3, AA)
                       └──────────────────────┬──────────────────────┘
                                              ▼
                    復号: argmin_t |SDF|  (現状こちらが強い)
                          or Viterbi(cost=|sdf|-1.0*seg_prob + 0.1*|Δrow|)
                                              ▼
                      行index → TVT値 → 1ft 原解像度に線形補間 → submission
```

**要点**: この定式化は「**GR マッチングを 2D 画像上の経路探索問題に変換**」したもの。列ごとに「typewell のどの深さ(TVT)に今いるか」を当てる問題で、SDF のゼロ交差が答え。我々の PF/HMM が確率的に解いている対応付けを、CNN が画像として直接解いている。

---

## 3. データ表現(ここが一番の設計)

### 3.1 画像サイズ 272 × 520

| 軸 | 設定 | 物理的意味 |
|---|---|---|
| **T(行)=272** | `T_H=128` + `T_F=144`、typewell を **0.5ft/行**に再サンプル | PS 点の TVT を **行127** に固定。表現できる TVT レンジは **PS±約64/72 ft** |
| **H(列)=520** | `H_SIZE_ORIGINAL=12480` / `H_S=24` | **1列=24ft**。`H_H=93` 列(=2232ft)が PS 以前の履歴、`H_F=427` 列(=10248ft)が予測ゾーン |

【C】**T 窓が ±64/72ft しかない**のは重要な構造的制約。`SDF_CLIP`=±120ft より窓のほうが狭いので、**PS から 64ft 以上ずれる井は原理的に当てられない**(断層ステップの大きい井、我々の memory `data-tvt-contains-fault-steps` の 188井群の一部が該当しうる)。
【C】縦分解能 0.5ft・横分解能 24ft。復号は行インデックス(整数)なので **予測は 0.5ft 量子化**(RMSE 寄与 ≒ 0.14ft、無視可)。横は 24ft 刻み予測を 1ft へ線形補間(`map_h_to_original`、bin中心の半 bin オフセットまで丁寧に処理し、PS 点に既知 TVT のノットを追加している)。

### 3.2 チャネル構成(実装確定値: 12ch)

| # | 名前 | 中身 |
|---|---|---|
| 0 | `t_gr` | typewell GR を行方向にブロードキャスト |
| 1 | `h_gr` | **アフィン較正済み** 水平井 GR を列方向にブロードキャスト |
| 2 | `gr_diff` | `t_gr - h_gr` 【W】主力だが「偽の稜線が多すぎる」 |
| 3-5 | `dz, dx, dy` | **PS 点相対**の座標差(生の Z/X/Y より良い) |
| 6-7 | `sin_dip, cos_dip` | MD–Z 面の単位接線 |
| 8-9 | `sin_dir, cos_dir` | 平面(X–Y)の進行方向単位接線 |
| 10 | `dmd` | PS 相対 MD |
| 11 | `correlation` | **学習 GR 相関**(§5.1) |

【W】井斜/方位(dip/dir)の寄与は大きく、**アブレーションで CV 12 → 10**。
【W】履歴 TVT を画像チャネルに入れるのは**有害**(履歴で過学習してショートカットする) → `USE_HISTORY_IN_BACKBONE=False`。【C】コードでも OFF を確認。

**GR のアフィン較正**【C】: PS 以前の既知区間で `h_gr ≒ a·interp(TVT→typewell GR) + b` を共分散で解き、`h_gr ← (h_gr − b)/a` で **typewell スケールに載せ替える**。これは我々の言う「レベル登録/装置差較正」に相当(exp142/exp157 の TLS 議論と同じ土俵)。較正点が20点未満なら a=1,b=0 にフォールバック。

【C】細かいが**実装上の非対称**: `gr_diff` は instance_norm **前**の生スケール(較正後 API 単位)で作られ、正規化されずに画像へ連結される(`t_gr`/`h_gr` の方は instance_norm 済み)。分析ノートのコメント「normed(t_gr) - normed(h_gr)」は現行コードとは不一致。直後に BN があるので致命ではないが、意図的かは要確認。

### 3.3 ラベル

- `sdf = clip((h_tvt[列] − t_tvt[行]) / 40, ±3.0)` … ±120ft 相当でクリップ
- `label` = GT 経路を `cv2.line(..., thickness=3, LINE_AA)` で描いたアンチエイリアス線(セグメンテーション用)
- `matched_idx` = 列ごとの最近傍 TVT 行(復号評価/可視化用。損失には未使用)

---

## 4. データ拡張 ★ここが本丸

| 拡張 | 適用 | 内容 | 【C】実装の実際 |
|---|---|---|---|
| **PFE** | train | 疑似 PS を**履歴側へランダム移動** | 確率 0.75。候補は「TVT > ps_tvt − 40ft」かつ 疑似PS前に≥800点、後に≥1500点 |
| H-flip | train | H 軸を丸ごと反転(mask/label/prebin フラグも同期) | 確率 0.5 |
| Savgol 窓 | train | 窓幅を `[5,31)` からランダム | **さらに 50% の確率で savgol 自体を掛けない** |
| Bin offset | train | 24点 bin 内のどの点を採るかランダム | val/test は bin 平均 |
| **GRNoise** | train | **他井の GR 残差を移植**した合成井を `N_SYNTH=4` 本追加 | 学習データが **5倍**(619→3095井/epoch) |

### 4.1 PFE (Predicting From Earlier)

【W】PS を履歴側にずらすのは**効果大**。未来側にずらすのは**無効**。
【判断】これは我々の exp261「prefix-cut on WARP = NO-GO」と表面上ぶつかる。ただし本実装は「TVT が PS から 40ft 以内」「履歴800点/未来1500点を保証」という**条件付きの疑似PS**であり、無条件な prefix 切りではない。WARP で再挑戦するならこの条件付き版で。

### 4.2 GRNoise 転移拡張(CV 10.29 → 8.0 の主因)

考え方【W】:
1. 各訓練井で **GT TVT を使って** typewell GR を内挿 → `gr_sim`(その井の「理想的な GR」)
2. `gr_noise = gr_obs − gr_sim` を見ると、**白色ノイズではなく大きく構造化**している
3. DDPM でこのノイズを合成しようとした → **失敗**
4. そこで最も素朴な方法: **別の訓練井 C のノイズをそのまま借りる**
   `h_gr合成 = gr_sim(自井A) + gr_noise(他井C)`(未来区間のみ差し替え、他の特徴は不変)

【C】実装の精度は高い:
- ノイズは **TVT 軸でソートして保持**し、A の TVT グリッドへ内挿して移植(MD ではなく **TVT 整合**での転移)
- 差し替えは `future_only=True` で PS 以降のみ、履歴は本物のまま
- **binning 前の高解像度 GR (`h_gr_prebin`) も同じ合成で作り直す** → 学習GR相関エンコーダにも合成波形が届く
- donor は `random`(`knn` で地理的近傍に限定するオプションもあるが既定は random)、同一井の4本は互いに異なる donor

【判断】**これは我々が一度 NO-GO を出した「合成データ」(memory: `synthetic-data-nogo-both-uses`)とは別物**。ゼロから GR を生成するのではなく、**「幾何と typewell は自井のまま、GR 残差だけ他井から借りる」**という残差転移。−2.3ft は我々のどの単発レバーより大きい。**WARP / U2Net にそのまま移植して A/B する価値が最も高い1個**。

---

## 5. モデル

### 5.1 学習 GR 相関 (Learned GR Correlation)

【W】動機: 単点 GR は多解。局所波形のほうが識別力がある(= `gr_diff` の偽稜線対策)。
【C】実装:
- `GRDescriptorEncoder` = 1D dilated CNN(k7 → k5/d2 → k3/d4, GroupNorm+GELU, embed=64)
- **T と H で重みを共有しない**(TVT 軸と MD 軸は物理スケールが違うため)
- H 側は **binning 前の生解像度**で記述子を作り、その後 dataset と**完全に同じ** pad/truncate・H_S・offset・mean/flip 規則で pool(`_reduce_prebin_segment`/`_fit_segment` で厳密に再現)
- 出力 = cosine 類似度 (B,T,H) を 12ch 目として連結
- 【W】CV **−0.2〜−0.3 ft**

【判断】我々の exp073/074(GR マッチ天井)、exp122(ΔGR 谷は非一意)で「点マッチは非一意」と結論した部分に、**学習された局所ディスクリプタ**で答えている。exp204 WARP の cross-attn(GRキーruler参照, exp251)と発想が近い。

### 5.2 バックボーン

- `UNetResNet`: stem(32) → 4段 ResBlock+SE(64/128/256/512, stride2) → **ASPP**(dilation 1/4/8/12 + global pool) → UpBlock ×4 → head
- Dropout2d を ASPP 0.20 / decoder 0.20 / encoder深部 0.15 / head 0.15 に配置
- 出力 head: 2ch → [0]=SDF(±3.0 clamp) / [1]=seg logits
- 約 **16.4M params**

### 5.3 損失

```
loss = sdf_loss + 5.0 * seg_loss
sdf_loss = Σ w·(MSE + 0.5·L1) / Σ w ,  w = exp(-2.0·|sdf_true|) + 1e-3   … 未来区間のみ
seg_loss = 0.1·BCE(pos_weight=20) + 0.9·soft-Dice                        … 全区間
```
- `w = exp(-γ|s_true|)`: **ゼロ帯(真の境界近傍)に指数的に重みを集中**。SDF 回帰で経路精度を出す肝。
- 【C】**writeup と実装が食い違う点**: writeup は「Focal Tversky (α=0.1, β=0.9) で一部 fold が 0.5ft 改善、目下チューニング中」とあるが、**バンドル v3.1 のコードは素の soft-Dice**(Tversky 未実装)。→ **v3.1 の重みには Tversky は入っていない**。本人に確認すべき差分。

### 5.4 復号

- **argmin**: `t*(h) = argmin_t |sdf(t,h)|` … 【W】現状こちらが強い。【C】**チェックポイント選択指標も argmin RMSE**。
- **Viterbi**: `cost = |sdf| − 1.0·seg_prob`、遷移ペナルティ `0.10·|Δrow|`、**PS 点(行127, 列92)を始点に固定**して未来区間のみ DP。
- 【C】**推論スクリプト `infer.py` の既定は `decode="viterbi"`**。学習時の選択指標(argmin)と提出時の復号(viterbi)が食い違っている。`run_inference(decode="argmin")` の A/B は**やる価値あり**(1行で切替可能)。

---

## 6. CV 設計と学習設定

【W】**井の (X,Y) を k-means でクラスタ化 → StratifiedGroupKFold**。LB では random k-fold より良い。
【C】実装: `KMeans(n_clusters=5, random_state=5)` を XY 重心の標準化座標に → `StratifiedGroupKFold(shuffle=False)` で **stratify=地理クラスタ, groups=typewell GR のMD5ハッシュ**。
→ **同一 typewell の井が train/val に跨らない**(リーク防止)+ **各 fold に5地理クラスタが均等**。ノート実測で fold ごと n_val=154/155、val 内 typewell グループ 144〜152。

【判断】我々の memory `exp112/113`(typewell グループ = 地理的に密集した同一フィールド)と完全に整合。**我々の 773 fold map とは分割が違う**ので、ブレンド重みを詰めるなら**同一 fold map で OOF を取り直す**必要がある(§9)。

学習設定【C】: AdamW `lr=5e-4`, wd 1e-4, CosineAnnealing(T_max=60), **60 epoch**, batch 8, AMP, grad clip 1.0, seed 2026, `deterministic=True`。early stop は argmin RMSE が 40 eval 改善なしで打ち切り(実質ほぼ 60 epoch 完走)。**best = val argmin RMSE 最良 epoch を保存**。

推論【C】: 5 fold の **sdf と seg を平均してから**復号(予測 TVT の平均ではない=より自然)。真の PS・bin 平均・拡張なし。【W】オンライン採点 **約2分**。

---

## 7. コードを読んで判明した注意点(★重要)

| # | 事項 | 影響 |
|---|---|---|
| ★1 | **CV 8.0 は「val で best epoch を選んだ」値** | 我々の honest CV(固定epoch/終盤平均)と**直接比較不可**。memory `best-over-epochs-is-selection-bias` / `exp210` の通り、この選択は LB へ転移しないことがある。**真の実力は 8.0 より悪い**はず。比較するなら「最終 epoch の OOF」または「終盤20ep平均」を出してもらう |
| ★2 | **savgol が train と val/test で非対称** | `_build_sample` は val/test で `apply_savgol=None → False`。**推論時は生 GR**(bin平均の平滑のみ)。train は 50% の確率で savgol 適用。意図的なら「窓ランダム化＝ロバスト化」で説明可能だが、**推論側も savgol する/しない の A/B は無料で試せるレバー** |
| ★3 | 学習の選択指標=argmin、提出の復号=viterbi | どちらが本当に強いか未検証のまま提出されている可能性。`decode` 切替 A/B 推奨 |
| ★4 | writeup の Focal Tversky は**未実装** | v3.1 重みには入っていない。「α0.1/β0.9 で 0.5ft 改善」は別ブランチの話 |
| ★5 | T 窓が PS±64/72ft | 大きな断層ステップ井は構造的に当たらない。worst 井の解剖でここが効いていないか確認価値あり |
| ★6 | GRNoise は **GT TVT を使う** | 訓練井限定なので**リークではない**(正当)。ただし「GT TVT で作った理想 GR」に対する残差を学ぶので、**未来の GR 分布が理想＋他井ノイズに置き換わる**。テスト分布との乖離が LB 差になりうる |
| ★7 | `physical_model.ipynb` の PF セレクタは**別系統** | CNN 本線とは独立。我々の exp163/169 と重複領域(§8) |

---

## 8. `physical_model.ipynb`(PF/beam セレクタ)について

【C】中身は公開 NB 系の **PF(粒子フィルタ) + beam + hold(persistence)** を井の特徴で使い分けるセレクタ。実測:

- 773 井 pooled RMSE **10.5335**(セレクタ版)
- 井別最適重みの oracle(154 valid) **10.3298** に対し、Ridge メタ予測器 12.6697 / RF 12.7301 / 一様 12.8434
  → **「井ごとに最適な PF 変種を特徴から当てる」は oracle に遠く及ばない**
- 決定木で単一最良モデルを分類 → train acc 0.125(＝ほぼ当たらない)

【判断】これは我々が exp163(selector 分解)/exp188-189(leak-free 選択は 0% 回収)で**既に通った道**で、結論も一致している(**選択は当てられない、効くのは混合**)。**この系統に追加投資する必要はない**。彼の価値は CNN-SDF 本線にある。

---

## 9. 我々のチームへの示唆と次手(優先度順)

### 🥇 1. GRNoise 転移拡張を WARP / U2Net に移植する
- 効果量が破格(本人申告 −2.3ft)、かつ**アーキ非依存**の純データ拡張。
- 我々の memory では「合成データ NO-GO」だが、**それはゼロから GR を生成する話**。本手法は「自井の幾何 + 自井の typewell + 他井の GR 残差」。**別物として再検証すべき**。
- 実装コスト小: `GRNoiseAugDataset._compute_noise` / `_apply_noise_aug`(dataset.py L1016-1241)をそのまま移植可能。
- 注意: memory `warp-ab-variance-floor` の通り WARP は fold間 sd 1.57。**単発 run で判断しない**。5-fold + multi-seed で。

### 🥈 2. アームとしてブレンドに入れる(脱相関の追加)
- memory `blend-gains-come-from-decorrelation-not-arm-polish`: **脱相関追加は 91% 転移**、既存アーム磨きは 3.3%。
- 表現(2D マッチング画像)・出力(SDF場)・復号(Viterbi)いずれも我々の 6 アーム(PF/HMM/CB/full249/WARP/U2Net)と異なる → **相関は低い公算大**。
- **必要なもの(teammate への依頼リスト)**:
  1. 773 井すべての **OOF 予測 TVT**(彼の `cnn_sdf.ipynb` cell6 の `predictions_train.csv` 形式でよい。ただし **fold の val 井のみのモデルで出した OOF** であること)
  2. `cv_per_well_rmse.csv`(井別 SE と n_future_pts)
  3. **最終 epoch(または終盤平均)版**の OOF もあわせて(★1 のバイアス除去)
  4. 可能なら**我々の正準 fold map での再学習**(重み最適化を honest にするため)
- 我々側の作業: `ρ_level`(井別レベル誤差の相関)を **blend に実際に居る同僚**と測る(memory の教訓通り、差替対象と比べない)。

### 🥉 3. 無料の A/B(彼のバンドルのまま回せる)
- `run_inference(decode="argmin")` vs `"viterbi"` … LB 実測差
- 推論時 savgol の有無(★2)
- fold サブセット平均(5fold 全部 vs 良い fold のみ)

### 4. 我々の知見を彼に返す
- **public LB は固定 52 井で予測可能**(memory `exp236`)→ 彼のアーム LB をアンカーにすれば ±0.09 で予測できる。
- **UK 族を全井特徴にすると public が死ぬ**(exp248/250)→ 彼が今後 kriging 系事前を足すときの警告。
- **best-epoch 選択のバイアス**(★1)と **EMA は測定器**(memory `ema-as-measurement-instrument`)。
- T 窓 ±64/72ft と**断層ステップ井 188井(24%)**の存在(memory `data-tvt-contains-fault-steps`)。

---

## 10. 再現手順

### 10.1 Kaggle で推論だけ回す(最短)

```python
# ① kaggle_infer_v3.1 を Kaggle Dataset としてアップロード(weights 込み ~306MB)
# ② ノートブックで:
import importlib.util
from pathlib import Path
setup_file = next(Path("/kaggle/input").rglob("setup_path.py"))
spec = importlib.util.spec_from_file_location("rogii_setup", setup_file)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
bundle, code_root = mod.discover_and_install()

from src.infer import run_inference
run_inference(model_dir=bundle / "weights")        # → submission.csv (約2分)
# run_inference(model_dir=bundle/"weights", decode="argmin")  # ← A/B用
```
- コンペデータは `/kaggle/input/competitions/rogii-wellbore-geology-prediction` から自動解決(`_resolve_competition_root`)。
- 【注意】我々の CLAUDE.md 規約(パスは冒頭1セルに集約)に合わせるなら、`_resolve_competition_root` と `rglob` 探索を**明示パス変数に差し替える**パッチを当ててから提出 NB に組み込むこと。

### 10.2 ローカル/自環境で学習し直す

```bash
# データを ROGII/data/raw/rogii-wellbore-geology-prediction/{train,test} に配置
# notebook/cnn_sdf.ipynb を開いて:
run_training_all_folds(OUT_DIR)   # 5 fold × 60 epoch、GRNoiseAug で 1 epoch = 3095 サンプル
```
- 出力: `fold_{k}_best.pth` / `fold_{k}_last.pth` / `fold_{k}_log.csv` / `fold_{k}_val_rmse.csv` / `cv_scores.csv`(OOF の argmin/viterbi 両方)
- `cv_scores.csv` に **pooled OOF RMSE** が出るので、**これを見せてもらうのが最速**。
- 【注意】`cnn_sdf.ipynb` cell2 は `build_input_image(batch, device)` を **3値** で受けており現行シグネチャ(2値)と不一致 → そのセルは古い。学習セル(cell4)は問題なし。
- 我々の Mac(M5, GPUなし)では現実的でない。学習は Kaggle か彼の環境で。

---

## 11. 用語対応表(彼の語彙 ↔ 我々の語彙)

| wody_wody | 我々 | 備考 |
|---|---|---|
| SDF field / ゼロ交差 | TVT 経路の対応付け | PF の粒子重み分布に相当する決定論版 |
| path segmentation | 経路の 2値マスク | Viterbi の観測項に使用 |
| GRNoise 転移 | (該当なし) | **新規。最重要** |
| PFE | prefix-cut 拡張 | exp261 で NO-GO 判定したが**条件付き版**は未検証 |
| 学習 GR 相関 | GR ディスクリプタ照合 | exp073/074/122 の非一意性への回答 |
| geo k-means CV | 773 井 5-fold(fold map 違い) | ブレンド前に統一が必要 |
| affine GR calib | レベル登録 / 装置差較正 | exp142(TLS=1.0), exp157 |
| beam / pf_scale セレクタ | exp163/169 selector | **既に踏破済み、追加投資不要** |

---

## 付録: 主要ハイパーパラメータ一覧(`config/cnn_sdf_config.py` 実値)

```
画像       T_SIZE=272 (T_H=128 + T_F=144, 0.5ft/行)
           H_SIZE=520 (H_H=93 + H_F=427, H_S=24)
GR平滑     H_GR_FILTER=(5,31)  ※train のみランダム窓・50%適用
SDF        TVT_DIFF_SCALE=40.0, SDF_TVT_RANGE_FT=120.0 → SDF_CLIP=±3.0
loss       SDF_LOSS_GAMMA=2.0, L1_WEIGHT=0.5, FUTURE_ONLY=True
           SEG_LOSS_WEIGHT=5, SEG_DICE_WEIGHT=0.9, BCE_POS_WEIGHT=20, LINE_THICKNESS=3
           SEG_VITERBI_WEIGHT=1(復号時), transition_penalty=0.10
拡張       H_FLIP_PROB=0.5
           GR_NOISE_AUG=True, N_SYNTH=4, DONOR="random", FUTURE_ONLY=True
           USE_PFE_TRAIN=True, PFE_PROB=0.75, TVT_SHIFT_THRESHOLD=40,
           MIN_HISTORY_ORIG=800, MIN_FUTURE_ORIG=1500
モデル     USE_LEARNED_CORRELATION=True (embed 64), USE_GR_DIFF_INPUT=True
           USE_HISTORY_IN_BACKBONE=False, USE_HISTORY_IN_HEAD=False, COORD_ENCODING=False
           Dropout2d: ASPP .20 / decoder .20 / encoder深部 .15 / head .15
学習       LR=5e-4(AdamW, wd1e-4, Cosine), EPOCHS=60, BATCH=8, SEED=2026, DETERMINISTIC
CV         geo_kmeans (KMeans seed=5, k=5) + StratifiedGroupKFold(groups=typewell hash), N_FOLDS=5
未使用     MTP_*(K=8 混合軌跡) / DDPM_*(ノイズ生成、本人談「失敗」) は本線に未接続
```
