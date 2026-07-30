# exp264 — wody_wody CNN-SDF アームのローカル移植・773 CV・既存アームとの誤差相関

**日付**: 2026-07-21
**対象**: `wody_wody/`(新チームメイトの成果、解説は [wody_wody/rogii-japanese.md](../../wody_wody/rogii-japanese.md))
**目的**: (1) ローカルで動かせる形に移植 → (2) 773 井 honest CV を我々のハーネスで実測 → (3) full249 / HMM / WARP との誤差相関を測り、blend アームとしての価値を判定する。

---

## 0. 結論(先に)

| 項目 | 結果 |
|---|---|
| **773 OOF CV** | **8.0830 ft**(argmin 復号)/ 8.1946 ft(Viterbi 復号) |
| 単体順位 | full249 7.8770 に次ぐ **単体2位**。cb 8.2548 / cnn(U2Net) 9.2589 / warp 10.89 / hmm 11.04 を上回る |
| **ρ_level vs full249** | **0.516**(cnn 0.81 / cb 0.78 / pf 0.76 と比べて**際立って低い**) |
| ρ_level vs hmm / warp | **0.306** / 0.421(warp_ms 0.492) |
| **blend 利得** | exp249 3-arm 7.5171 → **6.8110**(**−0.706 ft**, w(exp264)=0.433, 井 out-of-bag bootstrap P=1.000) |
| リーク | **無し**(評価ゾーンの真値を破壊しても予測は bit 不変。陰性対照つき実測、→ §6.1) |
| 楽観耐性 | 誤差 λ 倍なら 13.8ft まで、井別 level ノイズ +4ft でも **−0.53 の利得が残る**(→ §6.4/6.6) |
| ⚠️ テール集中 | 利得の 87.5% は上位50井(6.5%)由来、213井(27.6%)は悪化。**52井模擬で P(改善)=0.913、最悪5%で +0.16**(→ §6.5) |
| 🔴 最大の留保 | この OOF は **best-epoch on val 選択済み**チェックポイントによるもの。**楽観バイアスが未定量**(→ §7) |
| ★**実測 public LB** | **argmin 6.3 / viterbi 6.943**(2026-07-22 本人から共有)。**単体で team blend 最良 6.385 を上回る** → §0.1 |

---

## 0.1 ★実測 public LB(2026-07-22 追記)

本人から共有された実測値:

| 復号 | 773 CV(こちらで再現) | **public LB** | LB − CV |
|---|---|---|---|
| **argmin** | 8.0830 | **6.3**(有効数字2桁) | **≈ −1.78** |
| viterbi | 8.1946 | **6.943** | −1.25 |

**これは3つの意味で重い**:

1. **単体アームとして LB 最良**。full249 7.093 / HMM 8.604 / WARP 9.422 を大きく上回るだけでなく、
   **team の blend 最良([[exp262-hmm-sg-pass-lb-6385]] の 6.385)すら単体で上回っている**。
2. **CV 順位と LB 順位が逆転している**。CV では full249 7.877 < SDF 8.083 なのに、LB では SDF 6.3 < full249 7.093。
   gap −1.78 は HMM(−2.44)/WARP(−1.89)に次ぐ大きさで、**public 52井がこのアームに強く favorable**。
   → **アームの採否を CV だけで決める危険**の実例([[exp185-favorable-blend-uk-removal]] の逆版)。
3. **復号方式の差が CV の約6倍に拡大**。CV は argmin−viterbi = −0.111 だったが、**LB では −0.643**。
   §3 で「1行で取れる無料の改善」と書いたものが、実際には **0.6 級**だった。
   [exp265](../exp265/README.md) の提出NB は `SDF_DECODE="argmin"` を明示済み。

**含意**: [exp265](../exp265/README.md) の 4-arm 重み(w_SDF=0.40)は **この LB anchor を知る前に CV だけで決めたもの**。
LB 基準では **w_SDF をもっと上げる方が良い可能性が高い**(SDF の LB−CV gap が他アームより大きいため)。
ただし CV 上は 0.40 付近が最適なので、**CV 最適版と LB 寄せ版の 2 本を出して比べる**のが筋。

**判定**: 🟢 **これまでで最も強い脱相関アーム候補**。「強い(単体8.08)のに既存と相関が低い(0.52)」という組み合わせは我々のアーム群に前例がない([[blend-gains-come-from-decorrelation-not-arm-polish]] の理屈でそのまま利得になる)。ただし楽観分の割引が必要なので、**次手は本人に「最終 epoch(または終盤平均)の OOF」を依頼すること**。

---

## 1. 何を移植したか

```
EXP/exp264/
├── port/                    … wody_wody/kaggle_infer_v3.1/code/ の複製 + パッチ2箇所のみ
│   ├── config/cnn_sdf_config.py
│   └── src/{dataset,model,train,infer,seed,kaggle_env}.py   ← 完全に無改変
├── build_folds.py           … STEP1: geo-kmeans fold 分割の再構成 + fingerprint 検証
├── run_oof.py               … STEP2: 5 fold × 773 井の推論(OOF + 総当たり行列)
├── eval_cv.py               … STEP3: pooled CV 集計 + persistence 検算
├── corr_arms.py             … STEP4: 既存 12 アームとの誤差相関 + blend
├── analyze_extra.py         … STEP5: level/swing 分解・救済構造・図
├── folds.json / oof_preds.npz / oof_per_well.csv / matrix_per_well.csv
├── arm264_canonical.npz     … ★正準行順(exp178/exp242 と同一)の drift 空間 OOF = 他 exp から使える形
├── errcorr_*.csv / blend_gain.csv / corr_results.json / cv_summary.json / level_swing.json
└── exp264_cv_overview.png / exp264_errcorr.png / exp264_level_scatter.png
```

**パッチは2箇所だけ**(それ以外は 1 文字も変えていない):

1. `_resolve_competition_root()` に `ROGII_COMP_DIR` 環境変数を最優先候補として追加(ローカル `input/` を読ませるため)
2. `Config.DEVICE` に MPS 分岐を追加(`cuda → mps → cpu`)

学習は移植していない(**推論のみ**)。同梱の 5 fold 重み `fold_{0..4}_best.pth`(各 16.4M params)をそのまま使う。

### 環境メモ
- py3.12.8 / torch 2.13.0 / **MPS**、`opencv-python-headless` を新規インストール(dataset がラベル生成に `cv2.line` を使うため。推論結果には影響しない)
- **MPS ↔ CPU で予測が bit 一致**(4 井で max|Δ| = 0.000000 ft)。復号が行インデックスに量子化されるため、浮動小数の実現差は消える
  → [[pf-gpu-cpu-not-equivalent-as-features]] のようなエンジン差問題は**このアームには無い**
- 773 井 × 5 モデル(=3865 forward)で **3.9 分**(0.30 s/井)。OOF だけなら 1 分弱

---

## 2. STEP1 — fold 分割の再構成(ここが最大の関門)

彼の CV は `KMeans(k=5, seed=5)` on XY 重心 → `StratifiedGroupKFold(stratify=地理クラスタ, groups=typewell GR の md5)`。
**分割を1井でも取り違えると「その井を学習に使ったモデル」で OOF を測ることになり、CV が偽物になる**ので、
本人ノート(cnn_sdf.ipynb cell4)の出力を fingerprint として突き合わせた:

```
 fold  n_train  n_val  n_typewell_groups_val  n_geo_clusters_val
    0      619    154                    144                   5   ← 144 という半端な値まで一致
    1      618    155                    152                   5
    2      618    155                    152                   5
    3      618    155                    152                   5
    4      619    154                    152                   5
FINGERPRINT MATCH: True
```

さらに **5 モデル × 773 井の総当たり**で実証的にも確認した:

| | RMSE(argmin) |
|---|---|
| 自分の fold のモデル(= OOF, その井は未学習) | **5.814 ft** |
| 他 fold のモデル(= その井を学習に使用) | **2.750 ft** |
| 自 fold の方が悪い井の割合 | **91.2%** |

train/val gap **+3.07 ft** は非常に大きい(=訓練井をかなり覚えている)が、**分割再構成が正しいこと**の強い証拠。

---

## 3. STEP2/3 — 773 CV

ハーネス検算: **flat persistence = 15.9099**(exp001 と完全一致、n=3,783,989)→ 評価ゾーン定義・集計は公式 773 CV と同一。

```
OOF pooled RMSE  argmin  8.0830 ft   95%CI [7.333, 8.870]
                 viterbi 8.1946 ft   95%CI [7.439, 9.016]
井別 median 4.12 / p75 7.14 / p90 12.03 / p95 15.85 / p99 31.75 / max 44.2
worst5%(39井) が SSE の 50.9% を占める     ← 我々の PF と同じ重テール構造([[exp135-simple-pf-per-well-distribution]] の 51% と一致)
fold 別 pooled: f0 8.53 / f1 7.51 / f2 7.20 / f3 9.06 / f4 7.97
```

- 本人申告の **CV ≈ 8.0 を再現**(8.0830)。writeup の数値は誇張ではなかった。
- **argmin(8.083) < Viterbi(8.195)**。ところが提出コード `src/infer.py` の**既定復号は Viterbi**。
  → **`run_inference(decode="argmin")` にするだけで −0.11 ft**。1 行で取れる無料の改善。

### level / swing 分解(我々の標準語彙)

| arm | RMSE | level | swing | level 寄与 |
|---|---|---|---|---|
| **exp264** | 8.0830 | 5.9009 | 5.5240 | 53.3% |
| full249 | 7.8770 | 5.8337 | 5.2929 | 54.8% |
| cb | 8.2548 | 6.2902 | 5.3457 | 58.1% |
| cnn (U2Net) | 9.2589 | 6.8126 | 6.2702 | 54.1% |
| warp_ms | 10.8941 | 8.8246 | 6.3880 | 65.6% |
| hmm | 11.0444 | 8.6219 | 6.9023 | 60.9% |

exp264 は full249 と**ほぼ同じ level/swing バランス**。WARP のような「level 偏重(66%)」ではない。

---

## 4. STEP4 — 既存アームとの誤差相関 ★本題

正準ローダは `EXP/exp242/correlate.py::load_arms()` をそのまま再利用(12 アーム、canonical 行順、well 順 assert つき)。
exp264 は `(pred − true) + target` で drift 空間に変換して 13 番目のアームとして接続した。

### ρ(exp264_argmin, 各アーム)

| arm | ρ_level | ρ_point | standalone |
|---|---|---|---|
| **full249** | **0.516** | 0.511 | 7.8770 |
| cb (CatBoost) | 0.483 | 0.489 | 8.2548 |
| pf (winner211) | 0.521 | 0.497 | 9.5789 |
| **cnn (U2Net refined31)** | **0.473** | 0.461 | 9.2589 |
| cseg | 0.455 | 0.424 | 10.6819 |
| **warp (exp207)** | **0.421** | 0.428 | 11.3089 |
| warp_ms (exp229 S=3) | 0.492 | 0.486 | 10.8941 |
| warp_film (exp253) | 0.480 | 0.466 | 10.9135 |
| **hmm (exp223)** | **0.306** | 0.309 | 11.0444 |
| geoM2 | 0.348 | 0.390 | 9.3354 |
| uk | 0.406 | 0.420 | 10.6218 |

**読み方**: 既存の「強いアーム」同士は互いに 0.65〜0.81(full249–cnn 0.81, full249–cb 0.78, full249–pf 0.76)で固まっている。
exp264 は**単体 8.08 という強さを持ちながら full249 と 0.52** しかない。
参考(exp259 記録): full249–warp 0.5496 / full249–hmm 0.4717 / warp–hmm 0.2465。
→ **exp264 は「full249 と WARP の中間くらいに脱相関していて、しかも WARP より 2.8 ft 強い」**という位置づけ。

同じ CNN でも我々の U2Net(cnn)とは **0.473** しかない。**表現(2Dマッチング画像+SDF)が本質的に違う**ことの裏付けで、「CNN だからどうせ U2Net と同じ」ではない。

### blend 価値

ソルバ検算 [G3]: exp259 記録の 3-arm(full249+warp_ms+hmm)= 7.5173 を **7.5171 で再現**(SLSQP と grid の差 0.0006)
→ [[simplex-grid-must-be-cross-checked-with-slsqp]] のゲートを通過。

| base | base RMSE | +exp264 | gain | w(exp264) |
|---|---|---|---|---|
| full249 | 7.8770 | **6.9332** | **−0.944** | 0.474 |
| full249+hmm | 7.6363 | 6.8154 | −0.821 | 0.444 |
| **full249+warp_ms+hmm (=exp249 3arm)** | 7.5171 | **6.8110** | **−0.706** | 0.433 |
| full249+warp_ms+hmm+cseg | 7.5144 | 6.8110 | −0.703 | 0.433 |
| full249+warp+hmm | 7.4697 | 6.7888 | −0.681 | 0.420 |
| full249+cb+warp_ms+hmm | 7.3851 | 6.7473 | −0.638 | 0.413 |

- 井単位 bootstrap(300 回、各リサンプルで重み再最適化): **P(4arm < 3arm) = 1.000**
- 参考までに単純 50:50(full249 と exp264 だけ)でも **6.9363**

**比較のスケール感**: exp249 で HMM を足したときの CV 利得は −0.223 で、それが LB −0.203 に 1:1 転移して team 最良を更新した。
今回の **−0.706 は その 3 倍**。ただし §6 の楽観分を割り引く必要がある。

### full249 が苦手な井を救えるか(pooled RMSE, 井を full249 の成績で3分割)

| 帯 | n | full249 | **exp264** | warp_ms | hmm |
|---|---|---|---|---|---|
| full249 良好(下位50%) | 386 | 3.36 | 5.21 | 8.45 | 7.51 |
| 中位40% | 309 | 7.48 | 7.88 | 11.20 | 11.81 |
| **full249 苦手(上位10%)** | 78 | 18.15 | **16.16** | 17.81 | 19.10 |

**exp264 は full249 の崩壊帯で唯一 full249 を上回る**(16.16 < 18.15)。
「良い井では full249、崩壊井では exp264」という相補関係で、blend 利得の実体はここ。

---

## 5. 図

![CV 概観](exp264_cv_overview.png)
![誤差相関](exp264_errcorr.png)
![level 誤差散布](exp264_level_scatter.png)
![ロバストネス](exp264_robustness.png)
![テール集中と LB 模擬](exp264_tail.png)

---

## 6. 敵対的監査(5トラック × 各2エージェント、独立再計算)

主要な主張はすべて**私のスクリプトを一切使わない経路で再現された**。以下、監査で新たに分かったことと、
監査の指摘で**修正した私の欠陥**を記す。

### 6.1 リーク監査 — 🟢 リーク無し(実測)

773 井は train 井なので CSV に真値 `TVT` 列があり、`dataset.py` はそれを読む。
評価ゾーンの真値がモデル入力に回り込んでいないかを**汚染実験**で決着させた:

| 操作 | 予測の変化 |
|---|---|
| 評価ゾーンの `TVT` に +50ft / NaN / N(0,500) / 0 を注入(12井 × 3モード) | **max\|Δ\| = 0.000000 ft**(sdf も seg も bit 不変) |
| (陰性対照)**既知ゾーン**の `TVT`/`TVT_input` に +50ft | 予測が 66〜86 ft 動く |

陰性対照が動くので**検定力がある**うえで、評価ゾーン汚染は完全に無反応 → 評価ゾーン真値は推論経路に到達していない。
機序: 真値由来のテンソル(`sdf`/`label`/`history`/`h_seg_tvt` の未来側)は `USE_HISTORY_IN_BACKBONE/HEAD=False` かつ
`output_type=["inference"]` のため**一切読まれない**。

- ⚠️ 潜在ハザード: `USE_HISTORY_IN_*` を True にすると `0 * NaN = NaN` で画像が非有限になる(dataset.py:271)。今の設定では無害。
- ⚠️ 推論 sample dict には真値由来テンソルが**載ったまま**。config を1つ変えるだけでリーク経路が開くので、他 exp へ流用する際は要注意。

### 6.2 fold 分割の汚染上限

| 指標 | 値(偶然なら) |
|---|---|
| 自 fold のモデルが 5 個中**最悪** | 71.8%(20%) |
| 自 fold が**下位2位以内** | 90.6%(40%) |
| 自 fold のモデルが**最良** | **1.03%**(20%)、うち差 >0.25ft は **1井のみ** |

→ 分割取り違えによる汚染は**あっても1〜2井規模**で、CV 8.083 を動かさない。

### 6.3 監査で見つかった私の欠陥 → 修正済み([robustness.py](robustness.py))

| # | 欠陥 | 修正後 |
|---|---|---|
| a | `corr_arms.py` の bootstrap が**トートロジー**(3arm/4arm 両方を同じ行で再最適化して同じ行で採点。4arm の単体は 3arm を包含するので P=1 は恒等式) | **out-of-bag** に変更(in-bag で重み最適化 → OOB 井で採点): **P(改善)=1.0000**(600回)、gain 平均 **−0.713**、5%tile −1.037、**95%tile(最も利得が小さい側)−0.400** |
| b | grid の刻みが粗く(step=0.05)SLSQP の突合せになっていなかった | per-well **Gram 行列**に落として step=0.005 の全列挙(4arm=1,373,701点): SLSQP 6.8110 vs grid 6.8111、**\|Δ\|=0.00004** で合格 |
| c | `port/` に `setup_path.py` が入っていなかった(「2箇所のパッチ以外は同一」が厳密には偽) | コピー済み。現在 **src/ 7ファイルは sha256 完全一致**、差分は config の2パッチのみ |
| d | `run_oof.py` の anchor が float32(`orig_tvt[h_ps]`)、shipped `infer.py` は float64(CSV 値) | **値は 773 井すべてで完全一致**(max\|Δ\|=0.0)。float32 保存による丸めのみで ≤4.7e-4 ft、影響行は ps+1..ps+11 だけ、pooled への影響 ~1e-6 ft → **再実行せず記録に留める** |

### 6.4 λ ハンディキャップ掃引 ★楽観バイアスへの答え

exp264 の誤差を λ 倍(=それだけ弱いアームだったと仮定)して blend 利得がいつ消えるかを測った:

| λ | exp264 単体 | 4arm | gain | w(exp264) |
|---|---|---|---|---|
| 1.00 | 8.08 | 6.8110 | **−0.706** | 0.433 |
| 1.10 | 8.89 | 7.0629 | −0.454 | 0.330 |
| 1.20 | 9.70 | 7.2410 | −0.276 | 0.243 |
| 1.30 | 10.51 | 7.3619 | −0.155 | 0.172 |
| 1.50 | 12.13 | 7.4865 | −0.031 | 0.068 |
| **1.70** | **13.74** | 7.5171 | **0.000** | 0.001 |

→ **best-epoch 選択の楽観分が仮に 0.8ft(=真の CV 8.9)あっても、まだ −0.45 の利得が残る**。
利得が完全に消えるのは exp264 が **13.8 ft** 相当まで劣化した場合で、これは fold 間ばらつき(7.20〜9.06)から見て非現実的。
**楽観バイアスは利得の大きさを削るが、結論(足す価値がある)は覆さない。**

### 6.5 ★利得のテール集中と public LB 模擬(監査クロスチェックの指摘、[tail_analysis.py](tail_analysis.py))

「−0.706 は少数井由来ではないか」= [[exp124-blend-search-joint-hgb-gate]](CV 8.06 → LB 8.831)の thin-tail 前科と同じ形かを測った:

| 井集中度 | 値 |
|---|---|
| 最も助かった 10 井(1.3%) | SSE 削減の **37.3%** |
| 最も助かった 25 井(3.2%) | **61.7%** |
| 最も助かった 50 井(6.5%) | **87.5%** |
| exp264 追加で**悪化**する井 | **213 井(27.6%)** |
| 上位50井を除いたときの利得 | **−0.106**(3arm 6.4596 → 4arm 6.3534) |

→ **利得は確かにテールに集中している**。ただしこれは「exp264 が崩壊井を救う」という §4 の相補構造の裏返しでもある。
そこで **public LB 模擬**(重みは 773 井で固定し、52 井を無作為抽出して 5000 回採点)を行った:

```
P(52井で改善) = 0.9132    平均 −0.728 ft
分位: 5% −1.586 / 50% −0.746 / 95% +0.161
```

→ **9 割の抽出で改善、最悪側 5% でも +0.16 ft**。[[feedback-thin-tail-is-variance-not-zero-expectation]] の通り
「thin-tail = 分散であって期待値ゼロではない」形。**期待値は強く正、実現値はばらつく**ので LB は実測すべき。

### 6.6 mode B ハンディキャップ(λ 掃引の弱点を補う)

指摘: λ 倍は誤差ベクトルの**向きを固定**するので、「best-epoch 選択が idiosyncratic 成分だけを削った」場合を表現できない。
→ exp264 に**独立な井別 level ノイズ σ** を足す版(こちらの方が保守的):

| σ [ft] | exp264 単体 | 4arm | gain | w(exp264) |
|---|---|---|---|---|
| 0 | 8.083 | 6.8110 | −0.706 | 0.433 |
| 1.0 | 8.154 | 6.8258 | −0.691 | 0.424 |
| 2.0 | 8.348 | 6.8649 | −0.652 | 0.402 |
| 3.0 | 8.658 | 6.9206 | −0.597 | 0.369 |
| 4.0 | 9.070 | 6.9842 | **−0.533** | 0.331 |

→ **独立な井別 level 誤差を 4ft 積んで単体 9.07ft まで劣化させても、まだ −0.53 の利得**。
mode A / mode B のどちらの楽観モデルでも結論は変わらない。

### 6.7 LOFO(4arm から1本抜く)

| 抜いたアーム | blend | 悪化 |
|---|---|---|
| **−exp264** | 7.5171 | **+0.7061** ← 最大 |
| −full249 | 7.2433 | +0.4323 |
| −hmm | 6.9286 | +0.1176 |
| −warp_ms | 6.8154 | +0.0044 |

⚠️ **exp264 は warp_ms を置換する**(重み 0.147 → 0.028)。純粋な「追加」ではなく、
「WARP 枠を、より強くて同程度に脱相関したアームに置き換える」動きを含む。ただし full249 の重みも 0.666→0.408 に下がるので、
置換だけでは説明できない(4arm 全体の再配分)。

---

## 7. 🔴 留保事項(必ず読むこと)

1. **best-epoch on val の選択バイアス**
   `fold_k_best.pth` は「その fold の val RMSE(argmin)が最良だった epoch」で保存されたもの。
   つまり **OOF 8.0830 は val を使って選んだ点**であり、我々の honest CV(固定 epoch / 終盤平均)と同じ土俵ではない。
   [[best-over-epochs-is-selection-bias-on-noisy-curves]] / [[exp210-ema-on-u2net-nonlever]](best-over-50 は CV 最良・LB 最悪)の前科がある。
   → **本人に `fold_k_log.csv` と「最終 epoch の OOF」を依頼する**のが最優先。楽観分が分かれば blend 重みを正しく割り引ける。
   **ただし §6.4 の λ 掃引により、この留保は「利得の大きさ」を削るだけで「足す/足さない」の結論は変えない。**
2. **train/val gap +3.07 ft** は大きい(訓練井の記憶が強い)。GRNoise で 5 倍に増やしたデータでも過学習は残っている。
3. **fold map が我々と違う**(彼: geo-kmeans stratified / 我々: GroupKFold や exp140 recovered)。
   blend 重みの最適化は「アームごとに違う分割の OOF を混ぜている」状態で、これは我々の既存 blend でも同じ状況ではあるが、
   本気で詰めるなら**正準 fold での再学習**を依頼したい。
4. **public LB は未測定**。CV −0.706 がそのまま LB に乗る保証はない。ただし [[exp249-3arm-hmm-lb-6558]] のとおり
   「脱相関追加」型の利得は 1:1 転移した実績がある(逆に「level 上塗り」型は転移しない)。
5. 彼の重みは **Focal Tversky 未実装版**(writeup の記述と食い違う)。今後 v3.2+ が来たら数値は変わる。

---

## 7. 次手

| 優先 | やること | 理由 |
|---|---|---|
| ★1 | 本人に **最終 epoch / 終盤平均の OOF** と `fold_*_log.csv` を依頼 | 楽観分の定量。これ無しで重み 0.43 は危険 |
| ★2 | **exp264 を入れた 4-arm blend を実 LB で 1 本測る** | CV −0.706 の転移率を実測。§6.5 のとおり期待値は強く正だが実現値はばらつく(52井模擬で最悪5%は +0.16)ので、**測らずに本命へ入れない**。[[exp236-public-lb-is-predictable-fixed-52-wells]] のアンカー法で事前予測も可 |
| ★3 | 提出復号を **argmin** に変える A/B | 1 行、−0.11 ft |
| 4 | **GRNoise 転移拡張を WARP / U2Net に移植** | 彼の CV 10.29→8.0 の主因。アーキ非依存 |
| 5 | 正準 fold での再学習を依頼 | blend 重み最適化を honest にする |

---

## 付録: 再現手順

```bash
# STEP1 fold 再構成 (10 秒)
python3 EXP/exp264/build_folds.py

# STEP2 OOF 推論 (MPS で 3.9 分, --matrix は 5 モデル総当たり)
python3 EXP/exp264/run_oof.py --matrix

# STEP3 CV 集計 (persistence 検算込み, 初回のみ 40 秒)
python3 EXP/exp264/eval_cv.py

# STEP4 相関 + blend (5 分)
python3 EXP/exp264/corr_arms.py

# STEP5 level/swing + 図 (2 分)
python3 EXP/exp264/analyze_extra.py

# STEP6 blend ロバストネス: OOB bootstrap / 全列挙 grid / λ 掃引 / LOFO (3 分)
python3 EXP/exp264/robustness.py

# STEP7 テール集中 / public LB 模擬 / mode B ハンディ (2 分)
python3 EXP/exp264/tail_analysis.py
```

他の exp から exp264 アームを使うには:

```python
z = np.load("EXP/exp264/arm264_canonical.npz")
arm = z["exp264_argmin"]      # drift 空間(= pred − last_tvt)、canonical 行順 3,783,989 行
```
