# exp254 — e221系 PF 特徴を **GPU 版**で再生成 → 重要度 → **特徴量削減 sweep**(Kaggle NB)

> ユーザ依頼: [[exp250]] は特徴量生成が遅すぎる(PF 3-4h)ので **e221系の PF 特徴を全て GPU 高速化版
> ([[exp219]]/gpu)に差し替え**、その上で **重要度を算出し、それに基づいて特徴量削減を sweep** する。
> Kaggle 上で実行するので **ipynb として出力**。

## 成果物

| ファイル | 内容 |
|---|---|
| [exp254a_featbuild_gpu_nb.ipynb](exp254a_featbuild_gpu_nb.ipynb) | ★**NB-A(GPU セッション, ~20-30分)**: PF を GPU で 773井 precompute → `e221_feats_gpu.parquet` |
| [exp254b_sweep_cpu_nb.ipynb](exp254b_sweep_cpu_nb.ipynb) | ★**NB-B(CPU セッション, ~3-4h)**: 重要度 → K sweep → 上位2モデル保存 |
| [build_sweep_nb.py](build_sweep_nb.py) | 上記 NB のビルダ(exp219/gpu の部品を再利用 + ガード)|
| [make_asset.py](make_asset.py) → `artifacts/uk_k16_drift.npz` | **leak-free uk/exp195(drift 空間)**の Kaggle 資産(36MB)|

## NB がやること

```text
① PF系(base/stiff/combined/cseg)を GPU batched で 773 train 井 precompute … exp219/gpu, 実測 ≈17分(numba なら ~6h)
② uk/exp195 は GPU 化せず既存 leak-free 成果物を読む(uk_k16_drift.npz)
③ e221系 level特徴10 を組む(exp250 と同一の式。PF だけ GPU 由来)→ e221_feats_gpu.parquet
④ full249 の 249特徴(exp242 Xy.parquet)と結合 = 259特徴
⑤ 5fold LGB → gain 重要度 → 上位 K sweep(K_LIST)→ CV/level/swing + 図
```

## 設計上の3つの判断

### 1. uk/exp195 は GPU 化しない(= PF だけ engine 差替)

- **PF ではない**(uk=クリギング / k16=spline+kNN)。GPU 化対象は exp219/gpu が持つ **PF 4本**のみ。
- ★**exp219/gpu の CV harness UK は deploy より弱い**: `gpu/README.md` が明記
  「leak-free UK(`uk_eval` を fold 除外)が numba build_gram9 の exp117 augment(per-well LOO)より**弱く**、
  rescue が anchor を悪化(10.14→10.25。numba は 10.08→9.57 で改善)」。これを学習特徴に使うと **deploy と不整合**。
- 既存 `EXP/exp213/oof_pf_arms.npz` の uk は **per-well LOO = deploy 相当**、
  `EXP/exp221/exp195_honest_preds.npz` は **nested-LOO κ**。いずれも leak-free かつ [[exp248]]/[[exp250]] の学習と同一。
- → **PF だけ GPU で作り直し、uk/k16 は据置**が **deploy 整合かつ最速**。[make_asset.py](make_asset.py) で drift 空間の npz 化。

### 2. full249 の 249特徴は再生成しない(Xy.parquet を持ち込む)

Kaggle で 773 井の full249 build は **~16h**([[exp248]] の Kaggle 実測「3井 387s / phys 311s」から外挿)で不可能。
[[exp242]] の `Xy.parquet`(3GB)をデータセットとして上げて読む。

### 3. ★生の `uk_d`/`exp195_d` は候補プールに入れない

[[exp250]] で **生 UK族は public 毒**と実証済(入れると LB 7.048 → 7.727、gap −0.66 → +0.39)。
★**CV ベースの sweep は「CV が強い特徴」を選ぶので、候補に入れれば必ず再選択される**
(生UK族は e221 の CV 利得 −0.540 の **69%(−0.375)** を稼いでいた)。
→ **最初から除外**し、[[exp250]] の実証済み 10列(gate 越し8%の `f221_d`/`winner211_d` は無害)を候補とする。

**候補 10列**: `f221_d` / `f221_anchor_d` / `sel_dc_d` / `cseg_d` / `winner211_d` /
`combined_d` / `stiff_d` / `f221_gate` / `f221_level` / `anchor_level`
(ビルダに「生UK族が候補に無いこと」の assert あり)

## ⚠ 読み方の注意

- ★**GPU は numba から CV が ~+0.09 シフト**([[exp186]] RNG stream 差 = 制御不能、GPU 化自体はスコア非影響)。
  **絶対値を [[exp250]](CPU-PF, 7.7123)と直接比較しない**。判断軸は **K 依存の形状/argmin**
  (exp219/gpu の λ サーチと同じ流儀)。
- **CV の差が小さい時は noise を疑う**: [[exp244]](full249 の同型 sweep)では **K≈40-60 が CV 最良
  (7.832, K=249 の 7.877 から −0.045, P0.94)** だったが、**K=80-200 の微改善は P0.67-0.88 = noise** だった。
- ⚠ **K の選択は CV でしか測れないが、CV 最良が LB 最良とは限らない**([[exp248]] の教訓)。
  sweep の結果で特徴を絞ったら、**LB は実測で確認**すること。

## 🗂️ アタッチ(先頭 CONFIG セルに集約, CLAUDE.md 準拠)

| データセット | パス | 中身 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 自動マウント |
| ★full249 Xy | `/kaggle/input/rogii-full249-xy/Xy.parquet` | `EXP/exp242/artifacts/full/Xy.parquet`(**~3GB, 要アップロード**)|
| ★uk/k16 | `/kaggle/input/rogii-exp254-uk-k16-drift/uk_k16_drift.npz` | `make_asset.py` の出力(**36MB, 要アップロード**)|

**Accelerator: GPU T4x2(必須。無いと numba fallback で数時間)** / Internet: Off

## ノブ(CONFIG セル1箇所)

| 変数 | 既定 | 意味 |
|---|---|---|
| `LAM_CSEG_FEAT` | **0.35** | anchor の cseg 混合比。[[exp250]](LB 7.048)の特徴定義に合わせた。⚠ exp219/gpu の **GPU 実現 CV の argmin は 0.40**(plateau 0.375-0.425)。engine だけ差し替える主旨なので既定 0.35。GPU に最適化するなら 0.40 を試す |
| `K_LIST` | `[259,200,160,120,90,60,40,25]` | sweep する gain 上位 K |
| `CV_LIMIT` | 0 | >0 で先頭 N 井のみ(smoke)。本番 0 = 773 全井 |

## 出力

| ファイル | 内容 |
|---|---|
| `exp254_importance.csv` | gain 順位(fold平均・正規化)、`is_e221` フラグ付 |
| `exp254_sweep.csv` | K → rmse / level / swing / e221残数 / 秒 |
| `exp254_best_features.csv` | 最良 K の特徴リスト |
| `exp254_oof.npz` | 各 K の OOF |
| ★`models_top1_K{K}/` | **CV 最良モデル**: `fold{1..5}.txt` + `feature_columns.json` + `manifest.json` |
| ★`models_top2_K{K}/` | **CV 2位モデル**: 同上 |
| `exp254_sweep.png` | K曲線(上位2つに★マーク)/ top-30 重要度 の2枚 |
| `e221_feats_gpu.parquet` | **GPU-PF の e221特徴10列** = 提出NB に流用可 |

### ★CV 上位2モデルを `fold{1..5}.txt` で保存(ユーザ依頼)

どの K が上位2つかは**全 K を回すまで分からない**ので、**全 K のモデルを一旦 `_models_K{K}/` に保存**し、
sweep 終了後に **CV 上位2つだけを `models_top{1,2}_K{K}/` に残して他は削除**する(出力を軽く保つ)。

各ディレクトリの中身は **[[exp250]] の `models/` と同じ規約**なので、そのまま Kaggle データセットに上げて
提出 NB(`E250_DIR` 相当)から使える:

```text
models_top1_K{K}/
  fold1.txt … fold5.txt      # LightGBM booster(best_iteration で保存)
  feature_columns.json       # ★その K の特徴リスト(gain 上位 K, 順序込み)= 提出時に必須
  manifest.json              # rank_by_cv / K / n_e221_features / cv_rmse/level/swing /
                             # best_iterations / lam_cseg_feat / lgb_params
```

**ローカル検証済**: export + cleanup ブロックを実ファイルで模擬実行し、
`models_top1_K90/` `models_top2_K200/` に7ファイルが揃い、`_models_K*` の一時ディレクトリが
全て消えることを確認(`manifest.json` の中身も検証)。

## 実行時間の目安

GPU PF ≈17分 + beam/selector(CPU)+ LGB sweep(K 8点。Kaggle 4コアで K=259 が ~40分、K が減るほど短縮)≈ **計 3-4h**。
9h に収まらなければ `K_LIST` を削る / `CV_LIMIT` で smoke。

## ローカル検証済(Kaggle 実行前にできる範囲)

- **名前解決**: featbuild/sweep が依存する 23 名(`GPU_ENGINES`/`build_setup_gpu`/`GATE_MU`/`selector_well_code` …)が
  すべて cell0-7 で定義済みであることを ast で確認。
- **import ガード**: [[exp248]] の `check_imports`(ast)で全セル PASS(exp248 は `json` 漏れで Kaggle 387s 地点で落ちた実害あり)。
- **パス集約**: `/kaggle/input` のハードコードが CONFIG セルのみ。`CELL_ENV` の自動探索 `find_input_dir` は
  `return COMP_DIR` に patch 済(CONFIG より後に来て上書きする罠)。
- **生UK族が候補に無いこと**の assert。
- ⚠ **GPU カーネルの実挙動はローカル検証不可**(CUDASIM は runtime-built kernel を scramble する既知アーティファクト、
  [[cudasim-shared-array-aliases-by-source-line]])。**engine 健全性は Kaggle 実行時に
  `base pooled ≈ 10.81`(exp181 一致)で確認**すること(exp219/gpu README の流儀)。

## 次手

1. Xy.parquet と uk_k16_drift.npz を Kaggle にアップ → NB を GPU T4x2 で Run All。
2. `exp254_sweep.csv` の **K-argmin と形状**を見る(絶対値は GPU シフトで比較不可)。
3. 良い K が見つかれば、その特徴セットで [[exp250]] の提出 NB を作り直して **LB 実測**。
   副次: `e221_feats_gpu.parquet` と GPU PF で **提出側の PF も 3-4h → 20分**に短縮できる。


## 🔴 OOM で落ちた → NB を2つに分割(2026-07-17)

初版(1本の GPU NB)は Kaggle で **`Your notebook tried to allocate more memory than is available`** で停止。

### 原因 = **VRAM ではなく system RAM**。しかも GPU とは無関係の設計ミス

| | exp219 CV NB(通っていた) | exp254 初版(落ちた) |
|---|---:|---:|
| 保持するもの | per-well PF 予測のみ | **Xy.parquet(4.17GB)+ コピー3つ** |
| ピーク | **0.12 GB** | **12.56 GB**(実測)|

exp219 の CV NB は **`Xy.parquet` を一切読まない**(PF して per-well 残差の内積を取るだけ)ので通っていた。
exp254 は 249特徴の行列を読み、`merge` で1コピー、`X = work[FEATS]` で更に1コピー…と積んで **12.56GB**。
さらに `train_oof` 内の `X[feats]` / `.iloc[tr]` が毎回 **+3.14GB**。
加えて **Kaggle は GPU セッションの方が CPU セッションより RAM が少ない**ので二重に不利だった。

### ★決定的な気づき: **sweep に GPU は要らない**

LightGBM は CPU で回るので **GPU が必要なのは PF precompute だけ**。
GPU セッションで sweep を回すのは **RAM を削られる上に GPU を遊ばせる純粋な損**だった。

### 対策

1. **NB を A(GPU: 特徴生成)/ B(CPU: sweep)に分割**。
2. NB-B をメモリ節約に書き直し:
   - `merge` を廃止(`.merge(` が無いことを **ビルド時に assert**)
   - **pyarrow で列チャンク読み**(32列ずつ)→ `XY` 全体を持たない
   - `X` は単一 numpy に構築、元フレームは即 `del` + `gc`
   - `train_oof` は **numpy 列インデックス**で切り、fold スライスは都度 `del`
   - 各段で `[RAM] x.xx GB` を print

**確定的なメモリ算術**(N=3,783,989):

| | GB |
|---|---:|
| `X`(3.78M × 259 float32)常駐 | 3.92 |
| + 列チャンク(32列)= 構築時ピーク | **4.40** |
| + fold スライス xtr(80%)+xva(20%) | 3.92 |
| + LGB binned(~1B/値) | 0.98 |
| **★学習時ピーク** | **≈ 8.82**(旧版は 12.56 + スライス ≈ 16)|

⚠ **ローカル(macOS)の RSS 実測は信用しなかった**: メモリ圧縮/遅延確保で
`0.84→4.18→1.69→0.53 GB` と物理的にあり得ない減少を示したため(X だけで 3.92GB あるはず)。
上表の**確定的な算術**で判断している。実行時は NB-B が print する `[RAM]` で確認すること。

## Kaggle 実行手順(2段)

1. **NB-A** = `exp254a_featbuild_gpu_nb.ipynb` … **Accelerator: GPU T4x2** / アタッチ: コンペデータ + `uk_k16_drift.npz`
   → 出力 `e221_feats_gpu.parquet`(~150MB)を **データセット `rogii-exp254-e221-feats-gpu`** として保存。
2. **NB-B** = `exp254b_sweep_cpu_nb.ipynb` … **Accelerator: なし(CPU)** / アタッチ: `Xy.parquet` + 上記データセット
   → 重要度 / K sweep / `models_top{1,2}_K{K}/`。

## 🔴 sweep 結果の診断: 「K=25 が最良」は少数井の favorable draw(2026-07-18)

ユーザが Kaggle で回した結果(`results-10/`): K=25 が CV 7.5059 で最良(K=259 7.6726 から −0.167、K=40→25 で −0.117 の不連続)。
これが本物の剪定利得か少数井の楽観かを [analyze_k25.py](analyze_k25.py) で診断 → **少数井の見せかけと確定**。

### 3つの決定的証拠(K=25 vs K=259)

| 指標 | 値 | 意味 |
|---|---|---|
| **改善井の割合** | **45.4%**(悪化 54.6%、中央Δ **+0.081**)| ★過半数の井は悪化。広い改善なら過半数が改善するはず |
| **上位5井の純SSE削減占有** | **88.3%**(上位10井で 124%=残りは純悪化)| わずか5井が利得のほぼ全て |
| **top5改善井を除いた pooled Δ** | **−0.020**(top10除外で **+0.043**=符号反転)| 5井抜くだけで利得消滅、10井で悪化に転落 |
| well-bootstrap 95%CI | **[−0.351, +0.009]** P0.97 | **CI が 0 をまたぐ=有意でない** |
| level / swing 分解 | level **−0.261** / swing **+0.034** | 利得は level のみ・形状はむしろ悪化 |

### ★利得を作った井 = |level誤差| 10-30ft の壊滅井 ~5本

| well | n | RMSE K259→K25 | level K259→K25 |
|---|---:|---|---|
| 86454a6f | 7964 | 30.46→21.41 | −27.25→−18.34 |
| 1fdbba44 | 4911 | 23.40→15.20 | −17.54→−9.58 |
| 4c2208f5 | 5384 | 27.14→22.44 | −24.67→−19.98 |
| 81bf5923 | 4543 | 22.61→17.16 | +19.61→+15.28 |
| 7850c72e | 5497 | 17.06→11.13 | +15.62→+9.66 |

**この上位5井を除くと pooled は 7.3843→7.3641(Δ−0.020)** = ほぼ差なし。
特徴を 25 個に絞ると、これらの壊滅井で level 推定が**たまたま**近い方に転んだだけで、モデルが良くなったのではない。

### ★全 K で同じ(どの K も K=259 を本物で超えない)

| K | Δ vs259 | 改善井 | 上位5井占有 | bootstrap P | top5除外Δ |
|---:|---:|---:|---:|---:|---:|
| 200 | −0.003 | 50% | 1195% | 0.53 | +0.031 |
| 160 | −0.004 | 49% | 684% | 0.56 | +0.027 |
| 120 | −0.004 | 46% | 782% | 0.58 | +0.030 |
| 90 | −0.029 | 46% | 201% | 0.78 | +0.031 |
| 60 | −0.071 | 47% | 101% | 0.94 | **+0.000** |
| 40 | −0.050 | 46% | 185% | 0.80 | +0.044 |
| 25 | −0.167 | 45% | 88% | 0.97 | **−0.020** |

★**全 K で改善井が過半数に届かず(45-50%)、top5改善井を除くと全 K で利得が消滅(符号反転)**。
= **この sweep には「広く効く K」は存在しない**。K=60(P0.94)すら top5 除外で Δ+0.000 = 5井依存。

### 結論(ユーザの問いへの回答)

- **K=25 は「一部の井だけで良くなった」= 正常な改善ではない**。過半数の井は悪化し、~5本の壊滅井の level が
  偶然近づいただけ。bootstrap でも有意でない([[feedback-thin-tail-is-variance-not-zero-expectation]] の典型)。
- ★**この sweep の CV ランキングを信用して K を選んではいけない**。[[exp244]] の full249 では K≈40-60 が
  **改善井過半数・P0.94・trim 耐性あり**の本物だったが、**GPU-PF e221 の本 sweep はどの K も少数井依存**で質が違う。
- **実務判断**: (a)特徴削減の実利はほぼ無い → **K=259(全特徴)を基準**にする。(b)どうしても提出で試すなら
  **K は CV でなく LB で決める**([[exp248]] の「CV最良≠LB最良」)。少数井 favorable は public 52井に転移しない公算大。
- 図 [exp254_k25_diagnosis.png](exp254_k25_diagnosis.png)。診断: [analyze_k25.py](analyze_k25.py)。

## GPU K=259 の提出NB(2026-07-18)

ユーザ依頼で **GPU K=259(full249 249 + e221系10)の提出NB** を作成([build_gpu_k259_nb.py](build_gpu_k259_nb.py))。

### ⚠ 前提: sweep が K=259 モデルを削除していた

NB-B の cleanup は上位2つ(K=25/K=60)だけ残して **`_models_K259/` を削除**した。よって K=259 モデルを再生成する。
→ **2本立て**:

| NB | Accel | 時間 | 役割 |
|---|---|---:|---|
| [train_k259_cpu_nb.ipynb](train_k259_cpu_nb.ipynb) | **CPU** | ~30分 | NB-A の `e221_feats_gpu.parquet` + `Xy.parquet` から 259特徴 5fold LGB を学習 → `models_k259/` |
| [submission_exp254_gpu_k259_nb.ipynb](submission_exp254_gpu_k259_nb.ipynb) | **GPU T4x2** | ~4-5h | test 井の PF を **GPU** で回して e221系10特徴を再現 + full249 249 online build + K=259 予測 → `submission.csv` |

### 提出NB の構成(exp250 提出NB を GPU 化)

```text
test 井の PF 4本(base/stiff/combined/cseg)を GPU batched(exp219/gpu)… 隠し井 ≈数分(exp250 の CPU-PF 3-4h → 短縮)
 + e221系10特徴を組む(gpu_pf_arms = NB-A と厳密同一式・narrow uk/k16)
 + full249 の 249特徴を online build(is_train=False)
 = 259特徴 -> K=259 5fold LGB -> TVT = last_tvt + mean(drift)
```

### ★train/test 整合の要点(ここを外すと静かに劣化する)

1. **`LAM_CSEG_FEAT = 0.35`**(NB-A=学習と同一)。exp219/gpu deploy の既定 **0.40 ではない** — 混同すると anchor が
   ずれて学習と不整合。ビルド時に `LAM_CSEG=0.35` を assert。
2. **uk/k16 は narrow**(gate 発火井のみ)。`f221=(1-g)·anchor+g·k16` は g=0 で救済項が恒等的に消えるので、
   NB-A(全井 precompute)と**数学的に一致**([[exp250]] で実証)。
3. **モデルは GPU-PF 特徴で学習**(NB-A 出力)し **deploy も GPU-PF** = 分布整合(GPU の +0.09 RNG シフトを両側で吸収)。

### ローカル検証済([smoke_gpu_k259.py](smoke_gpu_k259.py))

`gpu_pf_arms`(numba fallback)を **exp250 が LB7.048 で使った学習特徴(exp248 level_feats, LAM_CSEG=0.35)**と 3井照合:

| 列 | maxΔ | 判定 |
|---|---:|---|
| anchor/sel_dc/cseg/combined/stiff/gate/winner211/level系(9列) | **~5e-7**(float32 丸め)| ✅ **bit 一致** |
| `f221_d`(発火井のみ)| 3.4668 | ⚠ exp250 smoke と**完全同一値** = k16 の train=LOO/test=global field の設計どおりの差 |

3井中1井で gate 発火(g=1.0)し **narrow の両経路を確認**。`winner211_d`(uk)は発火井でも 1.2e-7 = uk 配線も正。
→ **gpu_pf_arms は exp250 の検証済み pf_arms を GPU 化しただけ**で配線は正しい(GPU では PF の値だけ RNG で変わる)。
⚠ GPU カーネルの実挙動はローカル不可 → Kaggle 実行時 `base pooled≈10.81`(exp181)で engine 健全性を確認。

### Kaggle 手順

1. **train_k259_cpu_nb**(CPU)→ `models_k259/` を データセット **`rogii-exp254-k259-lgb5fold`** として保存。
2. **submission_exp254_gpu_k259_nb**(GPU T4x2)← コンペデータ + `rogii-public-train19-lgb5fold-assets` + 上記 K259 dataset。

### 🐛 提出NB バグ修正: `KeyError: None of [Column_0..Column_258]`(2026-07-18)

初版 submission で推論時に `KeyError`(モデルが `Column_0..258` を要求)。
**原因**: 学習NB `train_k259_cpu_nb` が **numpy で学習**(メモリ節約)→ LightGBM が特徴名を `Column_N` の汎用名にした。
提出NBの `X[b.feature_name()]`(exp250 は pandas 学習=実名だったので動いた)が汎用名を実名 DataFrame から選べず失敗。
**修正**: `X = work[FEATS]` は既に **FEATS 順(=学習時の列順 base_feats+KEEP=feature_columns.json)**なので、
`b.feature_name()` で並べ替えず **`X.to_numpy()` をそのまま `b.predict()` に渡す**(+ `num_feature()==259` assert)。
**再学習は不要**(既存モデルでそのまま動く)。列順一致は「FEATS が学習NB保存の json そのもの」で保証。

## 🟢 ★GPU K=259 実測 LB = **7.053** / 推論 **4-5h**(2026-07-18)

| モデル | 特徴 | CV | **LB** | gap | 推論 |
|---|---|---:|---:|---:|---|
| full249 | 249 | 7.8770 | 7.093 | −0.784 | ~4h |
| [[exp250]] e221_noUK(**CPU**-PF) | 259 | 7.7123 | **7.048** | −0.664 | ~7.5-8h |
| **exp254 GPU K=259(GPU-PF)** | 259 | **7.6726** | **7.053** | −0.620 | **4-5h** |

### ★結論1: GPU 化はスコア中立・**価値は速度**(設計どおり)

CPU 版 [[exp250]](LB 7.048)と **実質同一スコア**(Δ **+0.005**)で、**推論が ~7.5-8h → 4-5h(~3h 短縮)**。
[[exp219]]/gpu の狙い(「GPU 化自体はスコア非影響、価値は deploy 速度」)が本ルートでも再現。
→ **exp213 統合や更なるアーム追加の計算余地が空いた**のが実利。

### ★結論2(重要): **GPU の CV 優位は LB に転移しなかった** = [[exp186]] が LB で実証された

| | CV | LB |
|---|---:|---:|
| GPU − CPU(exp250) | **−0.0397**(GPU が良く見える)| **+0.0050**(実質同一)|

**CV で GPU が 0.04 良く見えたのは RNG 実現差(±0.09帯)であってスコア差ではなかった**。
事前に「GPU の 7.6726 はやや幸運な引き、honest な CPU-to-CPU は 7.7123」と警告したとおりの結果。
★**教訓の再確認**: numba↔GPU の CV 差は **engine の優劣でなく seed 実現の引き**。
**GPU 版の CV を CPU 版と直接比較して優劣を語ってはいけない**([[exp186-cap-precision-not-the-shift-rng-is]])。

### 位置づけ

- full249(7.093)からは **−0.040** で [[exp250]] と同じ小幅改善。**K=259(全特徴)が正解**だったことも追認
  (K=25/K=60 の CV 優位は少数井の見せかけ → 提出せず正解)。
- ⚠ standalone では [[exp249]](full249+WARP+HMM = **LB 6.558** = team 最良)に遠く及ばない。
  **level 補正の上塗りより脱相関アーム追加**という読みは不変。
