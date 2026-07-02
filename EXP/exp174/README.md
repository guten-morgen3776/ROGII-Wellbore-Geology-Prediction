# exp174 — online training(テスト井 cal-zone 自己教師 augmentation)を exp170 HGB に移植・検証

## 施策(ユーザー依頼)

discussion から得た **online training** の知見(`online_training.md` / 実装例 `rogii-lgbm-aug*.ipynb`)を
**exp170 の単一HGB(aug_top50, honest CV 8.4275 / LB 8.853)をベース**に移植し、効果を **honest CV 시뮬레이션 → Kaggle LB** の
両方で検証する(ユーザー指定: 実装は exp174 / モデルは exp170 HGB / 検証は Both)。

### online training とは(exp174 の md + 実装例から)

公開 LightGBM NB(`rogii-lgbm-aug.ipynb`)は 2 層構造:
1. **cal-zone augmentation**(`build_augmented_features`): 各井の既知 cal zone を **途中 k 点で人為的に打ち切り**、
   打ち切った cal-zone 末尾(index k..n_cal-1)を合成 eval とし、**target=既知 TVT_input** で学習サンプルを水増しする。
   → 短い context からの予測を学ばせる正則化 + データ増量。`split_ks = unique(linspace(min_known, n_cal-2, n_splits))`、
   `min_known=20`、非DEMO `n_aug_splits=3`。
2. **online training**(`process_test_well_for_training`、唯一の差分): その **同じ augmentation を TEST 井にも適用**し
   (`hw['TVT']=hw['TVT_input']` として cal zone から合成サンプル生成)、`parts.extend(...)` で **学習集合に追加**してから fit。
   = **leak-free な domain adaptation**(提出時に利用可能な TVT_input のみ使用、隠しゾーン真値には一切触れない)。

報告値(公開 NB 著者の CV): `5fold LGB 技術なし(aug も online も無し)→ 9.812` / `n_aug_splits=1 かつ online_training=True(両方 ON)→ 9.649`(**約 −0.16**)。CatBoost も同様(9.869→9.713)。
⚠ **これは aug+online の合算効果 vs「何もなし」** であり、「aug 固定で online 有無」の分離 A/B ではない(著者は aug-ON/online-OFF 単体の数値を報告していない)。
→ 本 exp の CV 対応: 公開の −0.16 ≈ **(+aug+online) − base = aug_effect + online_effect**。分離した **online 単体 delta(+aug+online)−(+aug)** には公開の対応値が無い(通常もっと小さい)。この2つを混同しないこと。

## 移植方針(exp170 HGB へ)

exp170 の単一HGB は現状 **cal-zone augmentation 無し**(773 train 井の実 eval-zone サンプルのみ、aug_top50 = 33 build_well + 14 e70 + 3 NEW)。
online training を効かせるには **同じ truncation-augmentation を exp170 の 50 特徴で再現**する必要がある。

- **augmented cal-zone サンプル生成**: 井を k で打ち切り(`TVT_input[k:]=NaN`)、打ち切り末尾に対し **exp170 の全 50 特徴を再計算**:
  - PAR(33) = `build_well`(公開NB dual-pipeline cell10, 600粒子 ANCC/z-PF + 7 beam + NCC + KNN plane/dense)
  - e70(14) = exp075 `e70_infer`(近傍 train 雲、自己除外で leak-free)
  - NEW(3) = uk117_d(exp117 augment_k4_a1 UK, LOO)/ pf_combined_d, pf_seedstd(exp160 128-seed PF)
  - target = 打ち切り cal-zone 末尾の **既知 TVT − last_known_tvt**(= raw delta, exp170 と同空間)
- **truncation は temp-dir の CSV 材料化**で全 path-based builder を **verbatim 再利用**(build_well/e70/pf_common.prep_well は
  path/wid ベース → 打ち切り CSV を書いて base を差し替える)。UK/PF-engine は df を直接渡す。LOO は build_well `self_wid`,
  e70 sid 自己除外, UK `ref.drop(index=w)` で担保。
- **parity gate**: 打ち切り無し(k=n_cal, 実 eval zone 全体)で 50 特徴を組み、`exp170_train_aug50.parquet` と **一致**するか照合
  → 一致すれば truncation 機構は同一コードなので信頼できる(NEW/PF/UK は exp169 と bit 一致既知)。

## honest CV 시뮬레이션(online training は隠しテスト依存 → train holdout で模擬)

online training の利得は **実テスト井が居て初めて生じる**ため、ローカル `input/test`(3井 sample, 分布推定不可)では測れない。
→ **train holdout で模擬**: tw 5-fold OOF、fold F を pseudo-test とみなし、**F 井の cal-zone augmented サンプルのみ**を学習に足す
(legal: F の TVT_input のみ使用、F の隠しゾーン真値は不使用)。F の実 eval-zone を予測して真値と比較。

**2×2 factorial**(test = 常に fold F の実 eval-zone base サンプル、apply_pp α1/τ85/w_pf.09):
| 実験 | 学習集合 | 意味 |
|---|---|---|
| **base** | 他 fold の base のみ | = exp170 現状(8.4275 期待) |
| **+aug** | base + 他 fold の augmented | augmentation 単体(テスト覗き無し) |
| **+online** | base + **fold F の augmented** | online training 単体(pseudo-test 適応) |
| **+aug+online** | base + 他fold aug + fold F aug | 公開NB 相当(online 効果 = これ − +aug) |

読み方(2つを区別): **online 単体 = (+aug+online) − (+aug)**(augmentation を固定した厳密な online delta)/
**公開NB 相当 = (+aug+online) − base = aug_effect + online_effect**(著者の −0.16 に対応する合算値)。
deploy 判断は honest CV + bootstrap で P(改善)/thin-tail も評価([[feedback-thin-tail-is-variance-not-zero-expectation]])。

## 実行

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp174/build_aug_feats.py --parity 5     # smoke: 打ち切り無しで parquet と特徴一致を照合
$PY EXP/exp174/build_aug_feats.py --limit 8      # smoke: augmented サンプル生成(k=20)+ 整合
$PY EXP/exp174/build_aug_feats.py                # full 773 augmented build(background, per-well cache resumable)
$PY EXP/exp174/cv_online.py                      # 2×2 factorial CV + bootstrap + 図
```

## 結果

### 検証(parity / harness / leak)

- **parity PASS**(`build_aug_feats.py --parity 5`): 打ち切り無しで組んだ 50特徴が `exp170_train_aug50.parquet` と
  **44/50 bit 一致**(max|Δ|≈1.9e-6, e70/UK/PF-combined/seedstd/決定的 PAR)。残り 6 は build_well 内 PF の**乱数 realization 差**
  (pf_ancc_delta/pf_z_delta/pf_vs_z/tdpf-4/-8/15, corr 0.63〜0.93)=exp059 data/train.csv vs cell10 の差で、
  **exp170 提出の train(parquet)/test(cell10)不一致と同一・許容**。ビルダーは exp170 特徴を忠実再現。
- **敵対レビュー(17エージェント workflow, 4観点×find→verify)= harness SOUND**: leak なし・`base` は 8.4275 を再現・
  factorial 分離は正しい・LOO spatial 雲は deploy 忠実(leak でない)と確認。低優先2件を修正(cv_online glob を ns/mk 固定、
  es-holdout を全 arm でクリーン化)。
- **CV harness sanity**: `base` arm = **8.4275**(exp170 と厳密一致)/ exp041 OOF = 8.3492(fold map 一致)。
- full build: 773井全てで k=20 打ち切り augmented **1,292,806 行**(NEW/target NaN=0)。

### honest tw-fold OOF pooled RMSE(2×2 factorial, apply_pp α1/τ85/w_pf.09)

| arm | pooled | between | within | vs base |
|---|---|---|---|---|
| **base**(exp170) | **8.4275** | 6.285 | 5.614 | — |
| +aug | 9.8346 | 7.214 | 6.685 | **+1.41(悪化)** |
| +online | 8.7774 | 6.633 | 5.749 | **+0.35(悪化)** |
| +aug+online | 9.4151 | 7.158 | 6.116 | **+0.99(悪化)** |

- augmentation(+aug−base)= **+1.41ft 悪化** / online 単体(+online−base)= **+0.35ft 悪化** /
  公開NB相当(+aug+online−base)= **+0.99ft 悪化**。
- online 効果(+aug+online − +aug)= **−0.42ft**(online は aug 上では改善方向=公開NBと同じ向き)だが、
  **aug の土台が exp170 では有害すぎ**て net は clean baseline より +0.99 悪い。
- bootstrap P(+aug+online<+aug)=0.637, Δpp mean −0.41[p5 −2.02, p95 +0.82](ノイジー)。
- **between/within ともに悪化**(base 6.285/5.614 → +aug 7.21/6.68)= augmented サンプルが井別レベル offct 学習も井内も劣化させる。

### 機序(なぜ公開NBで効いたのに exp170 では有害か)

- **構造的**: cal zone は MD で ~2372ft と短く(aug md_since: median 837 / max 2372)、一方 **eval zone は ~10000ft**
  (base md_since: median 2458 / max 10052)。cal-zone augmentation は **構造的に短距離レジームに限定**され、
  20-known-point から組んだ **ノイジーな特徴**を持つ → exp170 が最適化されている**長距離 eval レジームを一切代表できず**、
  学習分布を off-task にずらして劣化させる(min_known を上げても cal zone 自体が短いので本質は変わらない)。
- **モデル差**: 公開 LightGBM NB は augmentation を**前提に設計・調整**された弱いベース(CV 9.8)で、aug が正則化として効いた。
  exp170 は既に強い(8.43)= off-distribution 注入は劣化しか生まない([[exp093]] 直交性天井/well-fit モデルへのノイズ注入)。
- **online の価値は既に特徴に内包**: 井別レベル offset(支配的 irreducible 誤差 [[exp105]]/[[exp154]])は exp170 の
  **PS-anchor 済み特徴(uk117_d は PS 既知 anchor / PF は last-known anchor)が既に捕捉**。cal-zone サンプルを足しても
  anchored 特徴が持つ以上の offset 情報は増えず、分布ずれの害だけが残る。

図: `fig_exp174_online.png`(左=4 arm の pooled RMSE, 右=group bootstrap Δ 分布)。

## 結論

- 🔴 **online training / cal-zone augmentation は exp170 HGB に NO-GO**(honest CV, leak-free, harness 検証済)。
  discussion 著者の設定(n_aug_splits=1/min_known=20)を**忠実再現**して測定: augmentation 単体 +1.41ft・online 単体 +0.35ft・
  公開NB相当 +0.99ft、いずれも clean baseline 8.4275 を**悪化**。提出は不要(gain 無し)。
- 🟢 **online 効果の"向き"は再現**(+aug 上で −0.42ft)= 手法自体は機能するが、**exp170 という強いベース + 長距離 eval レジーム**では
  augmentation の土台が有害で net 負。公開NB(弱いベース + aug 前提設計)からの**非転移**。
- ⚠ 上振れレバー(**未検証・低確率**): min_known を大きく/near-PS 中心の n_splits=3 で「よりテスト的な」打ち切りにする案。
  ただし **cal zone が構造的に短い(~2372ft)**ため long-eval レジームは代表できず、機序上は好転しにくい。再ビルド ~2-3h。
- 教訓: 公開NB で効いた手法も**ベースモデルの強さ・特徴の tuning レジーム**に依存する。exp170 の anchored 特徴は
  online の狙い(per-well 較正)を既に内包しており、サンプル水増しは直交情報を足さない。

## ファイル

- `online_training.md` — discussion 原文(online training の説明 + 著者 CV)。
- `rogii-lgbm-aug.ipynb` / `rogii-lgbm-aug-online-training.ipynb` — 公開 LightGBM 実装例(online OFF / ON、差分は cell12 の test-well augmentation)。
- `build_aug_feats.py` — 打ち切り augmented cal-zone 特徴ビルダー(50特徴, parity/augment 両モード, per-well npz cache)。
- `cv_online.py` — 2×2 factorial CV 시뮬레이션 + bootstrap + 図。
- (予定)`build_online_submission_nb.py` / `submission_online_nb.ipynb` — online training 版提出 NB。
