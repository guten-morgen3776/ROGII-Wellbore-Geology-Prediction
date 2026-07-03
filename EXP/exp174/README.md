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

### RUN 1 — 著者設定 忠実再現(k=min_known=20 打ち切り, cal-zone aug 1,292,806行)= NO-GO

| arm | pooled | vs base |
|---|---|---|
| **base**(exp170) | **8.4275** | — |
| +aug | 9.8346 | **+1.41(悪化)** |
| +online | 8.7774 | +0.35 |
| +aug+online | 9.4151 | +0.99 |

- online 効果(+aug+online − +aug)= **−0.42ft**(aug 上では改善方向=公開NBと同じ)だが、**aug の土台が有害**で net 負。
- **★根本原因(RUN 1 の失敗理由)**: k=20 打ち切りは cal zone の **垂直/ビルド区間**([[data-preps-includes-build-and-lateral]]:
  pre-PS 中央値1702ft=ビルド丸ごと+水平ラテラル630ft)に当たり、合成 eval の target が **|Δ| mean 546.7ft**
  (実 eval=水平ラテラルは **|Δ| mean 11.2ft**)= **50倍の off-distribution ラベル**で HGB を汚染。
  cf. 実 eval は全て水平内([[data-preps-includes-build-and-lateral]])。公開 LightGBM(弱ベース CV9.8/n_aug=3 で near-PS 打ち切りも含む)は
  この汚染を薄めつつ許容していたが、強い exp170 では致命的。**これは "online が効かない" のではなく "augmentation の作り方のバグ"**。

### RUN 2 — ★lateral 修正(水平ラテラル部分のみで打ち切り, `--lateral`, 348,764行)= online 機能

打ち切りを **incl≥85° の水平ラテラル cal zone のみ**に限定 → 合成 eval が実 eval と同レジーム(**aug |Δ| mean 4.93ft**, target NaN0)。

| arm | pooled | between | within | vs base |
|---|---|---|---|---|
| **base**(exp170) | **8.4275** | 6.285 | 5.614 | — |
| +aug(lateral) | 8.4878 | 6.362 | 5.618 | +0.060 |
| +online(lateral) | 8.4431 | 6.335 | 5.581 | +0.016 |
| **+aug+online(lateral)** | **8.4192** | 6.291 | 5.595 | **−0.008(僅かに改善)** |

- augmentation の害が **+1.41 → +0.06 に消滅**(ビルド汚染除去)。
- **online 効果(+aug+online − +aug)= −0.069ft, bootstrap P(改善)=0.911**[Δ mean −0.065, p5 −0.15, p95 +0.017]= **頑健**・公開NBと同じ向き。
- **+aug+online 8.4192 が clean baseline 8.4275 を僅かに下回る(−0.008)** = online training は exp170 でも **net で効く**(ただし n_splits=1 では利得は微小)。

図: `fig_exp174_online_lat.png`(lateral 4 arm + bootstrap)。RUN1(k=20)の数値は `cv_online_results_k20build.csv`。

## 結論

- 🟢 **online training は exp170 HGB でも機能する(あなたの疑問が実装バグを炙り出した)**。当初 RUN1 で「NO-GO」と報告したのは誤りで、
  真因は **k=20 打ち切りがビルド区間を合成 eval にして target を 50倍汚染**していたこと(online の失敗ではない)。
  **lateral 修正**(水平部分のみ打ち切り=[[data-preps-includes-build-and-lateral]] と整合)で augmentation の害が消え、
  **online 効果 −0.069ft(P=0.911 頑健)/ +aug+online が base を −0.008 下回る**。公開NB の報告(online 改善)と**向き・機序が一致**。
- 🟡 **ただし net 利得は微小**(n_splits=1 lateral で −0.008ft)。online が効く土台の +aug 自体がまだ +0.06 で、強い exp170 では伸びしろが小さい。
  公開NB の −0.16 は弱ベース基準の値で、絶対 RMSE では exp170(8.43)に遠く及ばない。
- ⚠ **上振れレバー(次手)**: **n_splits=2-3 の lateral**(near-PS 含む複数打ち切りで adaptation サンプル増)。公開NB の default は n_aug=3。
  RUN2 は 1 点のみ → 複数点で online 効果が増幅する可能性(~2-3h 再ビルド)。もう一つは **実 test への LB 実測**(domain adaptation は
  CV 시뮬より実 test で効きうる=discussion の一貫報告、[[feedback-thin-tail-is-variance-not-zero-expectation]])。
- 教訓: **「公開NBで効いた」を移植する時は augmentation の合成 eval が本物の eval と同レジームか必ず検証せよ**。
  この競技の cal zone はビルド+短い水平([[data-preps-includes-build-and-lateral]])で、素朴な打ち切りはビルドを掴む。target 分布の照合が gate。

## ★提出NB(`submission_online_nb.ipynb`)— aug+online training 版(lateral)

RUN2(lateral n_splits=1)の **+aug+online**(honest CV 8.4192)を **ノート内で 学習→推論→submission.csv**。
生成元 = `build_online_submission_nb.py`(検証済み `submission_aug50_nb.ipynb` のセルを verbatim 再利用 + 追加3セル:
train-aug parquet ロード / test-online-aug 生成(水平ラテラル打切り)/ HGB を base+train-aug+online-aug で学習)。

- **アタッチ**: ①コンペデータ ②`exp170_train_aug50.parquet`(base train, ~490MB, 必須) ③**`aug_lat_si0_ns1_mk20.parquet`(train-aug lateral, ~75MB, 必須)**。koolbox/LGB/CB/torch/ネット不要・CPU。
- **ローカル端到端 smoke(3井sample, `_smoke_online.py`/`smoke_online.log`)= PASS**(118s): 全10コードセル実行、
  online-aug 3/3井 1,189行 **|target| mean 3.84**(水平=汚染なし)、pool=base3.78M+train-aug348k+online-aug=4.13M で HGB refit、
  submission.csv 14151行=sample一致・id集合一致・NaN無し・tvt∈[11598,12240]。→ `smoke_submission_online.csv`。
- **静的監査 PASS**: 禁止依存なし(LGB/CB/torch/koolbox/ネット)、`cache=True` なし、UK は `ref.drop(index=w)` LOO、
  online-aug は既知 `TVT_input` のみ target 化(隠しゾーン真値不使用=leak-free)、temp は cwd(`_tmp_online_aug`)。
- ⚠ **コスト**: 隠し井あたり (real-eval 特徴 + online-aug 特徴)= exp170 提出の **~2倍**(PF を2回)。9h 逼迫時は `N_SEEDS`=64。
  online-aug は水平ラテラルのみ(short cal-tail)なので real-eval より軽め。
- **★LB 実測(2026-07-03)= public LB 8.831**(honest CV 8.4192, LB−CV=+0.41)。
  - **online training が LB で機能**: exp170 standalone(CV 8.4275 / LB 8.853)から **LB −0.022 改善**。
  - honest CV の予測(+aug+online − base = −0.008)を **LB 改善(−0.022)が上回った** = **domain adaptation は CV 시뮬より実 test で効く**
    (discussion 勢の「online で一貫改善」報告と一致・[[feedback-thin-tail-is-variance-not-zero-expectation]] の「実 test で効きうる」を裏付け)。
  - LB−CV=+0.41 は exp170(+0.43)の uk117 spatial 楽観をほぼ継承(online 追加では殆ど変わらず)。
  - ただし利得は微小(LB −0.022)で **本命 blend(exp094 8.545)には及ばず**、standalone 単一HGB としては exp170 8.853 を更新。
  - **結論の確定**: online training は exp170 でも(小さく)効き、**LB へ転移する**。当初 RUN1 の NO-GO は online の失敗でなく
    「素朴 k=20 打ち切りがビルド区間を掴む」実装バグだった、という exp174 の核心が LB でも裏付いた。

## ファイル

- `online_training.md` — discussion 原文(online training の説明 + 著者 CV)。
- `rogii-lgbm-aug.ipynb` / `rogii-lgbm-aug-online-training.ipynb` — 公開 LightGBM 実装例(online OFF / ON、差分は cell12 の test-well augmentation)。
- `build_aug_feats.py` — 打ち切り augmented cal-zone 特徴ビルダー(50特徴, `--parity`/augment/`--lateral` モード, chunk cache)。
- `cv_online.py` — 2×2 factorial CV 시뮬레이션 + bootstrap + 図(env `AUG_LAT=1` で lateral scheme を読む)。
- `wf_aug/aug_si0_ns1_mk20.parquet`(RUN1 k=20, 1.29M行)/ `wf_aug/aug_lat_si0_ns1_mk20.parquet`(RUN2 lateral, 348k行, **提出アタッチ**)。
- `cv_online_results_lat.csv` / `fig_exp174_online_lat.png`(RUN2)/ `cv_online_results_k20build.csv`(RUN1)。
- `build_online_submission_nb.py` → `submission_online_nb.ipynb` — aug+online 提出NB(生成器 / 提出NB)。
- `_smoke_online.py` / `smoke_online.log` / `smoke_submission_online.csv` — 提出NB のローカル端到端 smoke。
