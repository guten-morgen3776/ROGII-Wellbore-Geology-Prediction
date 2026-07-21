# keep=60 ModelB-f 技術実験レポート（和訳）

> 原文: [TECH_REPORT_KEEP60_MODELB_F.md](TECH_REPORT_KEEP60_MODELB_F.md)（中国語）
> 本ファイルはその日本語訳。数値・表構造・スクリプト名は原文のまま保持している。

**日付**：2026-07-18 ～ 2026-07-19
**コンペ**：`rogii-wellbore-geology-prediction`
**アカウント**：`yiyu0716`
**デフォルト復号ハイパーパラメータ**：`KEEP=60`（cluster selector 後の `vp_score` 上位K件。従来のオンライン版はハードコードで 24）
**評価プロトコル**：773井 GroupKFold OOF。WARP/HMM 学習アームは ensemble-replay を含むため、一部の CV は quarantined（隔離扱い）／厳密な OOF ではない
**正式な対照主線**：S00 / EXP2 = WARP35 + strict Scheme2 + ModelB-v2（keep24）→ ローカル OOF **7.101739**、Public LB **6.461**

---

## 1. 要約

本レポートは keep=60 における ModelB ファミリ **f1 / f2 / f3** の学習とゲート行列（ステップ 1–9）、およびそこから派生した Kaggle LB 提出をカバーする。

| モデル | 配合 | 直出し OOF | 由来 |
|------|------|--------:|------|
| **ModelB-f1** | full249 特徴 + full249-anchor sg/member（warp sg なし） | **6.452** | 新規学習 |
| **ModelB-f2** | full249 + full249-anchor sg/member + **warp sg** + cross | **5.855** | keep60 ModelB-v2 を再利用 |
| **ModelB-f3** | **exp249**-anchor sg/member + warp sg + cross | **5.676** | keep60 ModelB-v3 を再利用 |

ゲート最適のローカル結果：

| 構成 | Gate | OOF |
|------|------|----:|
| full249_warp + f3 | PairGate | **6.408** |
| full249_warp + f2 | PairGate | **6.496** |
| full249_warp + f2 | Scheme2 | **7.083**（S00 比 −0.019） |

---

## 2. 背景と動機

### 2.1 オンライン復号における KEEP

オンライン経路（`sg_path_online_lib` / `member_path_online_lib`）では、cluster selector のスコアリング後に以下を行う：

```text
vp_score = tab_score + 0.05 * member_score
keep = sort(vp_score).head(K)   # 従来はハードコードで K=24
→ segmented posterior → ramped move
```

KEEP は分割事後分布（segmented posterior）に入る候補経路の本数を制御し、sg_prop / member 特徴に影響し、ひいては ModelB の学習とゲートに影響する。

### 2.2 前段のアブレーション（中間過程）

正式な f 行列の前に、KEEP 関連の探索をいくつか実施した：

| 実験 | 結論 |
|------|------|
| Diversity TOPK 20/30/60 | top-20 は劣る。top-30 ≤ top-60 → **TOPK=60 を採用** |
| selector 後の keep 24/42/60（sg_path CV） | keep=60 の sg_prop RMSE **6.790** が最良 |
| keep=60 full249 sidecar + ModelB-v2 + Scheme2 | ModelB 直出し 5.855、Scheme2 **7.083** |
| keep=60 Pair + ModelB-v2 | **6.496** |
| keep=60 Pair + ModelB-v3（P01 配合） | **6.408** |
| ModelB-v3 keep60 の直出し LB | Public **7.632**（ゲート適用線より弱い） |

ハードコード `.head(24)` の場所：

- `datasets_upload/rogii-online-common-memberpath-assets-v001/sg_path_online_lib.py`
- `.../member_path_online_lib.py`

実験では monkeypatch により KEEP を 60 に変更しており、資産ファイル本体は書き換えていない。

---

## 3. 記号と配合の定義

### 3.1 Anchor ベクトル

| 名称 | 定義 |
|------|------|
| **full249** | public LGB 5-fold OOF drift |
| **full249_warp / WARP35** | `0.65 * full249 + 0.35 * WARP` |
| **exp249** | `0.60 * full249 + 0.20 * WARP + 0.20 * HMM-exp224` |

### 3.2 ModelB-f 特徴配合（KEEP=60 sidecar）

| ID | base_source（sg/member） | warp sg | cross | 特徴数 | 旧エイリアス |
|----|--------------------------|---------|-------|-------:|----------|
| f1 | full249 | ✗ | ✗ | **295** | `modelb_v1` |
| f2 | full249 | ✓ | ✓ | **329** | keep60 `modelb_v2_warpsg_rel` |
| f3 | exp249 | ✓ | ✓ | **329** | keep60 `modelb_v3_exp249_*` |

### 3.3 ゲートのパラメータ

**Loose PairGate**

```text
α=1.0, cap=±12, margin=0, gap=0, req_wins=1
score = 0.5 * traj_z + 1.0 * gr_z (+ support)
候補の並び：(anchor_slot, modelb_slot)  # 論理名は今も full249 / modelb_v2 を使用
```

**Strict Scheme2**

```text
α=0.70, cap=±6, margin=0.75, gap=0.05, req_wins=1
候補の並び：(anchor, upf_level, sg_prop, upf_sg_modelb, modelb)
うち anchor スロットには full249 / WARP35 / exp249 のいずれかを注入できる
sg_prop は keep60 で再構築した sg_prop_oof を使用
```

---

## 4. 中間過程：sidecar とモデル学習

### 4.1 keep=60 full249 sg + member

- 成果物：`cv/artifacts/keep60_full_scheme2_20260718/full249_anchor_{sg,member}_path_features.parquet`
- オーケストレーション：`cv/keep60_full_scheme2_pipeline_20260718.py`
- 検証：`n_candidates_mean=60.00`、sg_prop RMSE **6.791**

### 4.2 keep=60 WARP-anchor sg

- 成果物：`.../warp_anchor_sg_path_features.parquet`
- warp sg_prop RMSE **7.579**

### 4.3 keep=60 exp249-anchor sg + member（f3 用）

- 成果物：`cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719/exp249_anchor_sidecars/`
- オーケストレーション：`cv/keep60_p01_modelb_v3_pairgate_20260719.py` / `public_train19_exp249_modelb_v3.py`
- アンカー検証：`sg_base_d` / `memb_base_d` と exp249 の max_abs ≈ 0

### 4.4 ステップ 1 — ModelB-f1

```text
学習スクリプト: public_train19_sgpath_member_warp_modelb_v2.py --profiles modelb_v1
sidecar:  keep60 full249 sg + member（warp sidecar はプレースホルダとしてロードのみ、特徴には入れない）
lgb-jobs: 128
OOF:      6.452281  (295 features)
成果物:   cv/artifacts/keep60_modelb_f_matrix_20260719/modelb_f1_full249_sgmember/
```

### 4.5 ステップ 2 — ModelB-f2（再利用）

```text
由来: keep60_full_scheme2_20260718/modelb_v2_keep60/.../modelb_v2_warpsg_rel
OOF:  5.854847  (329 features)
別名: modelb_f2_full249_warp → symlink
資産パック: datasets_upload/rogii-modelb-f2-full249-warp-keep60-assets-v001
Kaggle: yiyu0716/rogii-modelb-f2-full249-warp-keep60-assets-v001
```

旧 keep24 の ModelB-v2（OOF 6.415）に対し、直出しで約 **−0.56** の改善。

### 4.6 ステップ 3 — ModelB-f3（再利用）

```text
由来: keep60_p01_modelb_v3_pairgate_20260719/run_*/modelb_v3_exp249_sgmember_warpsg_rel
OOF:  5.675662  (329 features, exp249 sidecar keep60)
別名: modelb_f3_exp249 → symlink
資産パック: yiyu0716/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001
ローカル別名ディレクトリ: rogii-modelb-f3-exp249-keep60-warpsg-assets-v001
```

注意：学習時の WARP アームは ensemble-replay であり、f3 の CV は quarantined diagnostic（隔離扱いの診断値）である。

---

## 5. ステップ 4–9：ゲート行列の結果

オーケストレーションスクリプト：`cv/keep60_modelb_f_matrix_20260719.py`
総表：`cv/artifacts/keep60_modelb_f_matrix_20260719/STAGE_CV_TABLE.{md,csv}`

### 5.1 Direct baselines

| path | RMSE |
|------|-----:|
| full249 | 7.877 |
| full249_warp | 7.363 |
| exp249 | 7.238 |
| modelb_f1 | 6.452 |
| modelb_f2 | 5.855 |
| modelb_f3 | 5.676 |
| sg_prop_keep60 | 6.791 |

### 5.2 Gate CV 総表

| ステップ | 構成 | PairGate | Scheme2 | Pair applied | Scheme2 applied |
|---:|------|--------:|--------:|-------------:|----------------:|
| 4 | full249 + f1 | **7.159** | **7.639** | 438 | 134 |
| 5 | full249 + f2 | **6.816** | **7.667** | 460 | 135 |
| 6 | full249 + f3 | **6.611** | **7.671** | 468 | 134 |
| 7 | full249_warp + f2 | **6.496** | **7.083** | 438 | 168 |
| 8 | full249_warp + f3 | **6.408** | **7.118** | 436 | 170 |
| 9 | exp249 + f3 | **6.507** | **7.100** | 388 | 110 |

### 5.3 主要な選択（注目セル）

| セル | 選択の分布（論理スロット名） |
|--------|------------------------|
| PAIR full249_warp+f2 | modelb 438 / anchor 335 |
| PAIR full249_warp+f3 | modelb 436 / anchor 337 |
| SCHEME2 full249_warp+f2 | anchor 605, sg 62, modelb 61, upf 24, upf_sg 21 |
| SCHEME2 full249_warp+f3 | anchor 603, modelb 68, sg 62, upf 23, upf_sg 17 |
| PAIR exp249+f3 | modelb 388 / anchor 385 |
| SCHEME2 exp249+f3 | anchor 663, modelb 40, sg 40, … |

### 5.4 解釈

1. **直出し**：f3 < f2 < f1。アンカーが強いほど、また sidecar が豊富なほど GBDT は良くなる。
2. **PairGate**：同一アンカー下では f1→f3 と単調に良くなる。**ローカル最良の Pair = full249_warp + f3（6.408）**。
3. **Scheme2**：ModelB 直出しの利得の取り込みが非常に保守的。raw full249 をアンカーにすると Scheme2 は全面的に悪化する（~7.64–7.67）。
4. **full249_warp + f2 の Scheme2 = 7.083** は keep60 EXP2 を再現しており、S00（7.102）に対して −0.019 にとどまる。
5. **exp249 を Scheme2 のアンカーにした場合**（7.100）は WARP35+f3 の Scheme2（7.118）よりわずかに良いが、Pair では依然 WARP35+f3 に及ばない。
6. 過去の経験則：**Pair がローカルで良く見えるときでも、LB 上のリスクは Scheme2 より高い**（P01 keep24 の LB 6.012 vs S00 6.461 を参照）。

---

## 6. Kaggle デプロイと LB 提出

### 6.1 提出済みエントリ（本ドキュメントのパッケージ時点）

| ref | 説明 | ローカル CV | Public |
|-----|------|--------:|-------:|
| 54821842 | ModelB-v3/f3 **直出し** keep60 | 5.676 | **7.632** |
| 54833215 | full249_warp + **f2 PairGate** keep60 | 6.496 | PENDING* |
| 54833216 | full249_warp + **f2 Scheme2** keep60 | 7.083 | PENDING* |
| 54833281 | full249_warp + **f3 PairGate** keep60 | 6.408 | PENDING* |

\*パッケージ時点では PENDING。Kaggle の submissions ページの表示を正とすること。

歴史的な対照：

| 提出 | Public |
|------|-------:|
| S00 Scheme2 WARP35+v2 keep24 | **6.461** |
| P01 Pair WARP35+v3 keep24 | **6.012** |
| Pair WARP35+v2 keep24 | 6.535 |

### 6.2 デプロイ用 Kernel

| Kernel slug | 内容 |
|-------------|------|
| `yiyu0716/rogii-modelb-v3-direct-keep60-v001` | f3 直出し、KEEP=60、ゲートなし |
| `yiyu0716/rogii-modelb-f2-pairgate-warp35-keep60-v001` | WARP35 + f2 Pair |
| `yiyu0716/rogii-exp2-scheme2-warp35-modelb-f2-keep60-v001` | WARP35 + f2 Scheme2 |
| `yiyu0716/rogii-modelb-f3-pairgate-warp35-keep60-v001` | WARP35 + f3 Pair |

オンライン側の共通処理：

1. `KEEP=60` を monkeypatch（`patch_keep`）
2. 対応するアンカーの sg/member（および warp sg）を再構築
3. 5-fold LGB の平均 →（オプションで）Pair / Scheme2
4. `tvt = last_tvt + drift`。private-safe（隠れターゲットの使用なし）

---

## 7. コードと成果物の索引

### 7.1 オーケストレーション / 学習

| ファイル | 役割 |
|------|------|
| `cv/keep60_modelb_f_matrix_20260719.py` | f1 学習 + f2/f3 の別名付け + ステップ 4–9 のゲート行列 |
| `cv/keep60_full_scheme2_pipeline_20260718.py` | keep60 の full249/warp sidecar + f2 学習 + EXP2 Scheme2 |
| `cv/keep60_p01_modelb_v3_pairgate_20260719.py` | keep60 の exp249 sidecar + f3 学習 + P01 Pair |
| `cv/public_train19_sgpath_member_warp_modelb_v2.py` | f1/f2 の学習エントリポイント（profiles: modelb_v1 / warpsg_rel） |
| `cv/public_train19_exp249_modelb_v3.py` | f3 の学習エントリポイント |
| `cv/scheme2_candidate_pool_experiments_20260716.py` | Scheme2 / Pair の中核実装 |
| `cv/warp35_anchor_modelb_experiments_20260717.py` | `run_one` / LOOSE_PAIR |

### 7.2 主な Artifacts

```text
cv/artifacts/keep60_full_scheme2_20260718/           # sidecars + f2 + EXP1/EXP2
cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719/ # f3 + P01 Pair
cv/artifacts/keep60_modelb_f_matrix_20260719/        # f 行列の総表と 12 個の gate セル
```

### 7.3 本パッケージの内容

```text
documentation_package_20260719_keep60_modelb_f/
  TECH_REPORT_KEEP60_MODELB_F.md          # 本ドキュメント
  artifacts/                              # CV 表、gate summary、aliases
  handoffs/                               # 過程の HANDOFF
  code/cv/                                # オーケストレーションと依存スクリプト
  code/kernels/                           # 提出済みの keep60 kernels
  assets_meta/                            # モデル資産の manifest（大きなモデル重みは含まない）
  MANIFEST.txt
```

大きなモデルの fold 重み（数十 MB）はドキュメントパックに含めていない。完全なパスは `ASSET_ALIASES.json` と `datasets_upload/` を参照。

---

## 8. 再現コマンド（抜粋）

```bash
# 全行列（資産があれば再学習をスキップ）
/root/rogii/.venv_gbdt/bin/python -u cv/keep60_modelb_f_matrix_20260719.py --n-jobs 128

# ゲートのみ
... --gates-only

# 結果
cat cv/artifacts/keep60_modelb_f_matrix_20260719/STAGE_CV_TABLE.md
```

ハードウェアの前提：最大 **128 / 132** コアまで利用可能。

---

## 9. 決定ボード（2026-07-19 時点）

```text
正式な主線の対照：S00 Scheme2 LB 6.461 / local 7.102

keep60 のローカル値：
  f3 direct 5.676 | f2 direct 5.855 | f1 direct 6.452
  best Pair:  WARP35 + f3 = 6.408
  行列中の best Scheme2: WARP35 + f2 = 7.083 (S00 比 −0.019)
  exp249 + f3 Scheme2 = 7.100（近い）

LB（スコア確定済み）：
  f3 direct keep60 → 7.632（ゲート適用外の直出し。明らかに劣る）
  f2/f3 Pair および f2 Scheme2 keep60 → 提出時点で PENDING

リスク：
  Pair がローカルで Scheme2 を上回るとき、履歴上は LB の変動がより大きくなりうる
  f3 の学習 WARP アームは厳密な OOF ではない → quarantined
```

---

## 10. 付録：ステップ対照チェックリスト

| # | ユーザ要件 | 実装状況 | 主要 CV |
|---|----------|----------|---------|
| 1 | full249 → ModelB-f1 keep60 | ✅ 新規学習 | direct **6.452** |
| 2 | full249+warp → ModelB-f2 keep60 | ✅ 再利用 | direct **5.855** |
| 3 | exp249 → ModelB-f3 keep60 | ✅ 再利用 | direct **5.676** |
| 4 | full249 + f1 Scheme2 & Pair | ✅ | Pair 7.159 / Scheme2 7.639 |
| 5 | full249 + f2 Scheme2 & Pair | ✅ | Pair 6.816 / Scheme2 7.667 |
| 6 | full249 + f3 Scheme2 & Pair | ✅ | Pair 6.611 / Scheme2 7.671 |
| 7 | full249_warp + f2 Scheme2 & Pair | ✅ + LB 提出済 | Pair 6.496 / Scheme2 7.083 |
| 8 | full249_warp + f3 Scheme2 & Pair | ✅ Pair は LB 提出済／Scheme2 はローカルのみ | Pair 6.408 / Scheme2 7.118 |
| 9 | exp249 + f3 Scheme2 & Pair | ✅ ローカル | Pair 6.507 / Scheme2 7.100 |

---

*ドキュメント生成：2026-07-19 · ワークスペース `/root/rogii`*

---

## 訳注（原文にない補足）

- **「直出し（直出）」** = ゲート（Pair/Scheme2）を通さず ModelB の予測をそのまま提出する構成。
- **quarantined** = 学習側の WARP アームが ensemble-replay のため厳密な OOF になっておらず、他手法と横並び比較してはいけない診断値、という意味の隔離ラベル。f3 の direct 5.676 に対し実測 Public LB が 7.632（+1.96）である点はこの注意書きと整合する。
- **applied** = ゲートがアンカーから別候補へ乗り換えた井戸数（全 773 井中）。Pair は 436–468 井（56–61%）と積極的、Scheme2 は 110–170 井（14–22%）と保守的。
