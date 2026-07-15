# exp231 — exp218 CatBoost の **PF 特徴を GPU 版に差し替え**て 773 井 CV を測る

## 施策（ユーザ依頼）

> exp218 の CB について、**特徴量として使っている PF 系統を GPU 版に差し替えて学習し、773 井 CV を計測**する
> スクリプトを作成する。（GPU 版の定義 = **忠実 GPU ポート(exp180 pf_cuda)**、CB 学習は **Kaggle 1 本完結**）

**変更するのは PF 特徴の生成エンジンだけ。** 学習器(CatBoost deployed combo)・特徴セット・点集合(exp034 773 井 3.78M 点)・
typewell 5-fold・早期停止 well-holdout(同一 `default_rng(0)`)・後処理 `apply_pp(α1/τ85/w_pf.09)`・
exp041 blend・評価(pooled RMSE + between/within)は **exp218 と完全同一**。

## ★なぜやるか（exp230 の律速を外すため）

[EXP/exp230/README.md](../exp230/README.md) が明示している通り、exp230(team 最良 exp226 の高速化版)の**新しい律速は
CB アームの「テスト特徴生成」**＝ per-well の 128seed×500particle **CPU PF が 90〜135 分**。GPU PF アームは同じ隠し井の
`combined` を**既に計算済**で流用できるのに、**CB が numba-MT 実現値の特徴で学習済**なので train/test の実現がズレて使えない。

> exp230 README: 「ただし CatBoost は numba-MT 実現値の特徴で学習済みで、GPU は xoroshiro128p …
> **やるなら train 特徴も GPU で作り直して再学習が要る** → 今回はやらない」

**exp231 はその「train 特徴も GPU で作り直して CB を再学習する」ステップ**。CV が中立なら exp230 の CB アームは GPU PF を
流用でき、推論が **≈3.0-3.5h → ≈1.7h**（−100 分）になる。

**判定軸**: `pf_gpu` − `pf_cpu` が **wash(|Δ|≲0.05)なら 🟢 GO**。[[exp186]]「numba↔GPU 差はほぼ全部 RNG stream 実現差＝
制御不能・期待値中立」より、**改善を狙う実験ではなく「中立性を確認して deploy 一貫性を得る」実験**。

## 差し替え対象の特定（★重要な発見）

exp218 が食う PF 由来列は 7 つあるが、**importance 刈込を生き残って deployed 特徴セットに入っているのは 2 つだけ**：

| 列 | aug_top50 / aug_top30 | top50+exp195+pf | 生成元 |
|---|---|---|---|
| **`pf_combined_d`** | ✅ **idx 1（2 番目に重要）** | ✅ | exp166 `run_store(variant='combined')` = **REF=1 自ビルド×型井 ramp** |
| **`pf_seedstd`** | ✅ idx 8 | ✅ | 128 seed の点別 std |
| `pf_base_d` / `pf_lik_s3,s8,s12_d` / `pf_selector_d` | ❌ 刈込済 | ✅ | likpf 多スケール / beam 混合 |

→ **`pf_combined_d` が主役**。ところが **exp180/pf_cuda.py は combined(REF=1) を実装していない**（base のみ）ので、
そのままでは本実験が成立しない。

### ★ユーザ指定からの逸脱申告：エンジンは exp219/gpu を使う

ユーザ指定は「忠実 GPU ポート(exp180 pf_cuda)」。実装では **[EXP/exp219/gpu/pf_gpu_engine.py](../exp219/gpu/pf_gpu_engine.py)
の momentum engine を vendor** した（[pf_gpu_engine231.py](pf_gpu_engine231.py)）。理由 3 点：

1. exp219 の kernel は **exp180 の fused kernel を verbatim 継承**（exp219/gpu README:4）。`pn_mult=1.0, variant='base'` は
   exp180 と **同一アルゴリズム** → **verify231 T2 でビット一致を実測**（max|Δ| = 0.0）。つまり「忠実 GPU ポート」の要件は満たす。
2. exp180 には **combined が無い** → 主役の `pf_combined_d` が作れない。
3. **exp230 が推論時に実際に回すのがこの exp219 GPU エンジン**。train も同じエンジンで作れば train/test 実現が揃う＝
   本実験の狙い（−100 分）そのもの。

vendor 版で足したのは **`with_std`（= `pf_seedstd`）と `with_liks`（診断用）だけ**。カーネル本体は原本と
**ソース等価**であることを verify231 T1 でゲートしている（drift 検出）。exp219/exp230 のファイルは**一切触っていない**。

## ★副産物の発見：exp219/exp230 の GPU カーネルは CUDASIM で検証できない

![cudasim](fig_exp231_cudasim_aliasing.png)

numba の **CUDASIM は `cuda.shared.array` の割当を「呼び出し元の行番号」でキーイング**する。exp219 の kernel は

```python
pos = cuda.shared.array(TPB, dtype=POS_DT); rate = cuda.shared.array(TPB, dtype=CMP_DT)   # ← 同一行
```

と `;` で同一行に並べているため、CUDASIM では **`pos`↔`rate` / `w`↔`buf` / `pos2`↔`rate2` が同じバッファにエイリアス**し、
PF が完全に破綻する（粒子が clip 境界に張り付き、**log_lik が正**＝数学的に不可能な値になる。実測 exp180 比 **623 ft** ズレ）。

- **実 GPU では別々に確保されるので exp219 自体は正しい**（LB 8.143 の実績が証拠）。**CUDASIM 限定の artifact**。
- 含意: **exp219/exp230 の GPU カーネルにローカル CUDASIM で smoke を当てても意味が無い**（常に壊れて見える）。
- exp231 の vendor 版は**宣言を 1 行ずつに割った**（実 GPU では完全な no-op）。これで CUDASIM 検証が機能し、
  exp180 とのビット一致ゲート（T2）が実際に通った。

## 実装

| ファイル | 役割 |
|---|---|
| [pf_gpu_engine231.py](pf_gpu_engine231.py) | GPU PF エンジン（exp219/gpu vendor + `with_std`/`with_liks` + 1行1宣言）。`build_setup`(REF=1 の自ビルド参照)も同梱 |
| [build_matrix231.py](build_matrix231.py) | **ローカル**: Kaggle 用 `exp231_matrix.npz`(665MB) を作る。exp218 の tuning matrix + PF 差替に要るメタ |
| [build_cv_nb.py](build_cv_nb.py) | **Kaggle NB** `exp231_gpu_pf_cv.ipynb` を生成（8 セル、パスは冒頭 1 セルに集約） |
| [verify231.py](verify231.py) | GPU 無しのローカル検証（CUDASIM）。**22/22 PASS** |
| [smoke_nb.py](smoke_nb.py) | 生成 NB の全ロジックを CPU PF エンジンに差し替えて実行。**17/17 PASS** |
| [make_fig_cudasim.py](make_fig_cudasim.py) | 上の CUDASIM エイリアシング図 |

### `pf_selector_d` は beam を再計算せずに作れる（恒等式）

selector は絶対値空間でアフィン、persistence の delta は 0 なので

```
pf_selector_d = (1−hold_w)·[ (1−beam_w)·(likpf_{scale} − last) + beam_w·(beam − last) ]
```

**beam(exp023, RNG 無しの決定論・PF 非依存)と selector 係数はローカルで一度計算して matrix に同梱**した。
→ Kaggle では GPU PF の likpf を差し込むだけで selector が作れ、**beam 成分は CPU/GPU 両アームでビット同一**が保証される。
`build_matrix231.py` はこの式で **cached CPU の `pf_selector_d` を 3.78M 点全部で再構成し max|Δ| = 7.03e-06(float32 丸め)** を確認済。

### 差し替え **対象外**（明示）

`pf_ancc_delta` / `pf_vs_z` / `tdpf-4` / `tdpf-8` は**継承 base parquet 由来の別系統 PF**（公開 NB の ANCC PF）で、
我々の exp160 PF ではない。特に `pf_ancc_delta` は **`apply_pp` の中でも w_pf=0.09 で混ざる**ため、触ると
「PF 特徴の差替」以外の要因が同時に動く。**固定**（＝ A/B を 1 軸に保つ）。

## 検証（ローカル・GPU 無し）

**verify231.py — 22/22 PASS**

| ゲート | 内容 | 結果 |
|---|---|---|
| T0 | ハイパラ定数が `pf_common` と一致 | PASS |
| T1 | vendor 版 kernel が exp219 原本と**ソース等価** | PASS (2212 chars 一致) |
| **T2** | **base が exp180/pf_cuda とビット一致**（＝ユーザ指定の忠実ポートと同一） | **PASS (max\|Δ\|=0.0)** |
| **T3** | **REF=1(build ramp)の厳密検証**（再実装せずに自己整合で）: (a) `ggb≡gg, w=1` → base とビット一致 / (b) `ggb≡gg+C, w` → `gr−wC` の base と一致(3.6e-12) / (d) `has_build=False` → base とビット一致 | **PASS**（(b) は非自明: combined−base = 0.178 ft） |
| T4 | `with_std`(= `pf_seedstd`) が per-seed std と一致 | PASS (max\|Δ\|=0.0) |
| T5 | `build_setup` が exp170 の実装と一致（ggb/w_steps/a0b/a1b） | PASS |

**smoke_nb.py — 17/17 PASS**。生成 NB の特徴組立セルを **CPU PF エンジン(exp166 = exp170 が実際に使ったもの)** で走らせると、
**キャッシュ済 CPU 列を再現**する：

| 列 | max\|Δ\| vs cached |
|---|---|
| pf_base_d / pf_lik_s3,s8,s12_d / pf_combined_d / pf_seedstd | **0.000e+00（ビット一致）** |
| pf_selector_d | 1.9e-06（float32 丸め） |

→ prep / build_setup / scale 対応 / selector 合成式 / seedstd / 点スライスの**組立ロジック全体が正しい**。
Kaggle では engine を GPU に戻すだけ。

## Kaggle 実行手順

1. `EXP/exp231/exp231_matrix.npz`(665MB) を Kaggle データセット（例 slug `exp231-matrix`）にアップロード。
2. `exp231_gpu_pf_cv.ipynb` を上げ、**コンペデータ** と **exp231-matrix** をアタッチ、**Accelerator = GPU**。
3. 冒頭「🗂️ パス設定」セルの `MATRIX_PATH` を実 slug に合わせる（**直すのはここだけ**）。
4. Run。GPU が無ければ [1] の preflight で**即停止**する（exp230 の「静かに劣化した submission」の教訓）。

**想定実行時間**: GPU PF(base+combined, 773 井×128 seed) ≈ 10-20 分 ＋ CatBoost GPU 5-fold × 2 arm × 3 config(=30 fit) ≈ 45-60 分
→ **合計 ≈ 1-1.5 時間**（9h 制限に十分収まる）。

### 📤 出力（→ `/kaggle/working`）— ★GPU 版の学習データは後続で流用できる形で出す

| ファイル | 中身 | 用途 |
|---|---|---|
| **`exp231_matrix_gpu.npz`**(~650MB) | 入力 matrix と**同一スキーマ**で **PF 列だけ GPU 版に差し替えた学習行列**（X / target / well / folds / es_wells / d41 / cfg_* …）。`pf_source="gpu"` を刻印 | ★**学習データの流用**。後続 NB は `MATRIX_PATH` をこれに向けるだけで GPU-PF 学習を再現できる（exp218 `build_tune_nb` / 提出 NB にもそのまま差せる） |
| **`exp231_pf_gpu_feats.npz`**(~100MB) | GPU PF **7 列**（3,783,989 点・exp034 点順）＋ 井スライス（`wells/w_start/w_end/last`）＋ メタ（engine/n_seeds/prec/rng_seed/scales） | ★軽い方。既存の行列に**列だけ差し込みたい**場合 |
| `exp231_results.csv` / `fig_exp231_cv.png` | 773 井 honest CV の結果表・図 | 判定 |

`pf_source="gpu"` の刻印は **CPU 版 matrix との取り違え防止**（両者は同一スキーマなので見分けがつかない）。

---

# ★結果（Kaggle GPU 実測, 2026-07-13）

## 1. PF 特徴 standalone（773 井 pooled RMSE, persistence = 15.9099）

| 列 | corr(CPU,GPU) | RMSE_cpu | RMSE_gpu | Δ |
|---|---|---|---|---|
| `pf_base_d` | +0.9872 | **10.7248** | **10.8123** | +0.0875 |
| `pf_lik_s3_d` | +0.9821 | 10.8915 | 10.9680 | +0.0764 |
| `pf_lik_s8_d` | +0.9911 | 10.6974 | 10.7778 | +0.0805 |
| `pf_lik_s12_d` | +0.9932 | 10.7268 | 10.8073 | +0.0806 |
| **`pf_combined_d`** | +0.9817 | **10.5195** | 10.6276 | **+0.1081** |
| `pf_selector_d` | +0.9898 | **10.1683** | 10.2152 | +0.0470 |
| `pf_seedstd` | +0.9874 | (spread: mean 3.632 → 3.614) | | |

★**二重の外部一致で「差替が忠実」であることが確定**:
- **CPU 側**が exp170 の正準期待値（base **10.7248** / combined **10.5195** / selector **10.1683**）と**小数4桁まで一致**
  → 基準アームの列は exp160/exp170 の正準 PF そのもの。
- **GPU 側** `pf_base_d` = **10.8123** が、[exp219/gpu README](../exp219/gpu/README.md) の独立実測
  **「base : Kaggle 実測 10.8123 (= exp181)」と完全一致** → vendor したエンジンは **exp230 が推論で回すのと同一の実現値**を出す
  （＝ train/test の PF 実現が揃う＝本実験の前提が成立）。
- Δ = **+0.05〜+0.11**、相関 0.98〜0.99 ＝ [[exp186]] の「numba↔GPU 差はほぼ全部 **RNG stream 実現差**（≈+0.09・制御不能・期待値中立）」の通り。
  **手法の劣化ではなく別の draw**。

**GPU PF 実行時間**: 773 井 × 128 seed で **base 245s + combined 273s = 8.6 分**（prep 76s 込みで ~10 分）。

## 2. CatBoost 773 井 honest CV（GPU, deployed combo params）

| config | PF列 | pf_cpu | pf_gpu | **Δ(gpu−cpu)** | blend(cpu→gpu) | iters(cpu→gpu) |
|---|---|---|---|---|---|---|
| **aug_top50**(deployed) | 2 | 8.1969 | 8.2125 | **+0.0156** | 7.8705 → 7.8830 | 536 → 480 |
| aug_top30 | 2 | 8.1924 | 8.2442 | +0.0518 | 7.8704 → 7.9026 | 537 → 397 |
| top50+exp195+pf | 7 | 8.2806 | 8.2867 | **+0.0061** | 7.9492 → 7.9591 | 469 → 321 |

**standalone の +0.09 が CB では +0.016 に希釈**（deployed の aug_top50 が食う PF 列は 2 本だけなので当然）。

★**config 別 Δ の順序に整合的な説明が付く**（＝偶然でない）:
- `top50+exp195+pf`(PF **7** 列) が **Δ 最小 +0.0061** … PF 列が 7 本あり互いに相関 → CB が**実現ノイズを平均化**できる。
- `aug_top50`(PF 2 列) +0.0156 … standalone 劣化が最大の `pf_combined_d`(+0.108, 重要度 #2) がほぼ素通り。
- `aug_top30`(PF 2 列) が **Δ 最大 +0.0518** … 非 PF 特徴が 30 本しかなく**代替が効かない**。
- `iters` も pf_gpu で一貫して早く止まる（536→480 / 537→397 / 469→321）＝ 信号がわずかに薄いことと符合。
→ **「代替特徴が少ないほど PF の実現ノイズが素通りする」**。

## 3. ★判定: 🟢 **GO**

deployed(`aug_top50`)で **Δ = +0.0156**（blend でも +0.0125）＝ 事前に決めた wash 帯(|Δ|≲0.05)の中。

- **コスト**: CB アーム単体で CV **+0.016**（exp226/exp230 のブレンド内では CB の重みでさらに希釈）。
- **リターン**: exp230 の **CB テスト特徴生成 90-135 分を削減**（GPU PF アームの `combined` を流用可能に）→ **≈3.0-3.5h → ≈1.7h**。
- 使い方: exp230 の CB を **`exp231_matrix_gpu.npz`（= PF 列 GPU 版の学習行列）で学習し直す**だけ。

## 4. ⚠ 未解決として残す 1 点

`pf_cpu × aug_top50 = 8.1969` は exp218 の参照 **8.2251** より **0.028 良い**（best_iter も 536 vs 459 と違う）。
- 特徴側は §1 で **正準値と 4 桁一致**が取れているので、**ズレは CatBoost-GPU の段だけに閉じている**
  （GPU CatBoost の run 間非決定性 or Kaggle の catboost バージョン差。原因は**未特定**）。
- **判定に使う Δ は同一 NB・同一エンジン・同一 run 内のペア比較なので影響を受けない**。
- ただし **exp231 の絶対値を exp218 の絶対値と直接比較してはいけない**。

## 5. 残る限界

- Δ の**厳密な有意性**は出していない（per-point OOF を保存していないため paired bootstrap 未実施）。
  exp218 の bootstrap（Δ=−0.115 に対し CI95 [−0.269, +0.043]）から見て **+0.016 はノイズ域**と判断し、再実行はしていない。

---

# 提出 NB（単一 CB × GPU-PF standalone）

[submission_exp231_cb_gpupf_nb.ipynb](submission_exp231_cb_gpupf_nb.ipynb) — 生成元 [build_submission_nb.py](build_submission_nb.py)

= exp218 提出NB（単一 CatBoost, **LB 8.011**）の **PF を CPU numba → GPU** にし、**学習を `exp231_matrix_gpu.npz`**
（＝ PF 列が GPU 版の学習行列）に切り替えたもの。**exp218 との差は PF の実現だけ**なので、LB で clean な A/B になる。

- honest CV = **8.2125**（CPU-PF 版 8.1969 に対し Δ+0.0156）。**LB が 8.01〜8.06 に収まれば「GPU-PF 化はスコア中立」が LB でも確定**し、exp230 の高速化が確定する。
- **狙いは速度**: テスト特徴の PF が **90-135 分（CPU）→ 2-3 分（GPU, 200 井）**。

## exp218 提出NB からの差分（他セルは byte 完全流用）

| セル | 変更 |
|---|---|
| intro / 🗂️ パス設定 | アタッチを **`exp231_matrix_gpu.npz`** に（**`exp202_train_aug50.parquet` は PF が CPU 版なので使用禁止**）。`PREC`/`RNG_SEED` もここに集約 |
| **+ GPU PF エンジン**（PF エンジンセルの直後に挿入） | `pf_gpu_engine231.py` を埋め込み。★`build_setup`/`prep_well`/`combine` は **NB 側（exp202 検証済）を温存**するため、engine 側のそれらは**埋め込まない**（シグネチャが違うので上書きすると壊れる） |
| cfg_train | parquet fast-path → **npz から Xtr/y/well/md_since/pf_ancc_delta/TRAIN_MED**。★`pf_source=="gpu"` を **assert**（CPU 版と同一スキーマで見分けが付かないため） |
| cb_train | 同一プロトコル（`default_rng(0)` で 10% well-holdout 早停止 → best_iter → 全 train 再fit）を npz 上で |
| TEST 特徴 | per-well CPU `run_store` → **GPU batched**（base→`pf_seedstd` / combined→`pf_combined_d`）。build_well / e70 / exp195 は exp218 と同一 |

## 検証（[smoke_submission.py](smoke_submission.py) — 29/29 PASS）

| ゲート | 結果 |
|---|---|
| **S3 ★train 側（exp231 `build_setup`）と test 側（NB `build_setup`）が同一の自ビルド参照を作る** | **`ggb`/`w_steps`/`a0b`/`a1b` すべて max\|Δ\|=0.0** — ここがズレると train/test の PF が別物になり本 NB の前提が崩れる |
| S2 埋め込みセルが exec でき、**GPU エンジンが NB の `build_setup`/`prep_well` を上書きしない** | PASS |
| S4 `_build_grid` の上書きが数値同一 | PASS |
| S5 **CPU 版 matrix を掴んだら assert で停止** / GPU 版で疎通・persistence 15.9099・ES=77/773 井 | PASS |
| S1 パス集約(2 定義)・parquet 不使用・`__file__` 無し・出力 `submission.csv` | PASS |

## Kaggle 実行手順

1. exp231 CV NB の出力 `exp231_matrix_gpu.npz`(783MB) をデータセット化（例 slug `exp231-matrix-gpu`）。
2. 本 NB をアップロードし、**コンペデータ + exp231-matrix-gpu** をアタッチ、**Accelerator = GPU**。
3. 冒頭「🗂️ パス設定」セルの `MATRIX_GPU` を実 slug に合わせて Run（**GPU が無ければ即停止**する）。

**想定実行時間**: build_well + e70 + exp195（CPU）＋ **GPU PF 2-3 分** ＋ CatBoost GPU 学習 数分 → exp218 より **−90〜130 分**。

## ★提出結果（実測, 2026-07-13）

| | exp218（CPU-PF） | **exp231（GPU-PF）** | Δ |
|---|---|---|---|
| honest CV（同一 NB 内のペア比較） | 8.1969 | 8.2125 | **+0.0156** |
| **public LB** | **8.011** | **8.196** | **+0.185** |
| LB − CV | −0.214（favorable） | −0.017 | |
| **NB 全体の実行時間** | PF が CPU で **90-135 分**（+ build_well/e70/exp195） | **12 分** | **−90〜130 分** |

### 🟢 速度: 大勝

**NB 全体が 12 分**。狙い通り（GPU PF は 200 井で 2-3 分）。exp230 の CB アームの律速は消せることが実証された。

### 🔴 スコア: public LB は +0.185 悪化 — ただし private 期待は中立

**Δ_LB(+0.185) は Δ_CV(+0.0156) の ~12 倍**。これは [[exp222]] で実証済みの構図と同型:

> アームの実現（realization）が変わると **public draw は honest CV 差の ~10 倍動くが、private 期待（honest CV）は不変**
> （exp222: balanced 7.074 − private 7.433 の public 差 0.359 は honest CV 差 0.036 の ~10 倍）

public は **52 井の小標本 × 重テール**なので、PF の実現が変われば数井の当たり外れで 0.1-0.2 は動く。
実際 exp218 は **favorable gap −0.214** を引いていた（CV 8.2251 → LB 8.011）ので、**その幸運が消えただけ**とも読める
（exp231 の gap は −0.017 ＝ ほぼゼロ）。**773 井 honest CV = private 期待は +0.016 のまま**。

- 方向は既知と一貫: PF standalone も numba→GPU で **LB 8.098 → 8.143 (+0.045)**（exp230）、CV では +0.09（exp186）。
  **GPU 実現は public に対して一貫して unfavorable な draw** を引いている。
- ⚠ **1 提出では「public draw の不運」と「GPU-PF が本当に悪い」を完全には分離できない**。ただし判断軸は 773 井 honest CV（private 期待）であり、そこでは +0.016 = wash。

### ★結論・推奨（重要）

**速度目的は達成したが、この差替は「必要なら使う保険」に格下げするのが妥当**:

- exp230 は **CB を CPU-PF のままでも ≈3.0-3.5h** で 9h 制限に収まる。**速度は今のところ必須ではない**。
- 一方 GPU-PF 化は **public LB を −0.185 損する**（private 期待は中立だが、public を見ながら運用する以上は実害）。
- ∴ **最終提出の CB アームは CPU-PF を維持**し、**アーム追加等で 9h が逼迫したときだけ GPU-PF に切り替える**のが安全。
  切り替えに必要な資材（`exp231_matrix_gpu.npz` / 提出 NB / エンジン）は**すべて用意済**なので、判断は後回しにできる。

## ステータス

🟢 **完了**。速度目的（12 分）は達成。スコアは **private 期待中立・public −0.185**。
資材（GPU-PF 学習行列 783MB / PF 特徴 95MB / 提出 NB）は揃っており、**時間逼迫時に即投入できる状態**で保管。
