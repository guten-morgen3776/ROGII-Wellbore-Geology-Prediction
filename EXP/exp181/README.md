# exp181 — cuda_f32 batched の seed 数スイープ(honest CV)

## 目的
[exp180](../exp180/) で GPU(CUDA)batched PF が **773 honest CV を4分**で回せるようになった。
その速度を使い、**粒子=512(TPB)据え置きで seed 数だけ 128 / 256 / 512** に振り、773井 honest CV
(pooled ΔTVT RMSE)がどう動くかを見る。

狙い: [[exp160]]/[[exp180]] で honest CV を **±0.2〜0.35ft 揺らしている主因 = 128-seed アンサンブルの
実現分散**([[exp160]] で実測: seeds を変えるだけで 11.08→10.84→10.72 と揺れた)。seed 数を増やせば
モンテカルロ分散が縮み、CV が**安定/収束**するはず。「seed を増やして予測を安定化させる」方向の第一歩。

## 手法(faithfulness: exp180 エンジンを1ビットも変えない)
- **カーネルは exp180 の検証済み batched / per-well を verbatim 再利用**(`n_seeds` 引数を 128/256/512 に
  振るだけ)。アルゴリズム・prep・粒子数(512)・scale(5)・RNG(xoroshiro128p)は不変。
- 各 seed 数は **独立 draw**: batched の井ごと substream オフセット `wk*n_seeds` が n_seeds 依存で変わるため、
  128/256/512 は別々の substream 集合を使う。→ **seed 数の効果は seed 実現分散の draw ノイズと畳み込まれる**。
  判断は「ΔCV(512−128) が seed 実現帯 ±0.2〜0.35ft を明確に超えるか」で行う(超えれば seed 増が効く、
  帯内なら 128 で既にほぼ収束)。⚠ superset(128⊂256⊂512)や複数 RNG_SEED での error bar は
  よりクリーンだが未実装(§次手)。まず素直に3点。
- **安全網 = parity gate**(exp180 と同じ): batched(128)を per-well(128)と直接照合し median|Δ|>30ft なら
  batched を信頼せず **per-well でスイープにフォールバック**。実 T4 で batched が誤っても garbage CV を出さない。
  ローカル CUDASIM では batched が既知アーティファクトで FAIL するため per-well fallback で通し実行を検証。

## 提出ノート(128-seed GPU batched PF)
- `build_submit_nb.py` → **`submission_exp181_gpu_pf128_submit.ipynb`** … ★**提出用**(`submission.csv` 生成)。
  128-seed cuda_f32 batched で test を推論。デプロイは **exp011/exp160 と同一**(可視井=物理 `tvt_from_contacts` /
  隠し井=PF、本番 test は全隠し井→全 PF)。PF エンジンだけ GPU batched に差替(CV≈10.81=[[exp160]] と seed 実現帯内)。
  - **多段安全網**(提出の誤値防止): gate で batched⇔per-well を median|Δ|<30ft 照合 → batched 採否。
    batched NG → per-well、CUDA 無し → **numba CPU**(exp160 相当)、PF 不能 → persistence 充填。**必ず有限値の submission**。
  - `test_submit181.py` … CUDASIM 通し実行検証(`FORCE_HIDDEN` で PF 経路を通し submission.csv 生成を確認)。
  - Accelerator=**GPU T4x2**、コンペデータのみ attach、出力=`submission.csv`。推論 ≈ 4分(全隠し井 batched 128)。
  - ★**提出実測(2026-07-04): public LB = 9.018**(honest CV 10.8123, LB−CV=−1.79)。**exp160 numba PF(LB 8.929)の GPU 版**で、
    差 +0.089 は CV 差 +0.0875(10.7248→10.8123)とほぼ一致 = 別 RNG(numba MT→xoroshiro128p)の **seed 実現分散**、
    **GPU 化自体はスコア非影響**([[exp160]] と同論理)。LB−CV=−1.79 は PF 系重テール favorable-draw(exp011 −1.93/exp160 −1.80)。
    standalone PF ゆえ本命 blend(exp094 8.545/exp169C 8.593)未満だが、773 honest CV を4分で回せる高速 PF を確立。→ [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)

## CV スイープ ノート
- `build_seedsweep_nb.py` → `submission_exp181_seed_sweep_nb.ipynb` … **Kaggle T4x2 用 自己完結ノート**。
  exp180 notebook の検証済みセル(prep / per-well / batched def)を取り込み、seed sweep 駆動 + gate + plot を追加。
- `test_nb181.py` … 生成 .ipynb を CUDASIM で通し実行(小 TPB/seed/wells, batched→per-well fallback で完走確認)。
- `plot_result.py` → `exp181_seed_sweep_result.png` … Kaggle 実測(773井 seed sweep)の結果図。

## Kaggle 実行手順(T4x2)
1. `submission_exp181_seed_sweep_nb.ipynb` を Kaggle にアップ。**Accelerator = GPU T4 x2**、Internet Off。
2. コンペデータのみ attach。Run All。
3. cell 6 `[gate]` が **OK**(実 T4)なら batched でスイープ、`FAIL` なら per-well fallback。
4. cell 7 で **K=128 / 256 / 512 の 773井 honest CV + 時間**が出る。cell 8 が `exp181_seed_sweep.png` を保存。
5. **実行ログ(.log)を共有 → こちらで ΔCV が実現帯を超えるか読み解く**。
- 目安時間(batched): 128≈4分 / 256≈8分 / 512≈16分(合計 ~30分, 9h 内)。`SEEDS` を絞れば短縮可。

## 結果(Kaggle T4x2 実測, 2026-07-04)
batched が gate PASS で計測(実 T4 正常)。773井 honest CV。図: `exp181_seed_sweep_result.png`。

| N_SEEDS | 粒子 | honest CV [ft] | 総時間 | ms/well |
|---|---|---|---|---|
| 128 | 512 | **10.8123** | 233.5s(3.9min) | 302 |
| 256 | 512 | 11.0505 | 465.7s(7.8min) | 602 |
| 512 | 512 | 10.8388 | 931.2s(15.5min) | 1205 |

**ΔCV(512−128) = +0.0265ft**(seed 実現帯 ±0.2〜0.35ft に完全に埋没)。

### 結論: 🔴 seed 増は honest CV を改善しない(128 で実質収束)
- **3点の CV(10.81 / 11.05 / 10.84)は非単調で 256 が最悪**。seed 増が系統的に分散を縮めるなら単調収束するはず
  → **変動は独立 draw ノイズが支配**、seed 数の系統効果ではない。512(10.84)≈128(10.81)で **4倍の計算(4分→16分)で改善ゼロ**。
- ★128 = **10.8123 は [[exp180]] batched 128-seed と厳密一致**(同一エンジン/seed/チャンク)= 再現性確認。
- **機序**: この ±0.2〜0.35ft は「モンテカルロ推定ノイズ(seed で消せる)」でなく **重テール=どの発散井が pool を
  支配するかの draw**([[exp135]] worst5%=SSE の51% / [[exp096]] seed発散 / [[exp171]] E/F帯)。予測誤差の律速は
  井別レベルオフセット([[exp105]]/[[exp106]])で、seed 増は「PF 事後平均」の推定を精緻化するが**律速の系統誤差は
  縮まない**ゆえ 128 で収束。時間は seed 数に線形(∝ n_seeds)。
- 判定軸(事前登録)どおり **ΔCV ≪ 実現帯 → seed 増 NO-GO**。

### 含意 / 次手
- 実現分散(±0.2〜0.35ft)の低減レバーは **seed でなく発散井の縮約ゲート/異手法 rescue**([[exp168]]/[[exp169]] 路線=
  唯一の転移実績)。seed 増は打ち止め。
- 留保: 各 seed 数は独立 draw のため厳密には superset(128⊂256⊂512)/複数 RNG_SEED error bar がクリーン。だが
  **非単調 + 全点が実現帯内**という結果が既に「効果 < 実現帯ノイズ」を強く示すため、追加検証の価値は低い(やるなら安価)。
