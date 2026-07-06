# exp180 — GPU(CUDA)最速 PF: numba.cuda fused kernel

## 目的
[exp160](../exp160/) は PF を CPU 高速化した(numba_grid, `prange` seed 並列 = ローカル 7.46x /
Kaggle 4コア LB8.929)。しかし **CUDA 最適化はしていない**(exp160 の torch 版は MPS で numba_grid に
劣後 3.53x)。本 exp は faster.md(claude fable の考察)に基づき **numba.cuda の fused kernel** で
GPU 版 PF を実装し、**Kaggle T4x2 上で exp160(CPU)と 773 坑道の推論時間を比較**する。

判定基準(exp160 と同じ):
- **速度**: 773 坑道の総推論時間 / 1井あたり ms。exp160 numba_grid(CPU)を基準に倍率。
- **正当性**: pooled CV が exp160 と **seed 実現帯(±0.35ft)内**で一致(RNG が別系列なので bit 一致は狙わない)。
  `persistence pooled = 15.9099`(full773)で集計健全性も検算。

## 設計(faster.md 推奨に忠実)
- **1 seed = 1 block / 1 particle = 1 thread**、TPB=512。**時間ループ全体を1回のカーネル起動**で回す
  (per-step カーネル起動を排除 = GPU で効かせる肝)。ホスト↔デバイスは最初の転送と最後の preds/logliks のみ。
- `pos / rate / w` を **shared memory 常駐**。重み正規化・ESS・加重平均は block 内 tree reduction、
  **systematic resampling は Hillis–Steele inclusive scan + 二分探索**(ダブルバッファ pos2/rate2 でスワップ)。
- 粒子 500 → **512(=TPB, 2の冪)** に丸め(scan/reduction が素直、精度は微増方向)。
- RNG は **xoroshiro128p**(`numba.cuda.random`)。各 (seed, particle) が一意 substream。
  `create_xoroshiro128p_states` は seed を jump-ahead で decorrelate → exp160 の numba MT 連番相関バグ
  ([[exp160]] の 00e12e8b 発散)は原理的に回避。
- **精度2モード**:
  - `prec="f64"`: 全 fp64・dd cap=600(exp011 と同 cap)。CV パリティ確認用の安全版(P100 向き)。
  - `prec="f32"`(既定): **pos のみ fp64**(絶対値 ~11,747 の累積を保護)+ rate/w/尤度は fp32・dd cap=120
    (`exp(-60)` は fp32 表現可)。**T4(fp64 が fp32 の 1/32)向けの高速版**。faster.md 推奨(b)。
- **加重平均の精度**: 予測 = `Σ w·(pos−z)`。大 magnitude(~11,747)の f32 和を避け、`base_tvt` からの
  **偏差で reduce** して最後に f64 で足す(数学的に恒等・f32 でも ~1e-6 精度)。
- **アルゴリズムは exp011/exp160 と同一手順**(伝播→clip→GR尤度→正規化→ESS/resample→加重平均、
  log_lik は正規化前 avg_lk の対数和)。prep も exp160 pf_common と共有(setup を1ビットも変えない)。
- **batched 版**(`run_ens_cuda_batched`): 複数井を1回の grid(= W×128 blocks)で処理し、カーネル起動と
  host 往復を井間で償却。preds バッファをチャンク上限(既定 2GB)で分割。= faster.md の「さらなる伸びしろ」。
- **3段フォールバック**: `cuda.is_available()` → 無ければ pf_numba(grid) → それも無ければ pf_vec(numpy)。

## ファイル
- `faster.md` … claude fable の GPU 化考察(設計の出典)。
- `pf_cuda.py` … numba.cuda fused kernel PF。per-well(`run_ens_cuda`)+ batched(`run_ens_cuda_batched`)+
  3段フォールバック(`run_ens`)。`EXP180_TPB` 環境変数で TPB 可変(CUDASIM 検証用)。
- `bench_gpu.py` … exp160(numba_grid)vs exp180(cuda / cuda_batched)を同一 well・同一 prep で
  773 坑道の推論時間比較(CUDA 無い環境は GPU 部 skip)。
- `build_bench_nb.py` → `submission_exp180_gpu_pf_bench.ipynb` … **Kaggle T4x2 用 自己完結ベンチノート**
  (両エンジンをインライン、attach 表付き、比較表 + png 出力)。
- `test_cudasim.py` … CUDASIM 単体検証(A: scan+二分探索 == searchsorted / B: block_sum / C: full kernel smoke)。
- `test_nb_cells.py` … 生成 .ipynb のインラインコードを CUDASIM で通し実行(手書き転記バグ検出)。
  `NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb_cells.py` で prep→numba→cuda→集計→plot を小 TPB で完走確認。
- `debug_batched.py` … pf_cuda の per-well vs batched を per-well RMSE で照合(実 GPU でも batched の健全性チェックに使える)。
- `plot_validation.py` → `exp180_validation_summary.png` … ローカル検証サマリ図(CUDASIM 検証 + 設計 + 期待効果)。
  実 GPU の速度比較図は Kaggle 実行後に notebook が `exp180_speed_compare.png` を出力。

## ローカル検証(Mac に CUDA 無し → CUDASIM で論理検証)
`exp008/.venv`(numba 0.65.1 = Kaggle 同版)の **CUDA シミュレータ**で kernel 論理を検証済:

| テスト | 結果 |
|---|---|
| A) systematic-resample の **scan+二分探索 == numpy `searchsorted(cumsum)`** | ✅ 32/32 exact(|Δ|>1 = 0) |
| B) `_block_sum` == numpy 和 | ✅ max|Δ| = 1.9e-7 |
| C) full pf_kernel(実 well・f64/f32) finite / eval ゾーン≈persistence | ✅ finite・sane |
| resample 分岐を毎 step 強制発火(RESAMP=2.0) | ✅ finite・sane(ダブルバッファ健全) |
| batched kernel(2井)finite / sane | ✅ |
| **生成 .ipynb インライン全セル通し実行(CUDASIM)** | ✅ prep→numba→cuda(perwell/batched)→集計→plot 完走 |

> CUDASIM は syncthreads/shared を忠実に解釈するため index/race/barrier-divergence/形状バグを検出できる。
> 実 GPU 固有(register 圧・実 fp32 の丸め・実測速度)は Kaggle 実行で確認する。

### batched の CUDASIM factory-kernel アーティファクト(調査記録)
提出ノートの初版で、**batched のみ** CUDASIM で per-well/pf_cuda.py と乖離(pooled 348・井間で予測混線)する
現象を観測。多段の切り分けで原因を特定:
- pf_cuda.py の batched は sane、notebook の batched は scramble、**両者の kernel/host コードはトークン単位で完全一致**。
- notebook host + pf_cuda の kernel オブジェクト = **sane** / notebook host + notebook の kernel オブジェクト = **scramble**
  → **犯人は kernel オブジェクトの生成**(host でない)。pf_cuda の `_batched_kernel` を別 namespace で build すると sane。
- notebook の batched builder を pf_cuda の `_batched_kernel` と**同一構造(memo+`normal_fn`/`DD_CAP` 命名)**に
  統一しても **CUDASIM の scramble は解消せず**(命名/memo が原因でない)。**per-well kernel は同じ factory 方式で sane**。
  → 結論: **CUDASIM が複数の factory-closure kernel を同一 process で JIT する際のシミュレータ固有アーティファクト**
  (build 順・closure 凍結まわり)。**コードの論理バグではない**(実 GPU の NVVM は closure を正しく凍結し、
  per-well が sane な以上 batched も sane な公算大)。ローカルでは実 CUDA が無いためこれ以上の確証は取れない。
- **安全網 = batched parity gate**(採用): per-well を先に必ず走らせ、先頭40井で batched と per-well の予測を
  **直接**照合(別 substream でも同井の予測は数ft内・median で発散井テールに頑健)。**median|batched−perwell|>30ft
  or per-well 未走なら batched を skip**(garbage CV を絶対に出さない)。
  → ローカル CUDASIM では gate が正しく **batched を skip**、実 T4 では **gate PASS で batched を計測**。
  **どちらに転んでも notebook は誤値を出さない**。
- **★2026-07-03 実 T4 で決着**: batched は **gate を通過し CV 10.8123(per-well 10.9332 と 0.12ft 差)で正常計測**。
  = CUDASIM の scramble は**シミュレータ固有アーティファクトで実 GPU では無害**、と実機で確定(私の診断どおり)。

## Kaggle 実行手順(T4x2)
1. `submission_exp180_gpu_pf_bench.ipynb` を Kaggle にアップ。**Accelerator = GPU T4 x2**、Internet Off。
2. コンペデータのみ attach(`/kaggle/input/rogii-wellbore-geology-prediction/`)。
3. Run All。cell1 で `[cuda] is_available / n_gpus / GPU名 / CC` が出れば GPU 認識 OK。
4. cell7/8 で **numba_grid(CPU) / cuda_f32(perwell) / cuda_f32(batched)** の 773 坑道推論時間 + pooled CV が出る。
   - cell8 の `[batched parity]` 行を確認: `OK` なら batched の速度も計測(per-well と一致)、`FAIL(skip)` なら
     batched は skip され per-well が主結果(実 T4 で FAIL が出たら報告を。ローカル CUDASIM では常に FAIL=想定内)。
5. cell9 が比較表 + `exp180_speed_compare.png` を保存。**実行ログ(.log)を共有 → こちらで速度/CV を読み解く**。

## 結果(Kaggle T4x2 実測, 2026-07-03)
full 773井(eval 3,783,989 点)。**batched は parity gate を通過して計測**=実 T4 で正常動作を確認。

| エンジン | 精度 | 773 総時間 | ms/well | speedup vs numba | pooled CV | 判定 |
|---|---|---|---|---|---|---|
| numba_grid (CPU, exp160) | f64 | **9018.6s(≈2.5h)** | 11667 | 1.00x | **10.7248** | 基準(=[[exp160]] 文書値と厳密一致) |
| **cuda_f32 (per-well)** | f32 | **297.1s(≈5.0min)** | 384 | **30.35x** | 10.9332 | ✅ 高速・CV 等価 |
| **cuda_f32 (batched)** | f32 | **239.7s(≈4.0min)** | 310 | **37.62x** | 10.8123 | ✅ **最速**・CV 等価・gate PASS |

### 読み解き
1. **1桁以上の高速化を実証**(faster.md 予測どおり)。exp160 CPU **2.5時間 → GPU 4分**。per-well 30.4x、
   batched でさらに +24% の **37.6x**。ms/well=384/310 で「数十〜数百 ms/井戸」レンジに着地。
   **773 honest CV を約4分で回せる**(従来2.5h)→ PF 系 CV 反復の回転が桁で上がる。
2. **CV は seed 実現帯内で等価**。numba **10.7248 は [[exp160]] full773 文書値と厳密一致**=prep/集計が
   exp160 と 1ビットも変わっていない確証。GPU 10.81/10.93 は numba 比 +0.09〜+0.21ft=exp160 実測の
   実現分散(±0.2〜0.35ft)内。**高速化は答えの分布を変えない**(exp160 と同結論)。
   per-well(10.9332)vs batched(10.8123)の 0.12ft 差も別 substream の draw 違い(batched は井ごとに
   別 substream)。512粒子(vs 500)の差も実現分散に埋没。
3. **★batched が実 T4 で正常**。CUDASIM で見えた scramble は**シミュレータ固有アーティファクトだった**ことが
   実機で確定(gate が pass=median|batched−perwell|<30ft を満たして計測)。gate 設計(誤値なら skip・正常なら計測)
   が意図どおり機能。**多坑井バッチのカーネル起動/host 往復償却で per-well より +24% 速い**(faster.md「さらなる伸びしろ」を実証)。

### さらなる伸びしろ(faster.md)
T4 の SM を埋めきれていない(128×512=64k thread は T4 に小さめ)。batched が効いた今、faster.md の
**N_SEEDS 128→512 / 粒子 512→1024** で seed 実現分散そのものを縮める投資が現実的(速度目標を満たした上での
予測安定化)。dual-GPU(T4×2)分割で更に ~2x も可能(未実装)。

## 位置づけ
- 本 exp は **PF エンジンの高速化(速度実験)**であり、スコア(LB)を動かす施策ではない。deployed PF の
  答えの分布は seed 実現帯内で不変([[exp160]] と同じ論理)。**「GPU で PF をどこまで速くできるか」**の実測が目的。
- 速度が出れば、PF 系の CV 反復(773 honest CV, seed 増、粒子増、亜種掃引)の回転が上がる → 探索効率向上。
  faster.md の「N_SEEDS 128→512 / 粒子 512→1024」で seed 実現分散そのものを縮める投資も現実的になる。
