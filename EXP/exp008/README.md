# exp008 — 公開NB を local 10コアで並列実行(numba on arm64 venv)で baseline↔cloud を直接比較

> exp007 で点群平面を組み込んだ NB を Kaggle 実行する流れにしたが、**ローカルで full pipeline を回せれば
> 反復が速い**(Kaggle 9h 枠・GPU 待ち不要)。本 exp は公開NB の特徴生成を local 並列 .py に移植し、
> **baseline(NB特徴のみ)↔ +cloud(点群平面)を同一ハーネスで比較**する。
> 前提: [[rogii-exp007-nb-cloudplane]], [`../exp007/`](../exp007/)。

## 環境(M5 / arm64 / 10コア)

前回判明: pyenv の python 3.13.0 は **x86_64(Rosetta)** で numba(llvmlite)が入らなかった。
→ **arm64ネイティブの `/opt/homebrew/bin/python3.11`** で venv を作ると numba/lightgbm/catboost の arm64 wheel が揃う。

```bash
cd EXP/exp008
uv venv --python /opt/homebrew/bin/python3.11 .venv
uv pip install --python .venv/bin/python numba lightgbm catboost scipy scikit-learn pandas optuna joblib
/opt/homebrew/bin/brew install libomp   # LightGBM が要求する OpenMP ランタイム(arm64)
```
検証済: arm64 / numba 0.65(cache JIT動作)/ LightGBM 4.6 CPU / CatBoost 1.2 / 10コア。

## 構成

- **`nbcore.py`**(`make_nbcore.py` が公開NB cell4 から生成): NB の特徴生成を**そのまま**移植
  (numba: beam×7 / DTW×4+確率 / PF×2 / NCC×3, FormationPlaneKNN, DenseANCCImputer, build_well 全234特徴)
  + **FormationCloudPlane**(exp007 検証済 12.29)を `USE_CLOUD` ゲートで追加。
  - **`build_dataset_parallel`**: `multiprocessing.Pool(spawn)` で**坑井単位 真の並列**(threads+GILの直列を回避)。
    imputer(FI/DI/CP)は `initializer` で各 worker に一度だけ注入(再読込しない)。
- **`run.py`**: 特徴を **cloud 込みで一度だけ並列ビルド→キャッシュ**(features.parquet)。
  baseline は cloud_* 列を除外/cloud は全列 → **再ビルド不要でアブレーション**。
  LightGBM×3 + CatBoost×3(GPU→CPU)を坑井単位 GroupKFold(5) OOF、簡易 greedy hill-climbing、
  pooled RMSE(+ 自然 nbr≥960 の honest 帯)で baseline↔cloud を比較。

### spawn の落とし穴(重要)
macOS の multiprocessing は **spawn**。worker が `__main__` を再import するので、**エントリ処理は必ず
`if __name__ == '__main__':` ガード内**に置く(さもないと worker が再帰的に Pool を作ろうとして
`_check_not_importing_main` で落ちる)。run.py は main() に閉じてあるので安全。

## ランタイム実測

- 特徴ビルド(8コア並列): 120坑井 130s(worker 初回 numba コンパイル込み)→ **773坑井 ~5分**(以降キャッシュ)。
- モデル(**CatBoost CPU が支配的**): `--fast`(LGB×1+CB×1, n_est短縮)でも 120坑井 ~8分/ablation
  → **773坑井 full は ~1〜2時間/2 ablation**。完全忠実(LGB×3+CB×3)は数時間。
  → 並列の効きは主に**特徴ビルド**。モデルCPU学習は本質的に重い(GPUなし)。

## 結果(全773坑井, local CPU, --fast=LGB×1+CB×1, GroupKFold5 OOF, RMSE on ΔTVT)

| 構成 | #feat | OOF pooled | honest(nbr≥960, 周辺) |
|---|---|---|---|
| baseline (NB特徴のみ) | 222 | 10.5245 | 12.3317 |
| **+cloud plane** | 231 | **10.1535** | **11.6850** |
| **delta** | +9 | **−0.371** | **−0.647** |

(単体: baseline lgb1 10.764 / cb1 10.576 → hill 10.525。+cloud lgb1 10.437 / cb1 10.208 → hill 10.154。
特徴ビルド 773坑井 739s(8コア, 一度きり), モデル各 ~3050s。)

### 2つの確認
1. **ローカルharness は公開NB を忠実再現**: baseline --fast(LGB×1+CB×1)hill-climbing = **10.52** が、
   Kaggle の full(LGB×3+CB×3+GPU)hill-climbing **10.43**([[rogii-exp007-nb-cloudplane]])とほぼ一致
   (単体も lgb 10.76≈Kaggle 10.75 / cb 10.58≈Kaggle 10.47-10.59)。差 ~0.09 は ×3seed+GPU 分。
   → **ローカルで NB を正しく回せている = 今後 Kaggle 無しで反復可能**。
2. **点群平面は full pipeline でも効く**: pooled **−0.37ft**、**周辺坑井(test/LB regime)で −0.65ft**。
   exp006 proxy(−0.8〜−1.0)より小さい = NB が既に DenseANCC+GR予測子を持つ分の重複だが、上積みは十分大きい。
   **利得が周辺坑井で最大**= test/LB へ効きやすい側。

> 注: --fast の絶対値(10.15)は Kaggle full(10.40, ×3+GPU+後処理)とは別土俵。**意味があるのは delta**。
> 完全忠実値は `run.py`(--fast なし=×3)で取得可(数時間)。

## 使い方

```bash
.venv/bin/python run.py --n-jobs 8 --cache            # full(LGB×3+CB×3, 数時間)
.venv/bin/python run.py --n-jobs 8 --cache --fast      # 高速(LGB×1+CB×1, ~1-2h)
.venv/bin/python run.py --limit 120 --n-jobs 8 --fast  # 動作確認(疎で数値悪化)
python make_nbcore.py                                  # nbcore.py を NB から再生成
```

## 次

- full 実行の delta を確定 → 点群平面が full pipeline でも効くかを local で判定(Kaggle 実LBの前哨)。
- delta が出れば exp007 の cloudplane.ipynb を Kaggle GPU で回し実LB確認(local CPU は遅いので最終確認は Kaggle)。
- 速度が要るなら row-stride OOF(exp006方式, delta保存)か LGB-only に絞る選択肢。
