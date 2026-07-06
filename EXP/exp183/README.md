# exp183 — 粒子数(=TPB)スイープ(256/512/1024)honest CV

## 目的
[exp181](../exp181/) で **seed 数**を振っても honest CV は改善しなかった(重テール draw)。今回は別軸の
**粒子数(=TPB)を 256 / 512 / 1024** に振って 773井 honest CV を測る。他(N_SEEDS=128・scale=5・prec=f32・RNG・
デプロイ)は**固定**。

## ★粒子数は 2 の冪でなければならない
GPU カーネルの **block内 tree reduction**(`k=TPB//2` を半分ずつ)・**Hillis–Steele scan**・**二分探索**が
すべて **TPB=2の冪** を前提にしている(例: 500 だと reduction が奇数分割で要素を取りこぼす)。よって 256〜1024 の
範囲では **256 / 512 / 1024 の3点のみ**(100区切りは GPU では不可)。exp011/exp160 の numpy/numba は 500 粒子だが
GPU は最初から 512 に丸めている([[exp180]])。

## seed でなく粒子を振る意味(exp181 との違い)
- **seed 数** = 独立 PF の本数(アンサンブル平均)。[[exp181]] で増やしても CV 非改善(発散井の重テール draw は
  seed 平均で均されない)。
- **粒子数** = 1本の PF の中の分解能。粒子を増やすと 1本の PF の事後分布・多峰の表現が細かくなり、リサンプリングでの
  多様性枯渇が緩和 → **発散井で真経路を保ちやすくなる可能性**(seed 平均とは別軸のレバー)。効くか実測する。

## 手法(faithfulness: exp180 エンジンを TPB 以外1ビットも変えない)
- exp180 の検証済み per-well / batched カーネルを **TPB だけ closure 化**して verbatim 再利用する
  `build_engine(TPB)` 方式(粒子数はカーネルに焼き込まれる=shared array 形・reduction・scan が TPB 依存なので
  TPB ごとに再ビルド必須)。他のハイパラ・prep・RNG・デプロイは不変。
- 各 TPB は**独立 draw**(substream 配置 `g=blk*TPB+j` が TPB 依存)→ 効果は seed 実現分散(±0.2〜0.35ft)と
  畳み込み。**判断軸=ΔCV が実現帯を明確に超えるか**(超え=粒子増が効く / 帯内=512 で分解能十分)。
- 安全網=exp180/exp181 と同じ **batched parity gate**(batched⇔per-well median|Δ|>30ft で per-well fallback)。
- TPB=512 は [[exp181]] の 10.8123 を厳密再現するはず(同一 substream=再現性チェック)。

## ファイル
- `build_partsweep_nb.py` → **`submission_exp183_particle_sweep_nb.ipynb`** … Kaggle T4x2 用 自己完結ノート。
  exp180 の per-well/batched を `build_engine(TPB)` で TPB 可変化 + 粒子スイープ + gate + plot。
- `test_nb183.py` … 生成 .ipynb を CUDASIM で通し実行(小 TPB/seed/wells で完走確認)。
- `plot_result.py` → `exp183_particle_sweep_result.png` … Kaggle 実測(773井 粒子 sweep)の結果図。

## Kaggle 実行手順(T4x2)
1. アップ → **Accelerator = GPU T4 x2**、コンペデータのみ attach、Run All。
2. cell5 で **TPB=256 / 512 / 1024 の 773井 honest CV + 時間**、cell6 が `exp183_particle_sweep.png` を保存。
3. **実行ログ(.log)を共有 → ΔCV が実現帯を超えるか読み解く**。
- 目安時間: 256≈2分 / 512≈4分 / 1024≈8分(合計 ~15分)。⚠TPB=1024 は shared 32KB/block(f32)で occupancy 低下も。
  f64 モードは 1024 で 48KB 超の恐れ→本ノートは f32 のみ。

## 結果(Kaggle T4x2 実測, 2026-07-04)
batched が gate PASS(median|batched−perwell|=0.15〜0.23ft)で計測。773井 honest CV。図: `exp183_particle_sweep_result.png`。

| 粒子数=TPB | seed | honest CV [ft] | 総時間 | ms/well |
|---|---|---|---|---|
| 256 | 128 | 10.9277 | 118.1s | 153 |
| **512** | 128 | **10.8123**(=[[exp181]] と厳密一致) | 234.5s | 303 |
| 1024 | 128 | 11.0335 | 500.6s | 648 |

**ΔCV vs 512: 256=+0.115 / 1024=+0.221**(seed 実現帯 ±0.2〜0.35ft 内)。

### 結論: 🔴 粒子数も honest CV のレバーではない(512 で十分)= NO-GO
- **非単調で 512 が最良・両隣(256/1024)がともに悪い**。粒子増が系統的に効くなら単調に下がるはず → **1024(最多)が最悪**
  =変動は独立 draw ノイズ支配、粒子数の系統効果でない。ΔCV(0.11〜0.22)も実現帯内。
- ★512 = **10.8123 は [[exp181]] batched 128-seed と厳密一致**(同一 substream)= 再現性確認。gate median 0.15〜0.23ft で
  **batched が実 T4 で正常**も確認。時間は粒子数に線形(1024 は 512 の2倍で悪化)。
- **機序(seed と同じ)**: pooled CV を支配する発散井では **尤度≠正解**([[exp096]])。粒子を増やすと 1本の PF の事後分布は
  精緻になるが、それは「**間違ったモード(高尤度だが発散した経路)をより鋭く追う**」ことにもなる → 1024 が改善しない(むしろ悪い)
  のは筋が通る。**seed(アンサンブルの幅)も粒子(1本の深さ)も、モンテカルロの分解能ノブは両方とも飽和**=重テール律速の
  本問題には効かない。

### 含意
- **粒子=512 据え置きが正解**(1024 は2倍時間で draw 悪化、256 は2倍速いが +0.115=帯内で「速いが確実に良いとは言えない」)。
- **exp181(seed)+ exp183(粒子)で MC 分解能の2ノブが両方 NO-GO を確定**。実現分散/スコアのレバーは MC 分解能でなく、
  発散井の **異手法 rescue / 縮約ゲート([[exp168]]/[[exp169]] 路線=唯一の転移実績)**。exp180 の GPU 高速化は
  「反復を速く回す」価値であって、seed/粒子チューニングで score は動かない、と実測で決着。
- 留保: 各点は独立 draw のため厳密には superset/複数 RNG_SEED がクリーンだが、**非単調+全点実現帯内**で結論は明白。
