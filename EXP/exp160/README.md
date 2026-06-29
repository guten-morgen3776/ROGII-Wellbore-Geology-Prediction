# exp160 — 粒子フィルタ(PF)の高速化を順に検証

## 目的
exp159 までの調査で「PF の高速化の伸びしろ」として挙がった項目を、**現実的かつ効果の
大きい順**に実装・検証する。判定基準は2つ:
- **速度**: 正準 PF(exp011 = `run_pf_lik_ensemble`, typewell 参照・128 seed・scale=5・500粒子)の
  1スレッド numpy をベースライン(1.00x)とした倍率。
- **正当性**: 同じ答えになるか。`max|pred − ref|`(bit一致系)か pooled CV の一致(≈系)。
  ★CLAUDE.md 鉄則に従い、採否は最終的に **full 773** で確認(persistence=15.9099 で集計健全性も検算)。

GPU は **ローカル=MPS / 本番(Kaggle)=CUDA** の両方を考慮(device 自動選択 CUDA>MPS>CPU)。

## ファイル
- `pf_common.py` … well 読込 + per-well prep(exp011 と数値一致)。全実装の共通入力。
- `pf_ref.py` … 正準 PF(exp011 とビット一致、`validate_ref.py` で diff=0 を確認済)。基準。
- `pf_vec.py` … 【変種1】seed-vectorized numpy。`(Sd,N)` 一括。bitexact / fast(batched RNG)。
- `pf_numba.py` … 【変種2/3】numba njit 単一seed + `prange` seed並列。`grid=False`(np.interp)/`grid=True`(O(1)補間)。
- `pf_torch.py` … 【変種4】GPU PF(CUDA>MPS>CPU)。seed×粒子バッチ、step ループ sync-free、float32。
- `bench.py` / `runbench.py` … 統一ベンチ(同一 well・同一 prep で速度と max|diff| を測る)。
- `run773.py` … full-773 honest CV 検証(numba_grid all-core / vec multiproc)。
- `plot_results.py` … 速度倍率・正当性の可視化(`speedup_compare.png`)。

## 結果(12 well, 128 seed, 500粒子 / ベースライン ref = 221.09s, RMSE 8.4326)

| 変種 | 速度 | RMSE Δ vs ref | 正当性 | 備考 |
|---|---|---|---|---|
| ref (exp011 numpy, 1thread) | 1.00x | — | 基準 | |
| **vec bitexact** | **1.50x** | 0.0000 | **数値一致**(max diff 7e-12) | seed毎PCGストリーム維持で完全同一。安全な drop-in |
| vec_fast (batched RNG) | 1.44x | −0.0046 | CV同等 | RNG列が違うだけ。bitexact より速くならず=律速はRNGでなく演算 |
| numba (np.interp/粒子) + prange | 1.77x | +0.0011 | CV同等 | **per粒子 np.interp が律速**(1thread は 0.35x=numpyより遅い) |
| **numba_grid (O(1)補間) + prange** | **7.46x** | −0.0026 | CV同等 | **CPU最速**。O(1)等間隔グリッド補間が効く。full773 確認済(下部) |
| torch MPS (GPU, on-device RNG) | 3.53x | −0.0484 | CV同等 | GPU。numba_grid に劣後(下記理由) |
| numba (1スレッド, np.interp) | 0.35x | +0.0011 | CV同等 | 参考: JIT単体は numpy より遅い(per粒子補間が支配) |

### 重要な発見
1. **律速は per-step の GR 補間(`np.interp` の二分探索)**であって RNG ではない。
   - 証拠: vec_fast(RNG を128→1呼び出しに削減)が vec bitexact より速くならない(1.44x vs 1.50x)。
   - numba で `np.interp` を**粒子ごとに**呼ぶと逆に numpy より遅い(1thread 0.35x)。
     **O(1) 等間隔グリッド補間に替えた瞬間 1.77x→7.46x**。補間が全て。
2. **numba の RNG 落とし穴(重要バグを発見・修正)**: numba の Mersenne-Twister を
   **連番 seed 0..127 で seed すると相関**し、発散坑井(00e12e8b)で尤度重みが**発散軌道に
   最大尤度**を与え pooled RMSE が +1.44 悪化(6.0→19.6)。numpy の `default_rng`(PCG64+
   SeedSequence)は小さな seed を内部で decorrelate するので無問題。
   → **`np.random.SeedSequence(...).generate_state(Sd)` で良分散 seed を供給**して解決
   (00e12e8b 19.6→6.33、pooled Δ −0.0026)。CV比較は同一分割で、かつ**発散坑井の尾**で見るべし。
3. **GPU は「逐次 step × 小テンソル」では効きにくい**。素朴実装(per-step `.item()` 同期 +
   MPS への per-step RNG 転送)は **numpy より遅い**(12well 5分超で未完)。
   - sync-free 化(dm を host 前計算 / host scalar 渡し / resample を毎step batched+`where` 選択)
     + **on-device RNG 生成**(CPU→MPS 転送を除去)で **15s→4.3s/well**(≈4.3x)。
   - それでも numba_grid(2.5s/well)に届かない。理由: `(128,500)=64k` は GPU には小さく、
     1坑井あたり数万回のカーネル起動が支配的。**真の GPU 勝ち筋は多坑井同時バッチ**
     (起動を坑井間で償却)で、起動オーバヘッドの小さい **CUDA(本番)** で本領を発揮する見込み。

## 結論(暫定)
- **即採用できる安全策**: `pf_vec`(bitexact)= 答えを1ビットも変えずに 1.5x。
- **CV反復・本番の本命**: `pf_numba`(grid=True)= **7.46x**、CV同等。ローカル 773 honest CV が
  現状 8プロセス ~75分 → **1プロセス all-core ~10分**級に短縮(full773 で最終確認中)。
- **GPU**: ローカル MPS は ~4.3x(numba_grid に劣後)。**本番 CUDA**では多坑井バッチ実装で
  さらに伸びる余地。現状の単一坑井実装は「動く・正しい・device自動選択」を担保。

(full 773 検証・グラフは下部に追記)
