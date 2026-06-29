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

## 結論
- **即採用できる安全策**: `pf_vec`(bitexact)= 答えを1ビットも変えずに 1.50x(数値完全一致を実測)。
- **CV反復・本番の本命**: `pf_numba`(grid=True)= **7.46x**、CV同等(下記 full773 で確認済)。
  773 honest CV を **1プロセス all-core ~23分**で回せる(8プロセス numpy オーケストレーション不要・
  per-core 7.46x の高速カーネル)。
- **GPU**: ローカル MPS は 3.53x(numba_grid に劣後)。**本番 CUDA**では多坑井バッチ実装で
  さらに伸びる余地。現状の単一坑井実装は「動く・正しい・device自動選択」を担保。

## full 773 honest CV 検証(CLAUDE.md 鉄則)
12well subset は易井支配で pooled が楽観化しうるため、採否は **full 773** で確認。
全 run で **pooled persist = 15.9099**(exp001 公式と一致)→ ハーネス集計 = 公式 773 CV と同一を検算済。

| 実装 | 773 pooled PF | 内訳 | 実行 |
|---|---|---|---|
| vec (= exp011 とビット一致) | **11.0791** | numpy PCG64 / seeds 0..127 | 8 proc, 1235s |
| vec_ss | **10.8402** | numpy PCG64 / SeedSequence seed | 8 proc, 1229s |
| numba_grid (O(1)補間 + prange) | **10.7248** | numba MT / SeedSequence seed | 1 proc all-core, 1387s |

- **vec 773 = 11.0791 は文書化された exp011 honest CV(11.08, exp135)と一致** → ハーネス・prep が正準と完全整合(persist も 15.9099)。
- numba_grid は 10.7248 で見かけ上 exp011 より 0.35ft 低いが、**これは「良い実装」でなく実現分散**。切り分け:
  - seed値だけ変える(numpy PCG のまま 0..127→SeedSequence)で **11.08→10.84(−0.24)**。
  - RNG型を numpy→numba MT に変えると更に −0.11(10.84→10.72)。
  → 大半は **128-seed アンサンブルの draw 違い**で、誤差の過半を占める発散坑井の尾([[exp135]]: worst5%=SSEの51%)を別の draw が拾う/逃すことで pooled が ±0.2-0.35ft 揺れる。**exp011 の seeds 0..127 はやや不運な draw**。
  - **含意**: deployed PF の honest CV「11.08」自体が 1 draw の値で、期待値は **~10.9 ± 0.2(seed実現ノイズ)**。
  - **結論**: 全バリアントはこの実現帯の中で **CV 同等**。系統的に良い/悪いものは無く、**唯一 `pf_vec`(bitexact)だけが exp011 と文字通り同一**。高速化は答えの分布を変えない。

## グラフ
- `speedup_compare.png` … 速度倍率(色=正当性: 緑=数値一致 / 橙=CV同等 / 赤=乖離)+ 正当性表(12well)。
- `cv773_compare.png` … full-773 CV の 3 アンサンブル比較(seed実現分散の帯 ~0.35ft、全て persist=15.9099)。

## Kaggle 提出結果(2026-06-29)
- **public LB = 8.929**、**推論 ~1h**(他提出比で明確に速い → **numba 高速化が Kaggle 4コアで機能していることを実証**)。
- Kaggle 実測: `numba 0.65.1` / `NUMBA_NUM_THREADS = 4`(Kaggle CPU は **4 コア**)/ prange 並列動作。
- **高速化なしの対応 exp = [exp011](../exp011/)**(PF物理モデルNB, 本番=PF-only)。exp160 はその **PFエンジンを numba_grid に差し替えただけ**で submission ロジックは同一。
  - exp011: CV **11.0791** / LB **9.15**。exp160: CV **10.7248** / LB **8.929**。
  - LB 差 −0.22・CV 差 −0.35 は **seed 実現分散**(numba SeedSequence seeds vs exp011 PCG seeds0..127 の別アンサンブル draw、本exp で実測した ±0.2-0.35 帯)。**高速化自体はスコアに影響しない**(答えの分布は同じ)。
  - LB−CV = −1.80 は PF 系の重テール楽観系譜(exp011 −1.93 / exp012 −1.63 / exp017 −1.50)= public 52井 favorable draw。**private 148井は ~10.5-11 へ回帰見込み**(過信禁物)。global 縮小([exp012](../exp012/))等のゲートは未適用 = 純 exp011 相当。
  - cv↔LB は [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に追記済。

## 提出ノートブック(Kaggle numba 動作検証)
`submission_exp160_numba_grid_pf.ipynb` — numba_grid PF を**インライン自己完結**(コード添付不要)で
持つ提出ノート。`build_nb.py` で生成。
- **アタッチ**: コンペデータのみ(`/kaggle/input/rogii-wellbore-geology-prediction/`)。Accelerator=**CPU**、出力=`submission.csv`。
- **構成**: cell0=アタッチ表 / cell1=numba チェック + パス / cell2=numba_grid PF + prep + 物理モデル(exp011) /
  cell3=**JIT暖機 + スループット計測**(numba が Kaggle で compile/並列実行できるかの実証) / cell4=submission 生成。
- **代入は exp011 と同一**(可視井=物理 tvt_from_contacts / 隠し井=numba PF)。本番 test は全隠し井→全 PF。
  numba 不可環境では numpy フォールバックで提出は継続(ログに engine 明示)。
- **ローカル実行検証済**: numba 0.65.1 / NUMBA_NUM_THREADS=10 / throughput 2.1-2.2s/well(128seed, n~4-6k) /
  submission 14151行=sample_submission 一致 / 全 finite。
- ⚠️ **重要な落とし穴(検証で発見・修正)**: **ノートのセルは source file を持たないため `@njit(cache=True)` は
  `no locator available` で失敗する**(Kaggle でも同様)。インライン版は `cache=True` を外した(セッション内で
  一度だけコンパイルされるので実害なし)。`pf_numba.py`(実ファイル)側は cache=True のままで可。
- Kaggle 本番では `NUMBA_NUM_THREADS` が 4(Kaggle CPU コア数)になり prange はそのコア数で並列。

## 推奨と使い分け(結論)
- **答えを1ビットも変えたくない**(提出の再現性最優先) → `pf_vec`(bitexact, 1.50x)。
- **ローカル honest 773 CV 反復 / Kaggle 本番の高速化** → `pf_numba`(grid=True, **7.46x**)。
  CV は exp011 と等価(むしろ −0.35)。1 プロセス all-core で 773 を ~23 分。
  ※ さらに詰めるなら NUMBA_NUM_THREADS=1 の grid カーネル × 坑井並列(multiproc)も可。
- **本番 GPU(CUDA)** → `pf_torch`。MPS では numba_grid に劣後(3.53x)だが device 自動選択で
  CUDA 環境でも即動く。真価は**多坑井同時バッチ**(カーネル起動を坑井間で償却)で、未実装の伸びしろ。
