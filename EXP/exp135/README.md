# exp135 — 単純PFの井別RMSE分布調査（diffuse伸びしろの所在）

## 施策（ユーザ依頼）
exp132/133 で「少数の壊滅井(thin-tail)を直してもLBに転移しない＝**diffuse(多数井全体)の精度向上が必要**」と
確定。そこで**単純PF(typewell, 128-seed lik-ensemble scale=5 = deployed exp011)の井別RMSE分布**を honest 773 で
測り、全体的な伸びしろがどこにあるかを定量化する。`run_pf_dist.py`(堅牢チャンク実行)/`analyze_dist.py`。
**サニティ: persist pooled=15.9099 + PF pooled=11.0791(exp011 CVと完全一致=canonical PF正確再現)**。

## 結果

### 1. 井別RMSE分布（右に長い裾）
| 統計 | 値 |
|---|---|
| pooled(指標) | **11.08** |
| mean per-well | 7.96 |
| **median per-well** | **5.63** |
| p10 / p25 | 2.33 / 3.43 |
| p75 / p90 / p95 / p99 | 9.70 / 16.39 / 21.04 / 36.87 |

→ **pooled 11.08 ≫ median 5.63 = pooled はテール膨張**。半数の井は RMSE<5.6ft、1/4は<3.4ft で**bulkは既にかなり良い**。

### 2. テール集中度（Lorenz）— pooledを少数井が支配
| worst x% 井 | 累積SSE share |
|---|---|
| worst 5%(39井) | **51.1%** |
| worst 10%(78井) | 64.3% |
| worst 20%(155井) | 78.5% |
| worst 50% | 94.8% |

→ **pooled指標の半分は たった39井(5%)で決まる**。だから少数井改善(ramp等)は52井LBに乗らない(exp132/133)。

### 3. PF vs persistence — 易井で過剰移動・難井で大改善
- PFがpersistに勝つ: **586/773(76%)**, median Δ **−4.01ft**(典型井でPFは4ft改善)。
- **だが易井(persist_rmse<5, 77井)ではPFが勝つのは39%・median Δ +0.72(PFが悪化)** = **PFの過剰移動**(exp096/098)。

### 4. ★難易度五分位別ヘッドルーム（最重要）
| 五分位 | persist_rmse med | **PF_rmse med** | PF pooled | SSE share |
|---|---|---|---|---|
| Q1易 | 5.02 | **5.00** | 8.96 | 11.8% |
| Q2 | 7.84 | **5.31** | 8.78 | 12.7% |
| Q3 | 10.67 | **5.63** | 8.86 | 13.5% |
| Q4 | 14.27 | **5.70** | 9.55 | 14.9% |
| Q5難 | 23.03 | **7.46** | 16.78 | **47.1%** |

→ **PFは難易度を平坦化**: persistは5→23と開くのに、**PF median はQ1〜Q4でほぼ一定の ~5.0〜5.7ft**。
これは PF が大半の井を **GR登録＋井内floor(~5ft, exp073 oracle 4.9)** まで持ってくることを示す。
**Q5(難20%)に SSE の47%が集中**(median 7.46だが pooled 16.78=Q5内に壊滅サブテール)。

## 結論（diffuse伸びしろの所在）
1. **bulk(Q1〜Q4, 80%の井)は既に PF median ~5〜5.7ft の floor 近傍**。この~5ftは GR登録＋井固有レベルオフセット
   の壁(exp073/exp106)で、**GR単体からの diffuse 上積み余地は小さい**。
2. **pooled の room はテール(Q5=47% SSE)だが、テール改善は非転移**(exp132/133 ramp が実証)。
3. **転移する diffuse レバー(PFエンジン側)= 過剰移動を抑える(易井/自信過剰井で persistence へ縮約/ゲート)**。
   Q1で PF が persist を悪化させている(median +0.72, pooled 8.96)のがそれ。これは**既に効いた実績の路線**:
   exp012(global shrink c=0.78 → LB 9.15→8.94)/exp017(seed_std shrink)。多数井に薄く効き **52井LBへ転移済**。
4. **PFエンジン外の diffuse 本命= 直交アーム blend**(PF⊥UK⊥HGB → exp041/093/119, LB 8.4)。bulk floor(~5ft)を
   越える diffuse 精度は blend 多様性が担う(PF単体精度向上はblend価値に直結せず=exp093直交性天井)。

→ **要約: 単純PFの bulk は floor 近傍・pooled はテール膨張。転移する全体改善は (a)過剰移動の縮約ゲート(exp012/017系,
小だが確実) と (b)直交blend(exp041系, 本命) であり、テール壊滅井の個別救済(ramp)ではない。**

## ファイル
`run_pf_dist.py`(per-well runner)、`analyze_dist.py`(分布診断+作図)、`pf_dist_per_well.csv`、`pf_dist.png`(6パネル)。
