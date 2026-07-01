# exp168 — base/t8/combined/kde を per-well で leak-free ブレンド(易井 no-harm + 崩壊軽減)

> ユーザ依頼: exp166 で 4 つの PF 亜種(base / t8 / combined / kde)の得意不得意を測った。
> ここでは **selector を除外**(本質が persistence との後段ブレンドのため)し、残り 4 arm を
> **どういう時にどう使い分けるのが最適か** を分析し、**well ごとにブレンド**する方法を探す。
> 意識するのは **「簡単な井を悪化させずに、崩壊を軽減する」**。実装は本フォルダ。

## 核心の道具 — exp166 の per-well Gram で「PF を一切再実行せず」全ブレンドを探索

exp166 が各井について **Gram[7,7] = Σ_pts r_a·r_b**(arm 残差 r_a=pred_a−true の点積行列)を
保存していた([[exp166]] が将来の組み合わせ用に残したもの)。これを使うと:

- **任意の per-well 凸ブレンド** w(Σw=1)の honest pooled RMSE が解析的に出る:
  `SSE_well(w) = Σ_pts(Σ_a w_a r_a)² = wᵀ G_well w`(真値非依存)→ PF 再実行ゼロで全ブレンド空間を探索。
- **leak-free な arm 不一致信号**が Gram から無料で出る(真値が相殺):
  `dis_ab = √((g_aa+g_bb−2g_ab)/n) = RMS(p_a−p_b)`、`sdis_ab = (se_a−se_b)/n`。
  → 「崩壊しそうな井」を **truth を覗かずに** 判定でき、deploy 時も予測だけから計算可能。

実装: [blend_lib.py](blend_lib.py)(Gram ロード+任意重み pooled+oracle QP+leak-free 特徴)。
base pooled=**10.7248** で exp166/exp160 と完全一致(集計健全性 OK)。

## Phase1 — ブレンド地形([analyze_landscape.py](analyze_landscape.py), [fig_blend_gate.png](fig_blend_gate.png))

| 着眼 | 結果 | 含意 |
|---|---|---|
| **全井共通 最適凸ブレンド**(leak-free・deployable) | **0.55·combined + 0.45·kde = 10.194**(−0.53 vs base) | combined+kde の **残差 反相関**による分散低減(=ensemble)。base/t8 は重み 0。OOF でも 10.259 と再現=本物 |
| per-well oracle 天井(truth を覗く) | best-single 9.13 / convex 9.09 | だが **per-well argmin は seed 雑音を過学習**(kde が 313 井で「最良」=易井での僅差勝ち)→ leak-free 到達不能な楽観上限 |
| **leak-free 信号の判別力(AUC)** | dis(base,combined)= **0.98**(救済) / **0.76**(発散)、spread4=0.94/0.75 | arm 不一致は崩壊/救済を強く当てる。**幾何(z_span,n_eval)は ≈0.5 で無力**([[exp164]] と整合) |

**最重要の緊張**: global 固定ブレンド(10.194)は強いが、45% の kde 重みで **易井(<8)を +0.19 悪化**させる
= ユーザ原則違反。**per-well ブレンドの価値は「この易井税を払わずに崩壊を救う」ことにある。**

## Phase2 — gate 設計とフロンティア([gate_cv.py](gate_cv.py)/[gate_sweep.py](gate_sweep.py)/[frontier_final.py](frontier_final.py))

leak-free 信号(arm 不一致)で per-well にブレンドを routing。多数の gate 族を 5-fold OOF で比較した結論:

1. **per-well routing は raw CV では global 固定ブレンドを超えない**(最良 gate ≈10.24 ≈ global OOF 10.26)。
   gain の正体は combined+kde の分散低減で、それは全井共通でも取れる。
2. **gate の真価は「easy-harm ↔ ALL のフロンティア上の良い点」**を選べること(ユーザ原則そのもの)。
3. **kde は罠**: 単体で易井 +1.10 税。汎用学習 gate(多項ロジット)は **kde を易井に乗せて過学習**(易 harm +0.75)。
   → **combined 主体 + base 既定**の制約構造が正しく、自由学習 gate は劣る。
4. **kde は「同一 gate で combined と共発火」させると安全**: g≈0 の易井には決して乗らず、崩壊井でのみ分散低減に効く。

### 最終 gate(deploy 形)

```
z      = (dis_base_combined − μ) / σ          # leak-free, μ,σ=train fit
g      = clip(α·(z − τ), 0, 1)                 # τ=1.0(z>1σ の異常井でのみ発火), α=0.2(易harm≈0 の operating point)
w_well = (1−g)·base + g·(0.55·combined + 0.45·kde)
```
- **τ が「どの井を救うか」、α が「どれだけ救うか」** を分離([final_gate.py](final_gate.py) のフロンティアで発火%は α 不変=7%)。
- α は **pooled-SSE で fit しない**(常に過剰 rescue→易 harm 増)。**易 harm≤0 を保つ最大 α=0.2** を operating point に選ぶ。
- deploy 定数([deploy_params.json](deploy_params.json)): μ=1.4844, σ=3.3104, α=0.2, τ=1.0, R=(0,0,0.55,0.45)。

## 結果(honest 773 CV, 5-fold OOF, [final_gate.py](final_gate.py))★確定

| | ALL | 易<8 | 8-12 | 12-18 | 18-30 | 発散>30 |
|---|---|---|---|---|---|---|
| base | 10.7248 | 4.791 | 9.81 | 14.97 | 23.32 | 42.06 |
| **gate(α=0.2)** | **10.4641** | **4.788** | 9.77 | 14.79 | 22.77 | **39.88** |
| Δ vs base | **−0.2608** | **−0.003** | −0.04 | −0.18 | −0.56 | **−2.18** |

- **易井 harm = −0.003(=悪化どころか僅か改善)。崩壊層 −2.18ft。全層で改善。** ユーザ原則を厳密に達成。
- **773 井中 719 井(93%)は素の base のまま**(g=0)。発火は **52 井(6.7%)のみ**。
  易井(<8, 527 井)で発火するのは 16 井・平均 g=0.004 ≈ 0(易井はほぼ触らない)。難井(≥18, 54 井)は 15 井発火・平均 g=0.11。
- 単体 arm との比較: gate(10.464)は combined 単体(10.520, 易 harm +0.13)・kde 単体(10.693, 易 harm +1.10)を
  **ALL でも易 harm でも上回る**。global 固定ブレンド(10.194)より ALL は劣るが、**易 harm を +0.19→−0.003 に消した**のが本質。

### 転移特性(thin-tail だが downside-protected)

- 改善 dSSE の **上位 10 井 = 全 gain の 97%**(典型 thin-tail=崩壊救済依存。LB 非転移リスクは [[exp166]] と同質)。
- だが **52 井 bootstrap で P(改善)=80%**、mean −0.25 / std 0.49 / **p95=+0.04(最悪でも悪化ほぼ無し)/ p5=−1.68**
  = **非対称に favorable**。易井保護により downside が抑えられている(global 固定ブレンドにはこの保護が無い)。
- → public 52 井での go/no-go は不可(thin-tail, [[exp166]] 方針)。**判断主指標は honest CV(=private 期待)で −0.26、かつ原則を保証**。

## 結論 — 「いつ どの arm を使うか」([fig_usecases.png](fig_usecases.png))

| arm | 使う場面 | 根拠(層別 Δ vs base) |
|---|---|---|
| **base** | **易井(arms が一致する大多数, 点の 68%)の既定** | 易井で唯一の最適。t8/combined/kde は皆ここで僅かに税を払う |
| **combined** | **崩壊井の安全な救済**(arms が乖離=高 dis_base_combined) | 発散>30 で **−3.35**・易井 +0.13 のみ。build 参照が divergence guard([[exp132]]) |
| **kde** | **崩壊井の追加分散低減**(combined と同一 gate で共発火) | 18-30 −2.64 / 発散 −3.24。**ただし単独では易井 +1.10 の罠** → 必ず gate 越しで |
| **t8** | 本ブレンドでは **ほぼ不要**(combined/kde 救済が t8 の中難井改善を内包) | broad だが −0.18〜−0.46 と弱く、易 harm +0.05。LB 転移性は良い([[exp166]])が CV レバーではない |

**一言**: 易井=base のまま放置し、**leak-free な arm 不一致が立つ崩壊井でだけ combined(+kde)を gate で注入**するのが
4 arm の最適な使い分け。raw CV の最小化(=global 固定ブレンド 10.19)を追うと易井を壊すので、
**原則(易 no-harm)を守る operating point=10.46(−0.26)** が本筋。

## なぜ seed-不一致特徴(PF 再実行)を足さなかったか

崩壊予測の leak-free 信号として seed-disagreement([[exp096]]/[[exp125]], AUC~0.76)も候補だが、
**arm 不一致 dis_base_combined が既に AUC 0.98(救済)/0.76(発散)** と同等以上で、しかも **Gram から無料**・
deploy も 3 arm の予測から計算可能。重い PF 再実行に見合う上積みが見込めないため不採用(本 exp は Gram 解析で完結)。

## 提出 NB と検証([build_submission.py](build_submission.py))

**2 つの提出 NB を用意**(どちらも exp166 build_submissions.py の共有セルを再利用= honest CV を測った numba_grid PF と bit 一致・自己完結・CPU・出力 `submission.csv`・deploy=可視井 物理/隠し井 PF gate):

| NB | 使う arm | gate | honest OOF | 易 harm | コスト |
|---|---|---|---|---|---|
| [submission_gate_nb.ipynb](submission_gate_nb.ipynb)(3本) | base/combined/kde | `w=(1−g)base+g(0.55comb+0.45kde)`, α=0.2 | **10.4641**(−0.261) | −0.003 | 単一 NB の ~3 倍 |
| [submission_gate2_nb.ipynb](submission_gate2_nb.ipynb)(**2本, 推奨**) | base/combined のみ | `w=(1−g)base+g·comb`, α=0.15 | **10.4618**(−0.263) | −0.002 | 単一 NB の ~2 倍 |

→ **2 本版が実質同値(むしろ僅かに良い)で kde を走らせない分 ~1/3 速く・kde の thin-tail リスクも排除**。時間制約優先なら 2 本版を推奨。
9hr 超なら更に N_SEEDS を 64 等へ(gate 定数は 128 seed で確定)。2 本版 deploy 定数: [deploy_params2.json](deploy_params2.json)(μ=1.4844/σ=3.3104/α=0.15/τ=1.0/R=combined100%)、[final_gate2.py](final_gate2.py) で確定。

### ★ public LB 結果(2026-07-01 提出, clean A/B vs exp160 base LB 8.929)
| NB | honest OOF | **public LB** | vs base 8.929 |
|---|---|---|---|
| 3本(base+combined+kde) | 10.4641 | **8.901** | **−0.028** |
| 2本(base+combined) | 10.4618 | **8.902** | **−0.027** |

- **狙い通り: gate は LB でも base を割らず僅かに改善**(易井 no-harm 設計の downside-protection が public でも効いた。bootstrap 予測 P(改善)80%/p95+0.04 と整合)。
- **3本 8.901 ≒ 2本 8.902(Δ0.001=タイ)= kde は LB でも上積みなし**(honest CV の −0.0023 と一致)→ **2 本版で十分**。
- ⚠ 52井 public=高分散 draw ゆえ go/no-go は判断しない([[exp166]] 方針)。exp166 単体 arm(kde 8.867/selector 8.670)がこの draw では低いが、それらは honest CV が悪い(kde 10.69/selector は persistence 混合の別軸)= public の favorable draw。**主指標は honest CV(gate −0.26)=private 期待**で、gate が易井保護しつつ崩壊を削る設計は private で崩れにくい。

### parity / bankcheck / smoke([smoke_parity.py](smoke_parity.py))★
- **(parity)** deploy エンジンの base/combined arm の per-well SSE が per_well.csv の Gram と **bit 一致(rel ~1e-9)**
  + g=0 井の gate SSE も bit 一致 → **deploy engine == 解析 engine、gate 機構(dis 算出・blend 式)が正しい**。
  (kde arm は per_well.csv=fold-excluded bank / deploy=global bank の **意図的差**で照合対象外。これは exp166 kde NB と同一規約。)
- **(bankcheck)** kde を fold-excluded(CV)→global(deploy)bank に替えた時の gate CV 差 = **+0.0043**
  (honest 10.4685 → deploy-faithful 10.4728、発火 52 井のみ再計算)。**deploy 規約でも honest CV と実質同一**=−0.26 の gain は deploy で本物。
- **(smoke)** ローカル sample test を FORCE_HIDDEN で end-to-end 実行 → **14151 行・NaN/inf 無し・numba_grid 動作**(PF 井 3)。

### ★独立 敵対検証(4-lens workflow, blend_lib 非依存で per_well.csv から再導出)= **SHIP**
全主要数値が機械精度で一致(別実装で再計算): base 10.724825 / combined 10.519497 / **gate OOF 10.464072** /
Δ −0.260753 / **易 harm −0.003303** / 発散 42.063→39.885 / deploy μ,σ 完全一致。leak-free 恒等式
`min(g00+g22−2g02)=−1.16e-10`(丸めのみ)で **dis_base_combined は truth-free を確認**。μ,σ は train fold のみで fit・
easy 層は報告専用で gate に非混入・NB 定数は deploy_params.json と verbatim 一致。**ship-blocker ゼロ**。
skeptic の 3 指摘は全て shipped artifact では非該当(①dis_base_kde で易 harm +0.185 は未使用の反実仮想/
②whale 井 efe96181 が gain48.7% でも除外して残 772 井は依然 −0.135=狙い通りの標的救済/③易井 8 井の個別悪化は
発火易井の net では gain・hash-fold 再シャッフルでも易 harm +0.0011 で不変)。唯一の留保=thin-tail の LB 非転移は
信号固有の性質で defect でない(本 README で既述)。

## ファイル
- [blend_lib.py](blend_lib.py) … Gram ロード+任意重み pooled RMSE+leak-free 特徴+oracle/global QP
- [analyze_landscape.py](analyze_landscape.py) … 地形(global blend / oracle 天井 / AUC / 重み分位)→ `landscape.npz`
- [gate_cv.py](gate_cv.py) / [gate_sweep.py](gate_sweep.py) / [frontier_final.py](frontier_final.py) … gate 族の 5-fold OOF 探索
- [final_gate.py](final_gate.py) … 最終 gate の厳密 nested CV+operating point+転移特性 → `final_gate.npz` / `deploy_params.json`
- [build_submission.py](build_submission.py) … 提出 NB 生成(exp166 エンジン再利用)/ [smoke_parity.py](smoke_parity.py) … parity+bankcheck+smoke
- [make_figs.py](make_figs.py) … `fig_blend_gate.png`(地形+gate)/ `fig_usecases.png`(使い分け)
