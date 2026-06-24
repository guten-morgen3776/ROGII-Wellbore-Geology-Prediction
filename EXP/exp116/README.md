# exp116: dz/dMD と dTVT/dMD の関係検証

## 施策

ユーザ仮説の検証:
- ディップ(地層傾斜)が小さい井: `dz`(深度方向変化率)と `dTVT`(真垂直厚変化率)は
  ほぼ完全な逆相関 → `corr(dz, dTVT) ≈ -1`
- ディップが大きい井: この関係がずれる
- `dTVT ≈ a·dz + b` で最小二乗フィッティング → `a, b` の分布を出す

773 train 井すべてで per-well に `a, b, corr, R², 構造ディップ` を算出
(MD は全井 1ft 等間隔なので `dz/dMD = ΔZ`, `dTVT/dMD = ΔTVT`)。
full-well と lateral(横引き区間)の双方で集計。

- `analyze_dz_dtvt.py` … 773井解析 → `per_well_metrics.csv`, `summary.json`, `dip_strata.csv`
- `make_figs.py` … fig1〜fig5

## 結論（要約）

**仮説は「半分正しく、核心部分は訂正」。** 検証で恒等式レベルの強い結果が出た。

### 1. 決定的な恒等式（本検証の土台）
全772井で **`pos = TVT + Z = EGFDL + C_well`（per-well 定数）が成立、残差 std = 0.0066 ft（実質ゼロ）**。
EGFDL は地層下端マーカーで、6マーカーは全て平行（井ごとに同一傾き、exp106「6地層平行」と整合）。
これより **`TVT = EGFDL − Z + C_well`**、したがって

```
dTVT = dEGFDL − dz        （厳密な恒等分解、統計近似でない）
```

`dEGFDL`(= マーカーの傾き × 水平移動量) が「構造ディップ項」。

### 2. `dTVT ≈ a·dz + b` の係数分布（fig1）
| | a 平均 | a 中央 | a std | b 平均 | b 中央 | b std |
|---|---|---|---|---|---|---|
| full-well | **-1.002** | -1.000 | 0.061 | 0.005 | 0.024 | 0.035 |
| lateral | -0.832 | -0.855 | 0.203 | 0.006 | 0.018 | 0.030 |

- **傾き a ≈ −1**（full-well で極めて鋭く −1）。lateral では dz が小さいため推定が緩く広がる(-0.83)。
- **切片 b の分布は双峰（±0.03付近）**。これは井が地層ディップに対し
  **updip / downdip の両方向に掘られる**ため（exp112「双峰方位」と一致）。
  `b ≈ 平均(dEGFDL) = ディップを井方向に投影した量`。

### 3. corr(dz, dTVT) の分布（fig2）
- full-well: 平均 **−0.971**、中央 −0.986 → ほぼ全井で逆相関が成立（仮説の前半は **確認**）。
- lateral: 平均 −0.643（dz が小さく構造項が相対的に効くため緩む）。

### 4. 「緩み」を決めるのはディップ磁度ではなく **分散比**（fig3, fig4 ← 仮説の訂正）
`corr(dz,dTVT) = corr(dz, dEGFDL − dz)`。cov≈0 を仮定すると closed-form:

```
corr ≈ −1 / sqrt( 1 + var(dEGFDL)/var(dz) )
```

- **観測 corr_lat と理論曲線の相関 = 0.93**（fig3、理論曲線にデータが乗る）。
- corr が −1 から緩むのは `var(dEGFDL)/var(dz)` が大きいとき。すなわち
  **dz(井の上下うねり)が小さい区間ほど、構造項のばらつきが相対的に効いて緩む**。

ここが仮説の **重要な訂正点**:
- **Spearman(|dip|, corr_lat) = 0.02 ≈ 0** → **ディップの大小は corr を緩めない**。
  理由: 一定ディップは `dEGFDL` を per-step で**定数**にする＝分散に寄与しない。
  corr の緩みを生む `var(dEGFDL)` は、**軌道の方位変化・非平面性・水平ステップの変動**から来る。
- **Spearman(|dip|, |b_full|) = 0.92** → **ディップは『切片 b』にほぼ完全に出る**（fig4左）。
  傾き a でも corr でもなく、b がディップの読み取り口。

| |dip| 層 | n | corr_full | a_full | \|b_full\| | corr_lat | \|b_lat\| |
|---|---|---|---|---|---|---|
| 0–0.5° | 6 | -0.948 | -1.054 | 0.008 | -0.609 | 0.005 |
| 0.5–1° | 27 | -0.960 | -1.003 | 0.015 | -0.654 | 0.011 |
| 1–2° | 418 | -0.971 | -1.003 | 0.029 | -0.648 | 0.024 |
| 2–3° | 292 | -0.973 | -1.002 | 0.041 | -0.640 | 0.034 |
| 3°+ | 29 | -0.978 | -0.986 | 0.057 | -0.583 | 0.051 |

→ corr は dip でほぼ不変、`|b|` だけが dip と単調に増える。

## まとめ（一行）

`pos=TVT+Z=EGFDL+C`（残差0.007ft）から **`dTVT = dEGFDL − dz` は厳密**。
よって **a≈−1・b≈0・corr≈−1** は構造的に成立（仮説前半 ✅）。ただし
**ディップは corr/傾き でなく『切片 b』に出る（Spearman 0.92）**、corr が −1 から緩むのは
ディップ磁度でなく **`var(dEGFDL)/var(dz)`（理論 −1/√(1+r) と相関0.93）** が支配する（仮説後半 ✏️訂正）。

## 追加分析（ユーザ依頼）: b 二峰の空間分布 と (X,Y,Z,b) クラスタリング

依頼: ① b の二峰を `high_b_peak / low_b_peak / edge / others` で色分けして空間(X-Y-Z)分布を可視化、
② 井を `(X, Y, Z, b ピーク)` でクラスタリングして結果を可視化。
3探索(カテゴリ化/クラスタリング/空間解釈)を並列実行し、各々を独立再計算で敵対検証(全 confirmed)。
- `fit_b_categories.py` → `b_categories.csv`、`run_clustering.py` → `cluster_metrics.csv`/`cluster_assignments.csv`
- `plot_b_spatial_cluster.py` → `fig6/fig7/fig8`（本節の図）

### ① b カテゴリ定義と空間分布（fig6）
GMM(2成分)で二峰を分離（負峰 mean −0.033/sd 0.011/w 0.44、正峰 +0.034/0.010/0.56、峰間 6.7sd）。
谷はほぼ空（|b|<0.005 は **1/773**）。4分類: **high_b_peak=413 / low_b_peak=321 / edge=24 / others=15**。
- 注: `edge`(峰間の曖昧域)と `others`(極端裾)の**正確な件数はしきい値依存**(EDGE_W=0.015/SD_MULT=2.5)。
  しきい値に依らず頑健なのは「強い二峰性・ほぼ空の谷・主2群 約413/約321」。
- **空間分布の所見**: high_b(赤) と low_b(青) は**地図位置で分離せず入り混じる**（fig6a）。深さ方向も
  滑らかな単一構造(地域ディップ ~2.09°)で、カテゴリは深さに依らない(fig6c)。→ b は位置で決まらない。

### ② (X,Y,Z,b) クラスタリング（fig7）
位置 `(x_mid,y_mid,z_mid)` を標準化、特徴 A=(xyz) / B=(xyz,b_full)。KMeans/GMM/Agglomerative/DBSCAN、
b 重み {0.5,1,2} も。一致は ARI/AMI vs **typewell grp(54=既知の地質コンパートメント)**。

**結論: b を足すとクラスタは grp 復元を悪化させる（b は空間/地質と直交する別軸）**
- k=54 で **km_xyz ARI 0.444 → km_xyzb 0.371**（悪化）。最良は xyz のみ・agglomerative ward k=12（ARI 0.385/AMI 0.668）。
- head-to-head(同 method+k)で b 改善は w1 で 0/22、b 重み↑で単調悪化(平均 ARI 0.237→0.187→0.137→0.118)。
- 理由: grp が b を説明する η²=**0.16**(弱)、within-grp の b sd=0.0289≈全体 sd の **83%**、
  **54 grp 中 35 grp が b の両符号を含む**(fig7下: 同一フィールド内に updip/downdip 両方が共存)。

### なぜ b は位置でなく方位で決まるか = **b は「ディップ × 掘削方位」**（fig8）
敵対検証で確定した b の正体:
- 地域ディップ面はほぼ一様（z_mid~平面(x,y) R²=0.916、dip 2.09°、downdip方位 137.6°/updip 317.6°）。
- b は地図位置で説明不可（b~平面(x,y) R²=**0.010**）。一方で**地域ディップを井の掘削方位に投影した量**で説明(R²=**0.913**)。
- 掘削方位は二峰(~137°/~317° の双方向掘り)で、**b 符号と1:1**(downdip方位掘削は b>0 が0.0%、updip方位は99.5%)。
- **`corr(dip_deg, b)=0.9935`・符号一致 1.000 → b は符号付き局所ディップそのもの**(b≈tan(dip))。
- ∴ b の二峰 = 「同一コンパートメント内で逆向きに掘った井での符号反転」。grp(地質区画)を横断する**掘削方位軸**。
- 注: 敵対検証で interpret の補助主張1つ(`z_toe-z_heel>0` カウント)は**空虚**と判明し撤回(dz>0は773中1井のみ)。
  主証拠の方位投影/dip_deg 系(clean)は全て confirmed。

## 図
- `fig6_b_category_spatial.png` … ① b カテゴリの空間分布(平面/3D/構造断面/ヒスト)
- `fig7_cluster_xyzb.png` … ② (X,Y,Z,b) クラスタリング(xyz vs xyzb vs 真grp + 代表フィールド拡大)
- `fig8_b_is_dip_projection.png` … b の正体=ディップ×掘削方位(方位quiver/方位↔b符号/dip_deg↔b 1:1)
- `cluster_overview.png` … (サブエージェント版)grp/b 空間・ARI 曲線
- `fig1_ab_dist.png` … a, b の分布（a≈−1、b 双峰）
- `fig2_corr_dist.png` … corr(dz,dTVT) の分布
- `fig3_corr_theory.png` … corr の緩み vs 分散比（理論曲線、相関0.93）
- `fig4_dip_signature.png` … ディップ→b（Sp0.92）/ ディップ↛corr（Sp0.02）
- `fig5_examples.png` … 例井（pos恒等式 + dz–dTVT 散布、タイト/緩い）
- `fig9_predict_rmse.png` … 予測法 honest CV(変種別RMSE, oracle vs operational)
- `fig10_predict_diagnostic.png` … 核心診断(訂正): ディップは予測可能だが steer out、残る wander 予測不能
- `fig11_predict_examples.png` … 例井予測(persistence / oracle / operational)
- `fig12_neighbor_ab.png` … ★改訂版(exp029流近傍+掘削方位b+収縮): persistence+3.76(12.15)/b OOS R²0.98/c最適0.6
- `fig13_estimation_accuracy.png` … a,b の train 推定精度(b R²0.98 当たる / a R²≈0 当たらない / 何が空間予測可能か)
- `fig14_inference_examples.png` … 推論結果: 誤差分位 p10〜p99 代表井の 予測/真/persistence TVT vs MD(`plot_inference.py`)
- `fig15_inference_summary.png` … 推論サマリー: 井別 RMSE method vs persistence + 改善分布(改善井72%/中央+2.3ft)

## 予測法の検証(ユーザ依頼③): 近傍(a,b)→未知井(a,b)→TVT 予測

依頼: クラスタした近傍井の(a,b)から未知坑道の(a,b)を推定し、掘削方位(PS前で既知=リーク無)も使って
`TVT_pred(MD)=TVT(PS)+a·(Z(MD)−Z(PS))+b·(MD−MD_PS)` で eval ゾーンの TVT を予測。
恒等式 `dTVT=dEGFDL−dz` から per-step a=−1、自由度は b·N(=ディップ線形外挿)。
全 773 honest pooled CV(persistence=15.9099 で集計検算)。独立再実装+バグ/リーク監査+救済探索を
並列ワークフローで敵対検証(全数値 confirmed)。
- `predict_ab.py` → `predict_ab_results.csv`, `predict_diag.csv`
- `plot_predict.py` → `fig9/fig10/fig11`
- 救済探索: `rescue_*.py`(下節)、独立検証: `independent_verify.py`, `verify_diag.py`

### ⚠️この節の「NO-GO」は下記『改訂』で部分訂正

> 当初版は近傍選択が**緩く(全井12-NN)**・**収縮なし**だったため operational が全滅した。
> ユーザ再設計(exp029流の絞った近傍 + 掘削方位b + 収縮)を忠実実装すると **persistence を +3.76 改善(honest 12.15)**。
> 下記「## 予測法 改訂」を参照。本節の数値・診断(steer out, レバー腕, b_full リーク)は正しいが、
> 「operational は persistence を超えない」という結論は**誤り**だった。

### (当初)結論: 緩い近傍では NO-GO。「ディップ無価値」は誤りで「steer out」が正しい

honest CV(773フル, ft):

| 変種 | RMSE | 種別 |
|---|---|---|
| persistence (a=0,b=0) | **15.91** | baseline |
| oracle 自由(a,b) | 5.34 | 天井(eval真値fit, 過適合で到達不能) |
| oracle a=−1,best b | 7.59 | 天井 |
| a=−1, b=0 (既知Zのみ) | 107.5 | operational ✗ |
| a=−1, b=局所D·方位(本命) | 28.6 | operational ✗ |
| a=0, b=構造b(azimuth×dip) | 108.5 | operational ✗ |
| 近傍(a,b)平均(ユーザ案) | 72.9 | operational ✗ |
| **leak-free rescue 最良**(shrinkage+近傍dip+IDW level残差) | **15.23** | operational(honest OOF) **+0.68** |

- **生の operational 変種は全て persistence 以下**(レバー腕 ΔZ~100ft・N~6500ft が b 誤差を激増)。
- 強い収縮(c≈0.1)+leak-free 近傍ディップ+近傍 level 残差 IDW でようやく **15.23(+0.68)**。
  だが UK 床 10.64・blend 8.26 に遠く、その +0.68 の主因は**近傍 level 残差 IDW(=弱い UK 再発明)**で
  ディップ項の寄与はごく僅か。→ 本線採用価値なし。

### ★敵対検証で判明した2つの訂正(重要)
1. **「ディップは TVT 予測に無価値(corr≈0)」は私のフレーミング誤り**。私は b_struct を
   *a=0 の純TVTドリフト率 b_a0(≈0)* と相関させていた。a=−1 の正しい b は*地層ディップ率 b_am1*で、
   **corr(b_struct, b_am1)=0.9936**(fig10a)。**ディップは正しい b を完璧に予測する=実在・予測可能**。
   正しい言い方は「**ディップは steer out**(掘削が地層を追い dZ と相殺、純TVTドリフト≈0)」(fig10b)。
2. **`well_features.csv` の b_full / dip_deg は LEAK**(full-well の diff(TVT)で fit=eval真値混入)。
   これを使う大きな"勝ち"(13–14)は全てリーク。leak-free(pre-PS/近傍のみ)では +0.68 が上限。

### 根本原因(3つの複合)
1. **steer out**: ディップは方位で予測可だが、井が地層に沿って掘られ純 TVT ドリフト≈0(加える信号がない)。
2. **レバー腕**: a=−1 で残差 b 誤差×N(最大6500ft)が壊滅的に増幅。corr 0.99 でも足りない。
3. **per-well wander 予測不能**: 残る eval TVT は非線形 slope-wander(分散比1.91, pre-PS→eval slope corr≈0.01,
   oracle a の kNN OOS R²=0.06)。単一(a,b)線で捉えられず、oracle 5.34 は到達不能な過適合。
   この残差こそ exp105/106 の井固有レベルオフセット=面側 floor(UK 10.64)の領域。

→ (当初の早計な結論) persistence-prior + UK surface + blend の既存本線が正。**↓改訂で訂正**

## 予測法 改訂(ユーザ再設計, 確定): exp029流 近傍 + 掘削方位 b + 収縮

ユーザ指摘: ①近傍に**絞らない**と空間類似は無意味(exp029流 K近傍・距離重み) ②各 train 井の最適 b は
**既知**(対象井以外は分かる)→ 近傍から内挿(リーク無) ③**b は掘削方位(既知)で当てやすい**。忠実実装:
- `neighbor_ab.py`(変種スイープ) / `neighbor_ab_final.py`(nested CV) / `plot_neighbor_ab.py`→`fig12`
- 予測式を deviation 補正で: `TVT_pred = TVT(PS) − c·(ΔZ − b·ΔN)`(= a_eff=−c の収縮, b_eff=c·b)。
- b = 近傍K井の既知 b_am1 から **掘削方位ベクトル D を最小二乗**で解き `b = D·u_self`(双方向掘りの符号も自動処理)。

### 結論: **persistence を honest +3.76 改善(12.15)** — ユーザ設計は有効。ただし UK 未満で標準では非優位

| 手法 | honest pooled RMSE | 備考 |
|---|---|---|
| persistence | 15.91 | baseline |
| **本手法(掘削方位b + 収縮 c≈0.6, K=80)** | **12.15** | nested-c OOF 12.18(c≈0.55–0.6 で fold 安定)= 過適合でない |
| UK 面推定(exp029) | 10.64 | |
| blend(既存最良) | 8.26 | |

検証で確定した、ユーザ指摘どおりの点(fig12):
- **b は掘削方位で当たる**: 近傍 D·u の **OOS R² = 0.983**(corr 0.992)。「b はやりやすい」は正しい。
- **近傍の既知最適 b を使うのは正当**(リークでない): これで +1.8(pre-PS のみの超保守版 15.33 → 12.15)。
- **近傍を絞る/方位多様性**: D(dip ベクトル)推定に効き、K 大ほど良い(K=4 R²0.82 → K=80 R²0.98)。
  ※ dip 項は地域構造ゆえ近傍多めが良い。一方 level 残差項は同フィールド限定が効く(用途で近傍幅が違う)。

### なぜ UK に届かないか(b は当たるのに)
- **a は予測不能**: 自由 a の近傍内挿 OOS R²=**−0.18**(collinear/wander)→ a は固定/収縮しかない。
- **レバー腕**: b は R²0.98 でも残差 ×N(最大6500ft)が効くため、**生 a=−1(c=1)は悪化**し、
  収縮 c≈0.6(=a_eff−0.6)が内部最適(fig12c)。完全 b なら c=1 で 7.59 だが、b 誤差がそれを許さない。
- 残る per-well wander は[[exp106-geology-surface-estimation-error]]の面ズレ=UK の領域。

### a,b それぞれの train 推定精度(`estimation_accuracy.py`, fig13)
LOO で各井の真の最適値に対する近傍推定の当たり具合(773 honest):

| 量 | 目標 | 推定 | OOS R² | corr | RMSE | bias |
|---|---|---|---|---|---|---|
| **b** | b_am1(=a−1の最適b=地層ディップ率) | 近傍K80 掘削方位 D·u | **0.983** | 0.992 | 0.0044 | ≈0 |
| b(方位なし) | b_am1 | 近傍 plain IDW | 0.750 | 0.880 | 0.0172 | ≈0 |
| **a** | a_free(自由joint fit) | 近傍 IDW | **−0.05** | 0.29 | 0.573 | ≈0 |

- **b はよく当たる(R²0.98)**。掘削方位の利用が plain IDW 0.75 → **0.98** へ押上げ(双方向掘りの符号処理＝「b はやりやすい」の正体)。bias≈0。
- **a は当たらない(OOS R²≈0, corr0.29)**。重要: a は**各井では精密に確定**している(井内回帰 SE_a≈0.008 ≪ a_free 井間 std 0.56=比0.015)。
  つまり a の井間変動は本物の信号だが、**空間的にランダム**で近傍から予測できない。
  理由: ΔZ と dN は井内で強共線(|cos|≈0.998)で、a/b の分離は**井固有の Z-wander**に支配される idiosyncratic 量だから(地質ディップ b と違い空間的に滑らかでない)。
- **∴ 手法は a を per-well 推定せず固定/収縮(a_eff=−c=−0.6)し、当たる b だけ近傍推定する**のが正解だった。
- **レバー腕**: b は R²0.98 でも `|Δb|×dN` は eval 全点で中央 4.4ft/p90 18ft(収縮前)。収縮 c=0.6 後で中央 2.6ft/p90 11ft。これが RMSE 12.15 の主要因の一つ(b はほぼ当たるが評価長 N が長く残差を増幅)。

### 次の一手(本当の価値): **UK との直交性 → blend アーム化**
本手法は「**既知 Z 軌道 × ディップ**」を使い、UK の純空間 surface kriging とは別軸。standalone は UK 未満でも
直交すれば blend に効く可能性([[exp093-blend-orthogonality-ceiling]]の天井は要確認)。次 exp で
exp075/UK 予測との残差相関・blend 寄与を測るのが筋。

### 提出 notebook(本手法オンリー, blend なし)
- `build_submission_nb.py` → **`submission_exp116.ipynb`**(Kaggle Code Competition 用, 自己完結)。
- Kaggle/ローカル両対応のパス解決、train から参照(b_am1/PS位置/掘削方位)を構築 → test eval を予測 → `submission.csv`。
- notebook 内に **honest LOO 自己検証セル**(実行で 12.1525 を再現)。`K=80, C=0.6`。
- ローカル `input/test` はサンプル(=train複製)のためフォーマット検証のみ(列/行/id 完全一致・NaN無を確認済)。

---
## rescue 探索 (operational で persistence を超えるか) — 2026-06-23

scripts: rescue_ab.py / rescue_refine.py / rescue_mechanism.py / rescue_final.py /
         rescue_leakfree.py(★決定版) / rescue_combine.py(★最良)

予測式: pred = tps - c*(dZ_eval - b*dN_eval) [+ kap*IDW(近傍 level residual)]
 = persistence に「実降下 dZ - 構造ディップが説明する降下 b*dN(=ジオステア偏差)」を c収縮で部分補正。

### ★最重要: b_full / dip_deg は LEAK だった
well_features.csv の b_full は analyze_dz_dtvt.py が **full-well の diff(TVT)** で fit(eval真値混入)。
bself(=b_full)を使うと honest OOF 14.32(gain +1.59)と劇的だが、これは eval-zone TVT を読んでいるリーク。
→ pre-PS の EGFDL(=TVT_input+Z, 既知)の slope で b を leak-free 再計算して再評価。

### leak-free honest GroupKFold OOF (grp 5fold, 係数は他foldで選択)
- persistence = 15.9099
- bself_lf (自分 pre-PS dip) 単独 ≈ +0.03 (ほぼ無力)
- bnb_lf (近傍 pre-PS dip を方位投影) deviation補正単独: OOF 15.52, gain +0.39
- + IDW level residual を併用(combined): **OOF 15.2266, gain +0.68** ← leak-free 最良
  c≈0.08-0.12, kap≈0.5-0.65, 5fold で安定選択。

### 結論
横引き drift 法は **shrinkage + 近傍構造ディップ(leak-free) + 近傍level残差IDW** で
persistence を **+0.68ft 超える(15.23)** ことが honest OOF で確認できた(超えられないは誤り)。
ただし UK 床(10.64)・blend(8.26)には遠く、本線採用価値は低い。
自分の生 b/a/dip(full-well由来)は eval真値リークなので使用禁止 → pre-PS か近傍のみ。
