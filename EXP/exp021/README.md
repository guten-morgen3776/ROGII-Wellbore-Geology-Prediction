# exp021 — オフセット井 KNN の重みを IDW → クリギング(バリオグラム)に置換

> exp004 の主役レバー(オフセット井の空間構造による地層面復元)について、
> 現状の **IDW 重み付き最小二乗平面** を **クリギング**(バリオグラムで空間相関を表現)に
> 置き換えたときの効果を honest CV(全773井)で検証する。
> 依頼の3点を実測で answer:**①Ordinary vs Universal どちらを使うべきか / ②異方性は効くか
> (方向別バリオグラム比較)/ ③exp004 に適用したときの効果**。

---

## 結論(先に)

| 施策 | pooled RMSE (773 honest CV) | vs exp004 plane | 判定 |
|---|---|---|---|
| exp004 IDW 平面(=baseline) | 12.2919 (本harness 12.2930) | — | — |
| **Universal Kriging (UK)** | **10.8638** | **−1.43 ft (−11.6%)** | ★ **採用推奨** |
| UK + 異方性 (UKa) | 11.0425 | −1.25 | 異方性は**悪化** |
| Ordinary Kriging (OK) | 12.1058 | −0.19(有意でない) | **不可**(平面と実質同点) |
| OK + 異方性 (OKa) | 14.3991 | +2.11 | 大幅悪化 |

1. **① OK vs UK → UK 一択。** RAW の地層深度場はバリオグラムが lag とともに **×70 で発散**(=強いトレンドが
   存在 → 定常仮定の OK は破綻、外挿で局所平均へ回帰)。トレンドを内蔵する **UK が正しい一般化**で、
   実測でも UK 10.86 ≪ OK 12.11。OK は exp004 平面に対し bootstrap 95% CI=[−0.84,+0.47] で **有意差なし**。
2. **② 異方性は効かない(むしろ悪化)。** 観測される ~2.3× の異方性は **坑井方位(~120°)に沿った
   サンプリング由来のアーティファクト**で、地質的異方性ではない(後述)。クリギングに入れると UKa/OKa とも悪化。
3. **③ exp004 への効果 → 大きい(pooled −1.43 ft / per-well 中央値 −0.79 ft, 511/773井で改善,
   Wilcoxon p≈4e-27)。** 近接井を **500ft 以内すべて除外した359井**でも UK−plane=**−1.12 ft** →
   利得の **~1.12/1.43 ft はリーク非依存の本物の空間構造**、残り ~0.31 ft は近接性の利用(後述・検証で分解)。

---

## なぜ exp004 の「平面」をクリギングに置換できるのか

exp004 の物理式は不変:`TVT = -Z + form_f(X,Y) + b_f`。
変えたのは **`form_f(X,Y)`(オフセット点群からの地層面復元)の推定器だけ**。

- exp004(現状): 各地層で近傍点群に **1次平面** `depth ≈ aX+bY+c` を **IDW 重み**
  `pw = exp(-r/r.std())` で WLS フィット([exp004_offset_spatial.py:162-179](../exp004/exp004_offset_spatial.py#L162-L179))。
  これは統計的には **トレンド面の OLS(ヒューリスティック重み付き)** であり、点群の*平面からの残差*を捨てている。
- exp021: その平面を **クリギング**(バリオグラムで点群の空間相関を表現した最適内挿)に置換。
  - **OK** = 定常・トレンド無しの最適内挿(重み Σλ=1)。
  - **UK** = `Z(x)=Σβ_k f_k(x)+ε(x)`, トレンド `f=[1,X,Y]`(exp004 平面と同じ族) + **残差 ε の GLS クリギング**。
    残差が純ナゲット(無相関)なら UK は GLS 平面 ≈ exp004 に縮退、残差に空間構造があればその分を上乗せ補正する。

**exp004 機構は完全据え置き**(PSアンカー / 地層別 knerr 加重 / drift cap ±100 / flat ブレンド L=40000 / damp)。
点群キャップ(N_CAP=200, 等間隔間引き)も全推定器で共通 → **推定器だけが違う厳密な A/B**
(plane-capped=12.2930 ≈ exp004 full-cloud 12.2919, 差0.001ft=キャップの無害性; flat=15.9099 一致=集計checksum)。

---

## Part A — バリオグラム構造と異方性([partA_variogram.py](partA_variogram.py))

検証手法:exp004 と同じ K=3 オフセット点群を250井ぶん再現 → 各点群で **局所1次平面で除去した残差**(UK が
クリギングする対象)の within-cloud 経験バリオグラムを SUM 集約 → 地層別にグローバルモデルを fit。

### Q1/Q2 等方バリオグラム:残差(UK)vs 生場(OK) — [fig1](fig1_omni_resid_vs_raw.png)

| 地層 | 残差 nugget/sill | 残差 eff.range | RAW 場の lag 成長 | 残差の lag 成長 |
|---|---|---|---|---|
| 全6地層でほぼ一定 | **≈0.26** | **≈8500 ft** | **×70**(発散=トレンド) | ×3.3(silling) |

- **残差の74%が空間構造**(nugget は26%のみ)で、相関距離 ~8500 ft は **坑井間隔(468〜1292 ft)を遥かに超える**。
  → 対象井(オフセット点から ≥468 ft)の地点でも残差相関 ~0.5 が残る → **クリギングが対象軌跡を補正できる**。
- **RAW 場は ×70 で発散** = トレンド支配 → **定常前提の OK は理論的にミスマッチ**(sill が無く外挿で平均回帰)。
  → **UK 指定**。これが①の理論的根拠で、Part B の実測(UK≪OK)と整合。

### Q3 方向別バリオグラム(異方性) — [fig2](fig2_directional_anisotropy.png)

| 方位 | 意味 | eff.range | nugget/sill | pair 数 |
|---|---|---|---|---|
| az 120° | 坑井に沿う(along-well) | 長い(~8600) | **低い 0.11-0.15** | **~3.2M(5倍)** |
| az 30° | 坑井に直交(cross-well, **対象井はこちら**) | ~6800 | **高い 0.56-0.60** | ~0.6M |

見かけの異方性比 ~2.3×(主軸 az120)だが、これは **アーティファクト**:
- 坑井の ~75% が az~120 を向く → az120 は同一坑井内の密で滑らかな点ばかり(pair 5倍・低ナゲット)、
  az30(対象井のいる cross-well 方向)は疎で高ナゲット。**主軸が坑井方位と一致**=典型的なサンプリング偏り。
- **主軸が6地層(整合層=同じ構造変形を受けるはず)で 75/120/165° と一致しない** → 真の地質異方性なら一貫するはず。

→ **「異方性は信用できない」と判断**。Part B でも UKa/OKa は悪化し、実測でも裏付けられた(②)。

---

## Part B — A/B honest CV([partB_cv.py](partB_cv.py) / [partB_compare.py](partB_compare.py)) — [fig3](fig3_cv_summary.png)

全773井 pooled RMSE(=公式集計と同一)、eval points=3,783,989。

| model | pooled | d vs plane | bootstrap95% d_pooled | per-well better/worse | pwmed |
|---|---|---|---|---|---|
| plane (exp004) | 12.2930 | — | — | — | 8.30 |
| **UK** | **10.8638** | **−1.43** | **[−1.75, −1.11]** | **511 / 262** | 6.92 |
| UKa | 11.0425 | −1.25 | [−1.55, −0.95] | 497 / 276 | 7.14 |
| OK | 12.1058 | −0.19 | [−0.84, +0.47] | 432 / 341 | 7.84 |
| OKa | 14.3991 | +2.11 | [+0.99, +3.26] | 396 / 377 | 8.56 |

### UK の改善の大きさ(unconditional = 正直な値)
- per-well delta(UK−plane)**中央値 −0.79 ft / 平均 −1.32 ft、511/773井で改善**、Wilcoxon p≈4e-27。
- ⚠️ **「plane が悪い井ほど UK が救う(最悪1/3で −2.14)」は回帰平均(RtM)の見かけ**だった(検証で指摘)。
  baseline の誤差でバケット化すると条件付き利得が水増しされる(プラセボ:UK の誤差でバケット化すると逆に
  最悪1/3が最小利得 −0.37 になる; corr(plane_rmse,Δ)=−0.37 vs corr(uk_rmse,Δ)=+0.15)。
  **正直な効果量は unconditional の 中央値 −0.79 / pooled −1.43。**

### dedup robustness(リーク分解):対象から D ft 以内のオフセット井を除外
| | md0 | md150 | md500 |
|---|---|---|---|
| plane | 12.293 | 12.289 | 12.689 |
| UK | 10.864 | 10.848 | 11.565 |
| **UK−plane gap** | **−1.43** | **−1.44** | **−1.12** |

- md150 は**ほぼ無検証**:最近接<150ft の井は 14/773(1.8%)しかなく gap が動かないのは当然(検証で指摘)。
- md500 は well **中心**距離でフィルタするが、クリギングは点群の**点**で重み付け(点間最小距離の中央値348ft<
  中心距離531ft)→ md500 でも近接点が残り、近接利用を**過小評価**しうる(検証で指摘)。
- そこで **「500ft 以内にオフセット井が1本も無い359井」**で独立確認:plane 13.11 / UK 11.99 →
  **gap −1.12 ft(中央値 −0.67)**。md500 と一致。⇔ 近接あり414井では gap −1.74。
- **結論(分解):全体 −1.43 ft = リーク非依存の空間構造 ~1.12 ft + 近接性利用 ~0.31 ft。**
  主成分は本物の構造で、spatial CV の楽観だけでは説明できない。

---

## なぜ UK が勝ち、OK が負け、異方性が効かないか(機序)

- **UK 勝因**:exp004 平面は点群の*平面残差*(構造の曲率・うねり、std≈10.5 ft)を捨てている。
  残差は range≈8500 ft で 74%構造化 → UK は対象軌跡上で残差を ~0.5 の相関で借りて補正。
  さらに UK のトレンドは **GLS**(バリオグラム共分散で declustering)であり、IDW のヒューリスティック重みより
  坑井ラインの冗長点に頑健。
- **OK 敗因**:トレンド非搭載 + 重み Σλ=1 制約 → 対象がオフセット点群の外(必ず ≥468 ft)に出ると
  **局所平均へ回帰**し、強傾斜の地層面を外挿できない。生場バリオグラムが発散(×70)している事実そのものが OK の前提崩壊。
- **異方性敗因**:アーティファクトの「主軸」は along-well(az120)。これを長相関軸として採用すると、
  予測に最も効く **cross-well(az30, 対象井方向)の相関を相対的に縮める** → 借りられる情報が減って悪化。
  異方性の向きが予測ジオメトリと逆。

---

## 検証(adversarial workflow — 4独立スケプティック + 統合)

結論を出す前に、4つの独立エージェントに「**反証せよ**」と指示して監査(コードを読み・独自にスクリプトを再実行)。

| 監査軸 | 判定 | 要点 |
|---|---|---|
| **クリギング数学**(geostat.py) | **confirmed**(高) | OK/UK 系を**独立な共分散形ソルバと照合し 1e-12 一致**。UK は平面場を厳密再現(5.7e-14)、重み Σλ=1・トレンド不偏制約も厳密。pred は Lagrange乗数でなく重み行を使用。合成傾斜面で OK は局所平均へ潰れ RMSE 80(=機序の裏付け)。**バグ無し**。 |
| **A/B 公平性**(partB_cv.py) | confirmed(高) | 全modelで flat/true/wids/lens が**バイト一致**(差は pred のみ)。self-leak=0。同一キャップ点群を共有。plane は無キャップで 12.2913≈exp004 12.2919。 |
| **異方性アーティファクト** | **confirmed**(高) | 坑井方位 88%が[90,150)°。**軸/比を総当たりスイープ→全設定が等方より悪化**、軸を90°入替えても救えない。UKa−UK bootstrap CI=[+0.07,+0.28](有意に悪化)。 |
| **リーク&統計** | confirmed w/ caveats(高) | bootstrap/Wilcoxon は妥当(p≈4e-27)。**RtM 指摘**と **md150 無検証/md500 過小評価**を指摘(上で反映済)。 |

**監査で入った重要な修正(本READMEに反映済):**
1. **「plane 最悪井ほど UK が救う(−2.14)」は RtM の水増し** → 正直な値は per-well 中央値 **−0.79** / pooled −1.43。
2. **dedup の解釈精緻化** → 利得 −1.43 を **空間構造 ~1.12 ft + 近接利用 ~0.31 ft** に分解(359井で独立確認)。

**設計上の裏取り(監査が確認):** UK 行列は実座標(~3e6)では無中心だと cond~8e15 で特異 → **座標中心化が必須**。
本実装は中心化済([geostat.py:183](geostat.py#L183),[189](geostat.py#L189))。
**未修正の軽微な差(無害)**:plane 枝の IDW 重み `r.std()` を地層マスク後の部分集合で計算(exp004 は全点群で1回)。
NaN 含む地層で plane 予測が局所的にズレるが pooled では **plane を +0.0006 ft *有利*にする方向**(=UK 利得を水増ししない)。

---

## exp004 への適用 推奨

- **UK(等方・残差バリオグラム・1次トレンド)を exp004 の平面の代替として採用推奨**。honest CV で pooled −1.43 ft
  (うち **リーク非依存 ~1.12 ft**)、機序明快、数学/公平性は監査済。**OK と異方性は不採用**。
- 注意/caveat:
  - この −1.43 は **773 spatial CV** の値。本コンペは CV≫LB の楽観が既知([[rogii-exp005-honest-cv]],
    [[rogii-exp010-edge-extrap]])。dedup 分解で ~1.12 ft はリーク非依存と確認したが、**LB 確定は要提出**。
  - UK でも **262/773 井は悪化**(数井のオーバーシュート)。knerr 加重 / drift cap で大崩れはしないが、
    **plane と UK の per-well ブレンド**(信頼度ゲート)で更に伸びる余地。
  - 計算コスト:全773 CV で UK ~23s(9プロセス並列, N_CAP=200)。Kaggle 提出でも軽い。
- **次の一手**:
  1. exp004 / 公開NB cloud-plane(9.98)・スタック(9.50, [[rogii-exp019-stack]])の **平面材料を UK に差し替え**て
     スタック全体の CV を測る(本命:材料の質向上)。
  2. UK の **per-point クリギング分散** σ²(x) を信頼度ゲート/スタック特徴として供給(PFの seed_std と同様の役割)。
  3. nugget 感度(残差短lagの dip → ナゲット過大の疑い)を 1〜2 水準だけ振る。

---

## 本番実装(exp004 の正式後継)

[`exp021_offset_uk.py`](exp021_offset_uk.py) = **exp004 を UK に置換した自己完結スクリプト**
(`--mode cv/submit`、Kaggleパス対応、クリギング核を内蔵)。exp004 との差分は `form_f(X,Y)` の
推定 1箇所(IDW平面→UK)のみ。バリオグラムは `partA_variogram.json` があれば読込(再現)、無ければ
**train 点群から起動時 global fit**(Kaggle 自己完結)。

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp021/exp021_offset_uk.py --mode cv --procs 9        # 全773 honest CV
$PY EXP/exp021/exp021_offset_uk.py --mode submit --out submission.csv
```
検証済:CV pooled = **10.8638**(JSON)/ **10.8654**(起動時fit, Kaggle相当)。
submit = 14,151 行, sample_submission と id順・件数一致, NaN無し。

## 再現(検証スクリプト)

```bash
$PY EXP/exp021/eda_geometry.py                     # Part0 幾何EDA
$PY EXP/exp021/partA_variogram.py                  # Part A バリオグラム/異方性 → partA_variogram.json
$PY EXP/exp021/partA_plots.py                      # fig1-3 PNG
$PY EXP/exp021/partB_cv.py --model UK --procs 9    # {plane,OK,OKa,UK,UKa}, --mindist D で dedup
$PY EXP/exp021/partB_compare.py                    # paired 統計 + bootstrap
```

| file | 役割 |
|---|---|
| **[exp021_offset_uk.py](exp021_offset_uk.py)** | **本番: exp004 後継の UK 予測器(cv/submit, 自己完結)** |
| [geostat.py](geostat.py) | バリオグラム(exp/sph, 経験・方向別・fit)+ OK/UK クリギング + 幾何異方性。全 float64。 |
| [partA_variogram.py](partA_variogram.py) | 残差/生場バリオグラム・方向別異方性 → `partA_variogram.json` |
| [partB_cv.py](partB_cv.py) | exp004 機構据え置きで surface 推定器のみ差替の honest CV(並列・dedup対応) |
| [partB_compare.py](partB_compare.py) | paired per-well 比較 + well-level bootstrap |
| [eda_geometry.py](eda_geometry.py) | 坑井間隔・方位・残差サイズの EDA |
| cv_*.npz | 各 model の per-well 予測(paired 解析用; 再生成可) |
