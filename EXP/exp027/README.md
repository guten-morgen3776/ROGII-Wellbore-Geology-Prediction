# exp027 — exp021(offset-UK)の誤差トレンド診断

> 依頼:`EXP/exp021/exp021_offset_uk.py`(Universal Kriging 予測, 773 honest CV pooled=**10.86**)が
> **どういう時に予測誤差が大きくなるか**を、近傍坑井の情報・対象坑井自身の他データ・幾何/統計量を
> あらゆる角度から特徴化して定量分析する。

実装:
- [`exp027_collect.py`](exp027_collect.py) — exp021 の `predict_well` を**機構そのまま**に計装し、全773井で
  per-well 特徴(45列)と per-point 量(378万点)を収集。**計装の無害性を assert で担保**
  (pooled UK=10.8638 が cv_UK.npz と一致 / pooled flat=15.9099 が公式 checksum と一致)。
- [`exp027_analyze.py`](exp027_analyze.py) — 重テール分解 / per-well 相関 / 誤差予測モデル(typewell-group CV)/
  per-point トレンド / レジーム交差表 / 利用可能性 probe。出力 = `exp027_report.txt`・`fig1-3`・`*.csv`。

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp027/exp027_collect.py --procs 9     # ~30s, exp027_well.{pkl,csv} / exp027_point.npz
$PY EXP/exp027/exp027_analyze.py               # exp027_report.txt / fig*.png / *.csv
```

---

## 結論(先に・3行)

1. **誤差は『PSアンカーからの距離』で決まる。** per-point の平均|誤差| は近傍 MAE≈2.2ft → 遠方 ≈10.3ft へ
   **単調 ×4.6**(XY外挿距離・沿坑MD・|ΔZ| は本データの直線水平坑井では実質同一軸)。これが支配ドライバ。
2. **スコアは少数井の重テールで決まる。** 上位 **5% 井(39本)が pooled 二乗誤差の 41%**、上位20%で70%。
   worst 39井を除くと pooled は 10.86→**8.61**。中央井(RMSE中央値6.9)を磨いても効かない=**勝負はテール**。
3. **誤差は診断できるが、UK をアンカー側に倒す単純ゲートでは回収できない。** 遠方/大ドリフトの誤差は
   坑井固有 random-walk([[rogii-exp022-anchor]])が主因で、UK は**全距離帯で flat に勝ち続ける**(相対優位は
   近0.59→遠0.72に縮むだけ)。唯一 UK 特有の失敗を指すのは **knerr**(オフセット面が対象の既知ゾーンに合わない)
   だが、高knerr井を flat に置換すると**全閾値で悪化(+0.5〜+3.3ft)**。exp015/024/026 のゲート否定と整合。

---

## 1. 誤差の重テール分解(fig1)

| 誤差大の井 上位 | 本数 | pooled二乗誤差の占有 |
|---|---|---|
| 1% | 8 | **19.9%** |
| 5% | 39 | **40.8%** |
| 10% | 77 | 54.0% |
| 20% | 155 | 69.8% |

per-well RMSE: median **6.92** / mean 8.55 / p90 15.7 / p99 32.3 / max **58.6**。
→ pooled 10.86 は完全に**テール支配**。worst 39井除外で pooled=**8.61**。最適化の的は中央値でなく「崩れる井」。

## 2. per-well 誤差ドライバ(Spearman 相関, fig3 左)

3つの量で相関を分離:`rmse`(UK誤差)/ `rmse_flat`(固有難度=persistence)/ `excess=rmse−rmse_flat`(**UK特有の失敗**)。

| 特徴 | r(UK) | r(flat) | r(excess) | 解釈 |
|---|---|---|---|---|
| `drift_abs_max/mean` | +0.34/+0.32 | **+0.55/+0.60** | **−0.40/−0.48** | ドリフト大=本当に大きく動く井=**固有難度**。動くほど UK は flat に**強く勝つ**(excess負) |
| `knerr_best/wmean` | +0.27 | **≈0.00** | **+0.24** | ★オフセット面が**対象の既知ゾーンに合わない**=UK特有の崩れ。難度と直交(r_flat≈0) |
| `wgt_mean/min`,`damp` | −0.29/−0.27 | ≈0 | −0.24 | 既に内部で低信頼を down-weight 済(機構の作用) |
| `cloud_onesided_R`,`maxgap`,`bbox_out_frac` | +0.18〜+0.23 | +0.07〜+0.12 | +0.06〜+0.07 | 片側/外挿幾何は**絶対誤差**を上げるが UK 特有失敗は弱い(後述5) |
| `gr_eval_std` | +0.17 | +0.22 | −0.14 | 評価ゾーンで GR が暴れる=地質変化が多い難所(固有難度寄り) |

**要点:** 「誤差が大きい井」の多くは*固有に難しい*(drift/距離/GR変化)。そこでも UK は flat より良い。
**flat より悪化する**=`excess>0` を特異的に指すのは **knerr**(と弱く `known_resid_std`/`knerr_spread`)だけ。

## 3. 誤差予測モデル(HistGB, typewell-group CV)

log-RMSE を予測 → **OOF Spearman = 0.39 / R² = 0.16**。誤差は**中程度しか事前予測できない**
(=「崩れる井」を確実には先読みできない。過去のゲート系が伸びなかった事実と整合)。
permutation importance 上位:`drift_abs_max` > `gr_eval_std` > `wgt_min` > `cloud_min_dist` > `knerr_spread`。

## 4. per-point トレンド(全378万点・十分位, fig2)

| ドライバ | 最下位ビン MAE | 最上位ビン MAE | 倍率 |
|---|---|---|---|
| **dist_xy / md_from_ps**(PS距離, spearman=1.00で同一軸) | 2.24 | **10.29** | **×4.6** |
| `dz` (|Z−Z_anchor|) | 3.03 | 10.46 | ×3.5 |
| `drift` (|pred−anchor|) | 3.98 | 14.81 | ×3.7 |
| `form_spread`(6地層面の不一致) | 4.18 | 9.38 | ×2.2 |
| `wgt`(blend重み) | 12.58 | 4.50 | ×0.4(逆相関=機構が低信頼を縮約) |

### ◆ 核心:距離が伸びると UK の対 flat 優位は縮むが、勝ち続ける

| PS距離(中央ft) | RMSE_UK | RMSE_flat | UK/flat | 絶対利得 |
|---|---|---|---|---|
| 245 | 3.82 | 5.97 | 0.59 | +2.15 |
| 1224 | 8.73 | 13.62 | 0.61 | +4.89 |
| 2704 | 11.18 | 16.88 | 0.66 | +5.70 |
| 5561 | 14.41 | 19.86 | 0.72 | +5.45 |

- UK は**全距離帯で flat に勝つ**(比は常に<1)。相対優位は近0.59→遠0.72に縮むが、**絶対利得はむしろ増える**。
- 遠方で誤差が増えるのは手法のせいでなく、PS先の TVT が**坑井固有の random-walk**([[rogii-exp022-anchor]]:
  残差は坑井方向 corr≈0)で、その不確実性が距離とともに育つ**既約な床**。UK も flat も等しく被る。

## 5. レジーム — 片側外挿仮説([[rogii-exp010-edge-extrap]])を exp021 内で検証

per-well RMSE 中央値(片側性 × 最近傍距離):最良(等方・近)5.92 → 最悪(片側・遠)**9.37**(≈+3.5ft)。
近傍点群の bbox 外に出る割合別:内挿(0%)6.18 → 25–75%外 9.33。**幾何が悪いほど絶対誤差は増える**。

**ただし `excess`(UK−flat)は全セルで負**(片側・遠でも −2.8)。
→ exp010 の「外挿で利得消失」は exp021 では**緩和**:UK の GLS トレンドは IDW 平面より外挿に強く、
片側/外挿は**難度を上げるが UK 特有の失敗ではない**。LB の CV≫LB ギャップは主に「テスト井が support 縁の
固有難所に寄る」ことで、UK が flat に負けるからではない。

## 6. 利用可能性 probe — 診断信号は『使える』か(honest)

| 操作 | 結果 |
|---|---|
| (a) `knerr_best>thr` の井を UK→flat に置換(leak-free) | thr=6:+3.33 / 10:+1.94 / 15:+0.98 / 20:+0.52 ft **全て悪化** |
| (b) UK 全体を anchor へ大域 shrink `(1−s)UK+s·anchor` | s=0.1:+0.16 / 0.2:+0.42 / 0.3:+0.76 ft **全て悪化** |

→ knerr は `excess` と相関(r+0.24)するが、**高knerr井でも UK は平均で flat に勝つ**ため、anchor へ倒すと損。
**誤差は診断可だが、UK を縮める単純ゲートでは pooled を回収できない**。
過去の否定([[rogii-exp024-uk-variance]] σ²ゲート / [[rogii-exp015-pf-confidence]] / [[rogii-exp026-typewell-tessellation]])と一貫。

### worst 井のシグネチャ(誤差レジームの実例)

| wid | rmse | flat | knerr | drift_max | dist_max | onesided | bbox_out | レジーム |
|---|---|---|---|---|---|---|---|---|
| 1b1eba53 | 58.6 | 70.6 | **35** | 100(cap) | 4648 | 0.23 | 0 | 既知面misfit大+ドリフト暴走。flat より良いが絶対誤差巨大 |
| 86454a6f | 33.9 | **70.3** | 2.4 | 59 | 7944 | **0.93** | **0.76** | 純・長距離片側外挿。UK が flat を半減(70→34)も床が高い |
| 389ae58f | 51.0 | **49.8** | 37 | 17 | 6457 | **0.79** | 0.14 | ★UKが flat に**負け**る稀な型(高knerr+片側でオーバーシュート) |
| 43e16325 | 32.1 | 45.8 | 33 | 100(cap) | 3716 | **0.97** | **1.0** | 完全片側・全点 bbox 外。UK 助かるが残差大 |

対照(best):`knerr` 低・`onesided` 低・内挿(bbox_out=0)の井は RMSE≈1.1〜1.5。

---

## 7. テール(著しく悪い)井はなぜ大きくズレるか — 機序解剖(fig4, 7エージェント検証済)

`exp027_forensics.py` / `exp027_postproc.py` / `exp027_plot_wells.py`。worst24井の全配列を解剖し、
後処理バリアントを全773 honest でスイープ。結論は **7エージェント(holdout/信頼信号/リーク監査/per-well/敵対×2/統合)
で独立検証**(私の独立 holdout −1.01/−0.97 とも一致)。

### 理論(−Z は厳密相殺)
`pred = anchor + (Z_a−Z) + (form_f(s)−form_f(a))`、`true = anchor + (TVT(s)−anchor)` より
`err(s) = [g_true(s)−g_true(a)] − [form_f(s)−form_f(a)]`(g:=TVT+Z)。**Z は消え、誤差は
「オフセット面の空間勾配 vs 真の地層面勾配のズレ」のみ**。アンカー(s=0)で err=0、横坑で積分発散。
テールは「ビルド区間で真TVTが 25〜66ft 上昇 → 横坑プラトー」の再構成失敗で、**断層は主因でない(FAULT 0/24)**。

### ★最大の単独機序 = knerr 起因 damping による「正確なUKの破壊」(worst24 中 10/24)
exp021 後処理 `pred = damp·exp(−dist/L)·pred_cap + (1−…)·anchor`、`damp = clip(1−(knerr−3)/20, 0.2, 1)`。
**raw UK は真の上昇を正しく追えている**(corr 0.9+/RMSE 4〜16ft)のに、**高knerr → damp=0.2 が予測を
~82% アンカー(大きく外れている)へ引き戻し**、誤差を 25〜58ft に膨張させる(fig4 で赤=final が橙=anchor に張付き、
緑=rawUK は黒=true を追う)。典型: `a959858c` rawUK 4.2→final **53.8**、`1b1eba53` rawUK 11.2→final **58.6**。

### knerr は信頼信号として壊れている(V2)
「eval で UK と anchor のどちらが外れるか」を knerr は **AUC 0.548(≒コイン)** でしか当てられず、
damp の実利得との spearman = **−0.159(逆相関)**。実際 nodamp が**助ける**井ほど knerr は**高い**(13.2 vs 10.6)=
「高knerr→UK不信→anchor寄せ」という設計の前提が**真逆**。faults でも form 選択でもない(6地層面は差<0.1ft で完全冗長, exp025 裏付け)。

### テールの残り(damp 起因でない・救済困難)
| モード | worst24 | 中身 | 可約性 |
|---|---|---|---|
| UK_AND_ANCHOR_BOTH_WRONG | 6 | UK が**逆方向**に外挿(corr<0, rawuk>flat)、anchor も外れ。`389ae58f`(rawuk57>flat50) | NO(flat が最良) |
| OTHER | 7 | UK が大ドリフトを**過小評価**、かつ knerr低で damp≈1=damping無関係。`86454a6f`(knerr2.4)。`43e16325` は UK が2.1倍overshootし damping がむしろ改善する**反例** | damp系の対象外 |
| WANDER | 1 | 高周波スイング(std33/range122, fault無)。rawUK も flat も追えない | NO(原理限界) |

### 修正の honest 評価(leak-free, リーク監査通過)
全773 honest pooled(checksum flat=15.9099 一致): **final(damp下限0.2)=10.864 / nodamp(damp=1)=10.426(−0.44) /
floor0.8=9.864(−1.00) / 距離ゲート=9.749(−1.12)**。floor sweep は谷型で literal argmin=**0.74**(9.841)。

- ⚠ **nodamp(完全除去)は採るな**: 利得 −0.44 が **top3井に依存**(除去で −0.002 へ消滅)、bootstrap CI[−1.18,+0.27] が
  0 をまたぐ、低knerr 3/4 を悪化、**外挿で +0.54 へ反転**(bbox_out>0.5 で +2.8 / 片側で +2.6, [[rogii-exp010-edge-extrap]] と整合)。**転移リスク HIGH**。
- ✅ **推奨 = damp 下限を 0.2→~0.75 に引上げ**: typewell群 honest 2-fold で両半が独立に floor≈0.7 を選び OOS Δ
  **−1.12/−0.90**(私の独測 −1.01/−0.97 と一致), bootstrap CI[−1.58,−0.47] **厳密負**, knerr 両層で改善, top3除去後も −0.63 維持。
  1スカラのリスクは負うが nodamp の約2.3倍で**頑健**。**転移リスク MEDIUM**。
- 攻めるなら **knerr を捨て `cloud_min_dist` 距離ゲート**(遠い=外挿=UK不信)で grouped-CV **9.749**、物理的にも妥当・floor0.8 超え。
- per-well oracle damp 天井は ~8.5 だが、残差の大半は leak-free 特徴と |spearman|≤0.14 で **irreducible**。

> **⚠ exp024 との重複(重要・訂正)**: ここで触る「外側 blend 重み `wgt=damp·exp(-dist/L)`」は **[[rogii-exp024-uk-variance]] が
> 既に別角度(σ²検証の帰無対照)で発見した同一ノブ**である。exp024 の `const(w≈0.73)`=9.943 / `dist_only(L≈11000)`=9.893 /
> `cdist`=9.875 は、まさにこの `damp·blend` を定数/距離形へ**置換**するスキーム([exp024_schemes.py:204-235](../exp024/exp024_schemes.py#L204-L235))で、
> 高knerr の damp(=0.2)も 0.73 等へ底上げするため**テール救済を含む**。よって floor/距離ゲートと exp024 shrink は **同じノブの別変種で加算不可**(どれか1つを選ぶ)。
> exp027 が exp024 に**足したのは数値でなく機序**: ①なぜ効くか(高knerr damp が正確なUKをアンカーへ引き戻す)②knerr は信頼信号として壊れている
> ③typewell-group holdout での頑健性。**leak非依存の正直な利得は exp024 の分解どおり ~−0.5ft**(全773の−0.9〜−1.1は近接利用込み)。floor0.74/距離ゲートは exp024 best の微改良に留まる。

## 含意と次の一手

- **§6 と §7 は同一軸の両端で整合**: アンカー方向へ**さらに**倒すゲート(§6 の shrink/UK→flat)は全悪化。
  逆に、**現行 damp は既に過剰にアンカーへ倒しており、これを緩めると −1.0ft 回収できる**(§7)。最適は現行(0.2)より
  ずっと弱い damp(下限 ~0.75)。「単純ゲートで回収不可」は*距離 random-walk の床*の話で、*過剰減衰の是正*は別レバー。
- **最優先の次の一手(本命・低コスト・leak-free)**: exp021 の `damp` 下限を **0.2→0.75**(1行)あるいは
  **knerr→`cloud_min_dist` 距離ゲート**へ置換。**これは [[rogii-exp024-uk-variance]] の shrink と同一ノブ**なので
  加算でなく**最良変種を1つ選ぶ**(exp024 がまだ LB 未確認なら、機序が判明した今 floor0.75 か距離ゲートで確定提出する番)。
  stack [[rogii-exp019-stack]](9.50)は別レベルの予測器なので、この後処理は stack の*材料(offset-UK)側*に適用する形での上積みは可。
  **採否は typewell-group holdout + 実LB 1本で確定**
  ([[rogii-exp005-honest-cv]] CV≫LB 注意; floor は転移性ありと検証済だが LB 未確認)。
- 残るテール(UK逆方向/過小評価, 6+7/24)は damp 系では動かない=**UK 面そのもの**の改善か別予測器(KNN/PF [[rogii-exp018-three-way]])が必要。
- per-point `form_spread`(誤差と×2.2単調)を [[rogii-exp019-stack]] の GBDT 入力に供給する案は §4 のまま有効(要 honest CV)。

## 生成物

| file | 役割 |
|---|---|
| `exp027_collect.py` | exp021 計装 → per-well/per-point 診断(無害性 assert 付き) |
| `exp027_analyze.py` | 重テール/相関/予測モデル/トレンド/レジーム/probe(§1-6) |
| `exp027_forensics.py` | テール井の誤差分解+失敗モード自動分類, worst24 の npz dump(§7) |
| `exp027_postproc.py` | 後処理バリアント(nodamp/floor/距離)を全773 honest スイープ+components dump(§7) |
| `exp027_plot_wells.py` | worst井 per-well 図(後処理が rawUK をアンカーへ引戻す様子) |
| `exp027_well.{pkl,csv}` | per-well 45特徴 + RMSE + typewell group |
| `exp027_point.npz` | per-point: pred/true/anchor/dist/dz/wgt/drift/form_spread/gr(378万点) |
| `exp027_forensics.{pkl,csv}` / `forensics/<wid>.npz` | per-well 失敗モード / worst24 全配列(6地層面・g_true・近傍) |
| `exp027_postproc.{pkl,csv}` / `exp027_components.npz` | per-well バリアントRMSE / per-point(pcap,blend,anchor,knerr,true)=任意floor再構成用 |
| `exp027_report.txt` | 全数値ログ |
| `exp027_corr.csv` / `exp027_importance.csv` | 相関 / permutation importance |
| `fig1_heavytail.png` | per-well RMSE 分布 + 累積寄与 |
| `fig2_point_trends.png` | per-point ドライバ別 平均|誤差|(UK vs flat) |
| `fig3_drivers.png` | per-well 相関 + HistGB importance |
| `fig4_tail_wells.png` | worst12井: true / anchor / rawUK / final の沿坑比較(破壊の可視化) |
