# exp028 — 著しく悪い井の根本原因「細分化」(rawUK が外す理由)

> 依頼:exp021(offset-UK)の**著しく悪い井**の誤差をもう一度分析し、原因を細分化する。
> 前提の転換(exp024 LB=12.329 で確定):後処理 damp 調整は **dead end**。本質の敵は **UK面(rawUK)自体が外すこと**。
> 結論は **7エージェント検証(dip補正の転移性 / overshoot機序 / GR地質 / LB外挿接続 / 敵対×2 / 統合)** で確定。

実装:[`exp028_decompose.py`](exp028_decompose.py)(rawUK誤差を level/dip/curvature 分解+細分類)、
[`exp028_plot.py`](exp028_plot.py)(誤差 err(s) 可視化 → [fig1_rawuk_dip.png](fig1_rawuk_dip.png))。
データ:`exp028_decompose.{pkl,csv}`(773井)、`forensics2/<wid>.npz`(worst30 rawUK)。

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp028/exp028_decompose.py --topn 30 --procs 9
$PY EXP/exp028/exp028_plot.py
```

---

## 結論(先に・3行)

1. **根本原因は1点に収束:UK の1次トレンド面が外挿で dip(地層傾斜)を過外挿(overshoot)する。**
   bad井(rawUK rmse>12)142本の **73% が dip 支配・overshoot が bad-SSE の 72.7%**。trend項が面の dip を支配
   (|dip_trend|0.034 vs |dip_resid|0.0024=**13.8×**)し、外挿距離に比例して dip を膨らませる
   (overshoot_excess:interior +0.39ft → 最外挿 **+3.46ft**)。−Z は厳密相殺なので誤差は dip ズレのみ。
2. **この dip 誤差は leak-free には検出も補正も不可能(=実質 irreducible)。**
   既知ゾーン(ビルド区間)の dip と eval(横坑)の dip は軌跡が ~200× 変わり無相関
   (corr(err_dip_known, err_dip_eval)=**−0.065**)。既知dip外挿補正(D1)は honest holdout で **全fold λ=0(無補正)が最適**=救えない([[rogii-exp022-anchor]] と完全整合)。GR/typewell の地質類似も**距離の副産物で増分価値ゼロ**。
3. **LBで残る唯一の本質方向=「外挿でこそ UK を信じない」**(damping強化 / トレンド外挿の減衰)。
   LB の test は外挿寄り([[rogii-exp010-edge-extrap]])で、そこでは UK が flat に **41-43% 負け(コイン)**、overshoot が
   暴れる → exp024 の de-damp(interior過適合)が LB を悪化させたのは必然。**逆向き(外挿選択的に persistence 寄せ)**が筋。

---

## 0. なぜ rawUK を見るか(前提転換)

exp024 を提出 → **CV 9.875(−0.99)なのに LB 12.329(exp021 12.197 から +0.13 改悪)**(cv_lb_scores.md 記録)。
damp を弱める=CVに効くが**train特定分布への過適合で LB 非転移**=dead end。よって本 exp は後処理でなく
**UK面そのもの(rawUK, damp/blend前)の eval 誤差**を解剖する。rawUK 全773 pooled=11.031、rawUK が悪い井=**142**。

理論(exp027, −Z厳密相殺):`err(s)=[TVT(s)−anchor]−[rawUK(s)−anchor]`, s=MD−MD_anchor。
誤差 = 真の地層 dip × 距離 − 予測 dip × 距離。アンカーで err=0、横坑で **dip ズレが積分して発散**。

## 1. rawUK 誤差の分解(全773, fig1)

| 成分 | bad井での支配度 |
|---|---|
| **dip(線形, lin_r2>0.6)** | **103/142**(支配) |
| curvature/wander(非線形) | 21/142(frac_curv 中央 0.06) |
| level(段差) | 軽微 / 断層は皆無 |

方向:**overshoot 104 / undershoot 38**(予測 dip が真より急)。`std(pred_dip)/std(true_dip)=1.168`
(UK が dip 分散を 17% 過注入)、bad-overshoot 中央 `|pred_dip|/|true_dip|=1.9〜3.4`(dip が2〜3倍)。

## 2. 検証済みの失敗 taxonomy(★一次分類を修正)

> ⚠ **一次分類の訂正**:exp028 初版は「DIP_DETECTABLE(既知ゾーンで検出可能)47井 / DIP_EXTRAP 57井」を分けたが、
> **この区別は統計的に無効**だった。分類条件 `dip_sign_match`(既知dip誤差と eval dip誤差の符号一致)は
> 無条件では **52.8%≒偶然(0.5)**、両群の |err_dip_known| は 0.011 で同等。`classify()` が符号一致を要件にしたための
> **循環ラベリング**で、「検出可能」は錯覚。実体は下の単一モード。

| モード | bad井 / SSEシェア | 根本原因 | 可約性(CV) | **LB転移** |
|---|---|---|---|---|
| **DIP_OVERSHOOT_EXTRAP**(最大の敵) | ~104井 / **72.7%** | UK=GLS 1次トレンド面+残差krig。trend項が面 dip を支配(13.8×)し、**外挿で線形に伸び続け dip を過外挿**。span長い横坑で増幅 | 見かけ可約(de-damp CV−0.99)だが **interior過適合** | **NO**(exp024 de-damp が LB +0.13 改悪。LB=外挿でUKはflatに41-43%負け、persistence寄せが正) |
| **NEIGHBOR_DISAGREE** | 17井 / 10.9% | K近傍が別 dip を示し krig が矛盾構造を平均 | `nb_dip_std` で検出可(AUC0.92) | 弱い。GR追加は劣化、結局「近傍不信→damp」 |
| **WANDER/STEP** | 21井 / 9.2% | 坑井固有 random-walk(corr≈0, [[rogii-exp022-anchor]]) | NO(構造なし) | N/A(persistence単点が既に最適) |

## 3. 否定された「救済策」(重要な negative result)

- **❌ leak-free dip 補正(既知ゾーンの傾きを eval に外挿)**:rawUK 11.031→**53.07(+42ft 破滅)**。
  honest typewell-group holdout で **全fold が λ=0(無補正)を選択**(delta +0.000)、外挿strata でも全悪化。
  理由:`|true_dip_known| 0.40(ビルド急) vs |true_dip_eval| 0.0024(横坑平坦)`=軌跡が ~200× 変わり、
  既知 dip は eval dip と直交(corr −0.001)。**検出可能 ≠ 補正可能。係数情報が既知ゾーンに存在しない。**
- **❌ GR/typewell による近傍選択(地質類似)**:bad vs good の近傍GR類似差は非有意(delta−0.107, p0.066)、
  **距離で層別すると消失**(GR非類似は「遠い近傍はGRも違う」の副産物)。検出器に GR を足すと **AUC低下**(増分負)。
  typewell も良悪で平坦(rho−0.019)。[[rogii-exp026-typewell-tessellation]] と整合=掘る価値なし。
- **❌ Ordinary Kriging(トレンド完全除去)**:worst30 で pooled 86.6(UK 32.7)=平均回帰で傾斜層を外し更に悪化。
  トレンドの**完全除去**は誤り(overshoot もむしろ悪化)。

## 4. LB で残りうる本質方向(honest)

外挿でこそ UK のトレンド外挿を抑える、が唯一 CV過適合と独立な線:
1. **外挿幾何ゲートでの damping 強化**(exp024 の**逆向き**):leak-free 幾何 `cloud_min_dist / onesided_R / bbox_out`
   (badness予測 AUC 0.32-0.34 ≫ 既知dip誤差 0.15)で、**interior は現状維持し外挿点でのみ persistence 寄せを強める**。
   per-point 実測で far の damp 利得は **ほぼ無料(+0.04)**、near は高コスト(+1.15)→外挿選択が肝。
   ⚠ **CV では interior多数派ゆえ悪化して見える**→採否は CV でなく **外挿strata / 実LB** で判定。
2. **トレンド外挿そのものの減衰**(rawUK面の作り直し):trend の次数を下げる/trend係数に ridge/
   **外挿距離で trend を減衰**。OK(完全除去)は×だが中間策は未検証で、**唯一「UK面自体の過外挿」を直す候補**。
- 利得上限は控えめ:外挿点は真値もほぼ persistence(true_dip_eval 中央 0.0024)で、これは「UKを信じない判断の精緻化」。
  根本(eval dip を近傍構造から正しく推定)は別データ/別予測器が要る(per-well oracle 上限 5.05 は既知情報だけでは到達不能)。

## 5. 検証した仮説「外挿になる井は近傍K本を増やして内挿化すれば?」(`exp028_ksweep.py`)

ユーザ提案。全773 honest CV で K∈{3,5,8,12,20} をスイープ(K は leak-free)。**部分的に正しい**:

| | rawUK全体 | rawUK内挿 | **rawUK外挿** | final全体 | final外挿 |
|---|---|---|---|---|---|
| K=3(現状) | 11.031 | 8.717 | 16.660 | 10.864 | 13.140 |
| **K=5** | **10.563** | 8.700 | **15.349** | **10.702** | **12.206** |
| K=8 | 10.816 | 8.589 | 15.729 | 10.769 | 12.595 |
| K=20 | 10.958 | 9.259 | 14.921 | 11.118 | 12.586 |

- **(A) 内挿化は起きる**: 外挿95井の bbox_out 平均 0.69(K=3)→0.07(K=20)。但し **onesided(片側性)は 0.67→0.43 と残る**
  =帯の縁の井は反対側に井が無く点群は populated 側に伸びるだけ([[rogii-exp010-edge-extrap]] の限界が実在)。
- **(B) 面(rawUK)は K=5 で確実に改善** −0.47、**外挿strata で単調改善**(16.66→14.92)=**仮説どおり外挿で効く**。
  ★rawUK の typewell-group holdout は **両fold が独立に K=5 を選び OOS Δ=−0.35/−0.58**=面の改善は**転移する**(過適合でない)。
  改善216/悪化155井、利得 top5集中67%(nodamp の top3=99.5% より健全)。
- **(C) ただしスイートスポット K≈5**: K=8以降は遠い井が**内挿井を薄めて悪化**(rawUK内挿 8.72→9.26)。「多いほど良い」ではない。
- **(D) 提出値(final)への寄与は小さい**: final の typewell-group holdout OOS Δ=**−0.03〜−0.14**(fold で K=5/8 と割れる)。
  理由=**既存 damping が外挿の悪い面を既にアンカーで覆っている**ため、面を良くしても提出スコアへの寄与が薄まる。
- **(E) K=5 でも damping は必要**: 外挿strata で K=5 でも rawUK(15.35)≫damped final(12.21)→ K=5+de-damp は救われない
  (exp024 と同じ轍)。K=5 は **damping を保ったまま**使うのが正。

**評価**: ユーザ仮説は**面の質としては正しく、exp024 系(後処理trust再重み)と違い「外挿で UK 面自体を良くする」本筋の方向**。
robust(OOS転移確認)だが、damping が利得を覆うため**提出 final への正味は控えめ(OOS −0.03〜−0.14)**。
**K=5(damping維持)は低リスクな LB 提出候補**(面改善は転移確認済・外挿域狙い・exp024 と異なる種類の変更)。
ただし CV≫LB ゆえ確定は実LB 1本。adaptive-K(外挿井のみ増)は global K=5 に劣後(中程度外挿井を取りこぼす)。

## 6. 検証した施策「トレンド外挿の距離減衰 × K=5」(`exp028_trenddecay.py`) — 【否定】

ユーザ提案。UK を `const + slope(トレンド傾斜) + resid` に分解(共分散GLS形, plain UK を **max|Δ|=6e-7 で厳密再現**)し、
**アンカーからのトレンド変化 `slope(x)−slope(anchor)` を外挿距離で減衰**:`form_f=const+γ(d)·(slope−slope_a)+resid`。
※当初 slope 絶対を減衰し外挿で爆発 → `p=anchor+(form_f−form_f[aidx])` で `−slope(anchor)` が相殺されない偽オフセットが原因。
**アンカー相対**に修正済(これで gmin=1 が plain を厳密再現)。K=5 と併用。25 バリアントを全773 honest CV:

| variant | rawuk全体 | final全体 | **rawuk外挿** | final外挿 |
|---|---|---|---|---|
| **k5_plain(無改変)** | **10.563** | **10.702** | **15.349** | **12.206** |
| k5_bbox g0.5 D4000(最緩減衰) | 11.118 | 10.806 | 18.290 | 12.781 |
| k5_constshrink 0.9(dip一律0.9倍) | 14.819 | 12.663 | 17.921 | 12.771 |
| (clamp系・強減衰は更に悪化, top14外) | … | … | … | … |

- **全 25 バリアント(指数距離減衰 nn/bbox×gmin×D / 定数dip縮小 0.6-0.9 / 既知レンジclamp 1-2×)が plain より悪化**。
  **狙った外挿strata でも悪化**(15.35→18.29+)。**honest typewell-group holdout は両fold とも `k5_plain`(無改変)を選択、Δ=+0.000**。
- **なぜ効かないか(深い理由)**: exp028 の overshoot は **|pred_dip|/|true_dip|~1.1-1.9 の控えめな過急**で、dip は**方向はほぼ正しい(corr0.76)・大半は実在**(外挿でも井は実際に dip する)。トレンドを抑えると**小さな過急を直すために大きな正しい dip を捨てる**=正味損。
  exp028 §3 の「OK(トレンド完全除去)も悪化」と同根=トレンドは過外挿でも**抑えるより残す方が情報が多い**。
  加えて dip を縮めると**既知ゾーン適合が悪化→knerr 上昇→damping 暴発**([[rogii-exp027-error-trend]])の二次被害も。
- **K=5 との対比が教訓**: K=5 は**トレンドの推定を正確化**(データ増・ノイズ減)して dip を**保つ**から効いた(−0.47, holdout頑健)。
  トレンド減衰は dip を**捨てる**から効かない。**「推定を良くする」○ / 「信号を抑える」✗。**

**結論**: トレンド外挿の距離減衰/縮小/クランプは **dead end**。overshoot は面トレンド操作では救えない(信じる方向=exp024 de-damp も, 信じない方向=本減衰も両方✗)。
**面側で残る本筋は K=5(全トレンド+damping 維持)**。overshoot 自体は別データ/別予測器なしには既約。

## 生成物

| file | 役割 |
|---|---|
| `exp028_decompose.py` | rawUK誤差の level/dip/curvature分解+細分類(※DIP_DETECTABLE/EXTRAPの分割は§2で無効と訂正) |
| `exp028_plot.py` / `fig1_rawuk_dip.png` | worst井の err(s):既知(青)/eval(赤)の dip 発散 |
| `exp028_decompose.{pkl,csv}` | per-well 分解量(err_dip, err_dip_known, dir, nb_dip_std, 幾何, primary 等) |
| `forensics2/<wid>.npz` | worst30 rawUK の全配列(6地層面・近傍ID・近傍dip) |
| `exp028_ksweep.py` | §5 近傍K数スイープ(被覆/strata別pooled/適応K/holdout) |
| `exp028_ksweep_perwell.{pkl,csv}` / `exp028_ksweep_points.pkl` | per-well per-K の rmse / 点予測(holdout用) |
| `exp028_trenddecay.py` / `exp028_trenddecay_res.pkl` | §6 トレンド外挿減衰(分解+25変種sweep+holdout)。全否定 |

## 一行サマリ

著しく悪い井=**外挿で UK の1次トレンド面が地層 dip を過外挿(overshoot)**。これは坑井自身の既知データからは
**予測も補正も不可能**(既知dip⊥eval dip)で、GR/typewell でも説明できない。後処理 damp 緩和(exp024)は CV を
良くするが LB を悪化させる罠。**LBで残る筋は「外挿でこそ persistence 寄せを強める/トレンド外挿を減衰させる」**一本。
