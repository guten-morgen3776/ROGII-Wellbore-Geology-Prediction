# exp106 — 「近傍点群からの地層面推定」の誤差は何で生じるのか

> ユーザ依頼: offset-UK(exp021/029)は近傍他坑井の点群から地層面 `form_f(X,Y)` を推定する。
> その**地層面推定誤差**が本質的な誤差要因なら、それは何によって生じているのか?
>
> ★鍵となる観測: 6地層は**完全平行**(`std(TVT-(-Z+form_c))=0.01ft` が全6地層で一致)で `Z` は厳密。
> よって anchored 予測の誤差は **完全に地層面の形状推定誤差** に等しい(Z と地層別定数 b_c は相殺):
> `err(x) = [form_kriged(x)-form_kriged(a)] - [form_true(x)-form_true(a)]` = exp104 の `err_raw` そのもの。
> **学習坑井は formation 列(ANCC..BUDA)が eval ゾーンも完全既知** → 真の地層面 `form_true` が観測でき、
> kriged vs true を **直接突合**できる(EGFDL単独で pooled 10.41 ≒ exp104 rawuk blend 10.51)。

5主張を **独立スケプティック(再計算+交絡)で敵対検証**した結果、**当初の私の解釈(「~70%は irreducible nugget 床」「nugget→高周波scatter」)は誤りで訂正**された。
以下は**訂正後の検証済結論**(C4 confirmed / C1 refuted-as-label / C2,C3 partial / reconcile で機序を確定)。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp106/exp106_compute.py --procs 8   # exp106_point.npz, exp106_well.csv + クロスウェル半バリオグラム
$PY EXP/exp106/master_fig.py                 # fig_master_summary.png(訂正版), reconcile.png
```
`exp106_point.npz` 列: `err_geo`(anchored地層面誤差,符号付), `dist_nn`(最近傍データ点距離), `krige_var/krige_sd`(UK分散),
`roughness`(真の地層面の局所2階差分std), `h, eucl, md_from_ps`。EGFDL代表(全地層平行)。

---

## 結論(先に)— 地層面推定誤差の正体

**地層面推定誤差 = 滑らかな「面のレジストレーション(位置合わせ)誤差」。** kriged 面は真の面から **滑らかにズレ**ており、
そのズレは **PS アンカーで~0(校正点)→ アンカーから離れるほど開く**。高周波ノイズでも局所の地層の凸凹でもない。

3つの事実で構成される:

1. **マスター軸は「PS アンカーからの距離(eucl)」** = 誤差の大きさを決める支配軸。
   eucl<100ft で **RMS 0.77ft** → eucl 2000–4000ft で 11.1ft → >4000ft で **14.35ft**。アンカーで校正されるが、面のズレは
   アンカーでしか0でなく、坑井が伸びるほど開く(+ 相関レンジ~2860ft 超の外挿で増幅)。

2. **誤差は坑井に沿って『滑らか』**(高周波 nugget ではない): 隣接点間 `|Δerr|=0.06 ft/ft`(白色nuggetなら~11ft)。
   各坑井の誤差は滑らかにドリフトする = **per-well の(ほぼ一定の)レベルオフセット**。

3. **そのオフセットの大きさを決めるのは『クロスウェル不一致』= offset井と target井が乗る面のズレ**。
   per-well mean(err) の RMS = **8.12ft ≒ variogram √c0(nugget)=7.85ft**。近接異坑井は地層面が食い違い、
   その典型 σ は **robust で ~6–8ft**(mean推定の~15ft は少数の悪ペアによるテール過大=訂正)。これは小断層・コンパートメント・
   地層ピックの解釈差等に由来する**実在の地質/データ不一致**で、**offset井から target井固有のズレは原理的に復元不能(irreducible)**。

つまり: **「近傍井が定義する面」が「target井の真の面」から ~6–8ft ズレており(=irreducible なクロスウェル不一致)、
そのズレを PS で0に合わせるため、坑井が PS から遠ざかるほどズレが開いて誤差になる。** 局所の地層の粗さは無関係。

---

## 各論(検証結果つき)

### ① マスター軸 = PSアンカー距離(C1 は「nugget床」解釈が REFUTED → 距離が真因)
- 当初「dist_nn<50ft でも RMS 8.68ft = irreducible nugget 床(70%)」と述べたが**誤り**。
  `dist_nn`(最近傍データ距離)と `eucl`(アンカー距離)は **直交(corr 0.04)**。dist_nn<50 の集合は **アンカーから中央2032ft も離れている**。
- **データにもアンカーにも近い**点(dist_nn<50 **かつ** eucl<200)では RMS=**1.42ft**(eucl<500 で 2.41ft)。
  「近傍井の真上でも8.7ft外す」は不成立。8.7ft は **アンカー距離(eucl)が dist_nn<50 帯に紛れ込んだ交絡**。
- 真の支配軸は **eucl**(|err| corr: eucl 0.34 > dist_nn 0.20 > h 0.17)。

### ② 誤差は滑らか・nugget は level offset として現れる(reconcile で確定)
- 150ft 低域通過で **err_geo の 99.7% が滑らか成分**、高周波成分 RMS=0.21ft(ほぼ0)。隣接差 0.06ft/ft。
- per-well mean(err) RMS=8.12ft ≒ √c0=7.85、within-well(自坑平均まわり)RMS=6.14ft。
- **level/drift/scatter(pooled MSE)**: err_geo=**0.639/0.204/0.157**、exp105 err_fin=0.655/0.169/0.176 で一致。
  → exp105「level offset 支配」と exp106「nugget」は**矛盾しない**: **nugget は high-freq scatter でなく per-well レベルオフセットになる**
  (アンカー固定で空間相関したクロスウェル偏りが定数オフセット化)。exp105 の "scatter" は**低周波の非線形蛇行**であって高周波ノイズではない。

### ③ クロスウェル不一致(C2 partial: 機序◎・magnitude は ~2倍過大だった)
- 近接異坑井の地層面差は実在し**ゼロ距離で消えない**(nugget は本物)。だが当初の RMS~15ft / σ~10ft は
  **少数の悪ペアにテール過大**(<75ft 帯は57ペアのみ・上位3ペアで variance の55–59%)。典型(中央)は ~3ft、
  **robust(Cressie-Hawkins)RMS~7.7ft / σ~6ft**、**fit nugget √c0=7.85ft も robust 側に一致**。→ irreducible なズレは ~6–8ft(σ)。

### ④ 局所粗さは無効・クリギングσは平均◎テール過信(C4 confirmed / C3 partial)
- **局所の地層面の粗さは誤差を説明しない**: `Spearman(|err|, roughness)=+0.011`(全スライス・距離制御後も null)。
  地層面はそもそも滑らか(中央 roughness 0.01ft, 99%が<0.02ft)。**誤差は地層の凸凹でなく面全体のズレ**。極端テール(>q0.9999)に微小な断層様信号(RMSE21ft)はあるが SSE の~1%。
- **クリギング分散は平均は校正済**(mean krige_sd 10.18 ≒ 実 10.41, 単調)。だが (a) **テールで過信**(σ>12ft 帯で実 ~1.5倍)、
  (b) **per-well では校正悪い**(act/pred 中央0.66=多くの井は予測より小, pooled一致は重テール少数が支える)、
  (c) krige_sd は **dist_nn と 93% 共線**(=実質「内挿距離の単調変換」)。

---

## 敵対検証で訂正した点(intellectual honesty)
| 当初(私の interim 主張) | 検証 | 訂正後 |
|---|---|---|
| ~70%は irreducible nugget床(近傍井真上でも8.7ft) | **C1 REFUTED(label)** | dist_nn⊥eucl の交絡。データ＆アンカー近傍なら1.4ft。真因は**アンカー距離(eucl)** |
| nugget → 高周波 scatter | **reconcile REFUTED** | 誤差は99.7%滑らか。nuggetは**per-well レベルオフセット**として現れる |
| クロスウェル不一致 σ~10ft / RMS15ft | **C2 PARTIAL** | テール過大。robust σ~6–8ft(√c0 7.85 と一致) |
| クリギングσ 完全校正 | **C3 PARTIAL** | 平均◎だがテール過信・per-well 校正悪・dist_nn と共線 |
| 局所粗さは無効 | **C4 CONFIRMED** | 頑健(Sp0.011, 距離制御後も null) |

## 含意(地質的な結論)
- **本質的な誤差は「近傍井が定義する地層面が、target井の真の面から ~6–8ft 滑らかにズレている」こと**(=クロスウェル不一致, irreducible)。
  これは [[exp101-gr-pos-is-tvt-relabeled]]/[[exp073-gr-match-ceiling]] の level-registration floor、exp105 の level offset 支配と**同一現象**。
- このズレは **offset井からは原理的に消せない**(近傍井自身が ~6–8ft 食い違うので、target固有のズレは未知)。kriging はそれを**正直に**
  σ~10ft と申告している(平均的には)。**改善余地は「面推定」側でなく、ズレが開く前の浅部(アンカー近傍)を信頼し遠方を縮約する damp 設計**(現行は正当)、
  あるいは **target井自身の追加情報(GR等で面のレベルを補正)**——だが GR→TVT level 復元は exp073/090/101 で原理的に頭打ち。
- **「外挿が悪い」は本質でなく**、本質は「アンカーから離れるほど irreducible なクロスウェル面ズレが開く」こと。exp104/105 の
  (誤差≈0@PS→距離で成長 / level offset 支配 / max_absdrift_pred=最良予測子)を地質レベルで裏付ける。

## 一行サマリ
地層面推定誤差 = **滑らかな面レジストレーション誤差**: 近傍井が定義する面は target井の真の面から **~6–8ft(irreducible なクロスウェル不一致)ズレ**ており、
それを PS で0に合わせるため **アンカーから離れるほどズレが開く**(0.8ft→14ft)。高周波ノイズでも局所の地層の粗さでもなく、kriging はこの不確実性を正直に σ~10ft と申告している。
(当初の「irreducible nugget床70%」「nugget=高周波scatter」は敵対検証で訂正: nugget は **per-well レベルオフセット**として現れ、支配軸は **アンカー距離**。)
