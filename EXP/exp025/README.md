# exp025 — 地層残差の相互相関調査(universal **co-kriging** 導入の事前検証)

> 依頼:exp021 の Universal Kriging を **universal co-kriging**(変数間の相互相関も使う
> クリギング)に置き換える施策を検討するにあたり、まず **「各地層からトレンドを引いた後に残る
> 残差(凸凹)が、地層どうしで連動するか」** を実測で調査する。
>
> 調査対象スクリプト: [`../exp021/exp021_offset_uk.py`](../exp021/exp021_offset_uk.py)
> 本調査の実装: [`exp025_resid_xcorr.py`](exp025_resid_xcorr.py)(全773井から代表標本でEDA)

---

## 結論(先に)— **co-kriging は separate UK(exp021)を上回れない。導入非推奨。**

co-kriging が separate kriging(=exp021 の地層別 UK)を**上回り得るのは次のいずれかが成り立つときだけ**:
**(A) heterotopy**(ある地層が、別の地層が観測されていない地点で観測されている)か、
**(B) non-intrinsic correlation**(相互相関係数 ρ_fg(h) が lag h で自己相関と**違う形で**変化する)。
► 定理(Wackernagel; Goovaerts §6):**full isotopy かつ intrinsic correlation のとき
co-kriging は separate kriging と厳密に一致**(利得ゼロ)。本調査は (A)(B) を直接実測した:

| 調査軸 | 実測値(標本220井, seed違いでも安定) | co-kriging への含意 |
|---|---|---|
| **(A) 等方性** 6地層が同一地点で観測か | **98.98% が full isotopy**(差別的欠測は ANCC のみ ~0.9%) | heterotopy 利得の経路 **ほぼ閉**  |
| 坑井内の地層パラレル性 | 地層間差分の坑井内 std = **0.004 ft**(リリーフ35ftに対し)/ 生面の坑井内相関 = **1.00000** | 坑井内では6地層は**同一形状**=残差相互相関は自明に1.0 |
| **残差 相互相関**(cloud, 平面除去後) | pooled off-diag 平均 **0.980**(範囲 0.96–0.999)/ per-cloud 中央値 **1.000** | 6地層の凸凹は**ほぼ同一**=借りられる差分が無い |
| **(B) intrinsic test** ρ_fg(h) の lag 依存 | lag 32–3478ft で ρ=**0.945–0.984**(spread **0.039**) | lag でほぼ不変 = **intrinsic**(non-intrinsic 利得の経路も閉) |
| **form-specific 残差分散割合** | **1.4%**(per-cloud 中央値 0.0%、shared 98.6%) | co-kriging が上乗せし得る情報の**上限が 1.4%** |
| form-specific 成分の構造 | nugget/sill=**0.06**だが、短lag(坑井内)で γ≈0 → 構造は**坑井をまたぐ地層厚の段差のみ** | その段差は exp021 が**アンカーで既に除去**済(後述) |

→ **(A) も (B) も成立せず、かつ exploitable な form 固有分は全体の 1.4%。** co-kriging の前提
(地層が**相補的**な情報を持つ)が本データでは崩れている — 6地層は**冗長**(同一形状)である。
**exp021 の地層別 UK を co-kriging に替えても CV は実質動かない。実装コストに見合わない。**

図: [`fig_resid_xcorr.png`](fig_resid_xcorr.png)

![fig](fig_resid_xcorr.png)

---

## なぜ「相関が高い」のに co-kriging が効かないのか(直感)

co-kriging が効くのは変数が **相関しつつ相補的**(片方が他方の知らない情報を持つ)なとき。
本データの6地層は **相関が高すぎる**(0.98、ほぼ同一)ため、ある地層を予測するのに別地層の残差を
足しても**新しい情報がゼロ**。さらに全地層が同一地点で観測(等方)されているので、自分自身の
データだけで既に同じ空間情報を全部使えている。これがまさに「等方+intrinsic で co-kriging≡
separate kriging」の定理が言う状況。**ユーザの仮説「地層ごとに相関がある→co-kriging で精緻化」は
正しいが、本データは "地層ごとに違う相関" ではなく "地層が同一" なので前提が当てはまらない。**

---

## 詳細

### Part 0 — topology と坑井内パラレル性([part0])
- **等方性**: 全点の 98.98% で6地層すべて finite。地層別 finite 率は ASTNU/ASTNL/EGFDU/BUDA=100%、
  EGFDL=99.9%、**ANCC のみ 99.1%**。差別的に欠ける地層は ANCC だけで ~0.9% → heterotopy はあっても微小。
- **坑井内パラレル性**: 任意の坑井内で `form_g - form_f` の std は中央値 **0.0036 ft**(95%点 0.0041ft)、
  生地層面どうしの坑井内 Pearson 相関は **1.00000**(最小も 1.00000)。
  → **1本の坑井の中では6地層は厳密な定数オフセットのパラレルコピー**(`form_g(X,Y)=form_f(X,Y)+b_fg`,
  `b_fg`=坑井内定数)。**地層間の差別的情報は "坑井をまたぐ地層厚 `b_fg` の地域変化" にしか宿らない。**

### Part 1 — cloud 残差の co-located 相互相関([part1])
exp021 と同一の K=3 近傍オフセット点群を組み、地層別に1次平面(`depth≈aX+bY+c`)を除去した残差
(=UK がクリギングする対象)の 6×6 相互相関:
- **pooled**: off-diag 平均 **0.980**、最小でも 0.963(ANCC↔EGFDL系)。隣接層ほど 0.99+。
- **per-cloud 中央値**: **1.000**(cloud 内では shared 形状が支配的で残差はほぼ恒等)。
- 残差 std(凸凹サイズ)は全地層 ~10.3–10.7 ft でほぼ等しい(=同じ形状を共有している裏付け)。

### Part 2 — cross-variogram / codispersion(intrinsic test)([part2])
codispersion ρ_fg(h)=γ_fg(h)/√(γ_ff(h)γ_gg(h)) を lag bin ごとに算出。
- off-diag 平均 ρ は lag **32ft→3478ft** で **0.945〜0.984**(spread わずか **0.039**)。
- 隣接層 (ANCC,ASTNU)≈0.99 一定、離れた層 (ASTNL,EGFDL)≈0.93–0.97 でやはり lag 不変。
- → **ρ_fg(h) が h にほぼ依らない = intrinsic correlation**。non-intrinsic な構造差が無いので
  co-kriging に固有の利得は出ない。

### Part 3 / 3b — 分散分解と form-specific の素性([part3], [part3b])
- 標準化残差を「点ごとの across-form 平均(shared 形状)」と「form-specific(残差)」に分解:
  **shared 98.6% / form-specific 1.4%**(per-cloud 中央値 0.0%)。
- form-specific 成分のバリオグラムは nugget/sill=0.06 と一見「構造あり」だが、**短 lag(<184ft=坑井内
  ペア)で γ≈0**、lag>250ft(坑井間)で立ち上がる。つまり form 固有分の正体は **坑井をまたぐ地層厚の
  段差**(坑井内では0、坑井間で定数差)であって、坑井内のうねりではない。

---

## Part 4 — 「6地層がほぼ同一」なのは地質か計測か(provenance)([exp025_provenance.py](exp025_provenance.py))

> 追問:この近似一致は地層自体の性質か、それとも計測/データ生成の方法によるものか。
> **答え:坑井内の厳密パラレル性は "データ生成のアーティファクト"、坑井間の厚み変化は "本物の地質"。**
> (4エージェント並列調査+2本の反証監査で確証, [provenance_result.json](provenance_result.json))

| テスト | 実測 | 結論 |
|---|---|---|
| **P1 provenance** 坑井内スペーシング = その坑井**自身の typewell** の Geology レイヤーケーキか | \|HW厚−typewell厚\| 中央値 **0.12 ft** / **96.1%が0.5ft以内**(597ペア)。残差は typewell の 0.5ft ラベル量子化(理論std0.204ft)で説明 | 6地層は **typewell のレイヤーケーキをワイヤに沿ってドレープした生成物** |
| **P2 rounding** 坑井内 (form_g−form_f) の変動 | range(max−min)=**全例で厳密に 0.01 ft**(>0.01は0%)/ std 中央値 0.0036ft=丸め床 / 構造R²≈0 | 坑井内に**実地質の差動はゼロ**(全変動は0.01ft格納丸め) |
| **affine** 坑井内で BUDA=a·ANCC+b | slope **a=1.0(max\|a−1\|=2e-5)** | 6面は**剛体平行移動した1枚**(自由度1) |
| **plausibility** 1マイル(中央6,085ft)横引き・深度9,400ftで実地質が示す厚み変化 | ~1–60 ft(中央~10ft)が物理的に妥当。観測0.004ftは **~250–10,000倍 小さい** | 独立2面が丸め精度で平行=地質的に不可能=モデル由来 |
| **P3 isopach**(坑井**間**) 地層厚の地域変化 | 区間厚 std **8–42 ft**(CV0.15–0.41)/ between/within比 ~1,800–11,000倍 / 空間 semivar 近接/遠方比 **0.01**(=強い空間相関, Moran's I≈0.8–1.0) | 坑井間は **本物の・空間的に滑らかな isopach 地質** |
| **区間の相互相関** | off-diag 平均 **−0.171**(最強 −0.861)/ TOTAL の CV は **0.055** と各区間(0.15–0.41)より遥かに小 | 隣接区間は**厚みをトレードオフ**(片方が厚くなると隣が薄く)=実差動堆積/圧密の符号。**単一ドレープの逆**(一様正相関ではない) |

**生成メカニズムの推定**:各坑井に割り当てた typewell(Geology列=0.5ft刻みの地層トップ)が5つの固定
オフセット `b_fg` を決め、1枚の構造サーフェスをワイヤに沿ってドレープ(坑井内で45–539ft動く・共有~2°傾斜)、
その1面に6つの固定オフセットを足して6列を生成→0.01ft丸め。坑井内が剛体パラレルなのはこの**1枚レイヤー
ケーキ構造**ゆえ。坑井間では構造面と選ばれる typewell が(X,Y)で変わるので厚みが地域変化する=本物の地質。

**反証監査で潰した対立仮説**:①坑井内残差の footprint 相関(r=0.30)→換算すると差動傾斜0.00016°で物理的にゼロ。
②typewell 重複([[rogii-typewell-dedup]] 54–57ユニーク)で坑井間相関が水増し→GR指紋でtwin>0.95を全除去した
623井でも Moran +0.38〜+0.62 で生存。③深度/圧密交絡→Z+XY を除去した残差でも I=+0.18〜+0.26。**いずれも生存せず。**

**co-kriging への含意(本exp結論の補強)**:坑井内の cross-covariance は **rank-1(相関1.0, a=1.0)** ⇒
6地層 co-kriging は数学的に退化(別々kriging+定数オフセットと同値, 近特異で数値不安定)。**使える多変量
構造は "坑井間の・相互に逆相関した区間厚フィールド"** の方にあり、そこを co-kriging/共シミュレーション
するなら "一様共スケール" でなく "厚みのトレードオフ(総厚ほぼ一定 CV0.055)" をモデル化すべき。

⚠️ 数値の出所注意:exp025 本体の **「form固有 1.4%」は cloud レベルの平面除去後・標準化残差**の割合で、
**坑井間の絶対厚み変動(8–42ft)とは別の量**。両立する(K=3クラウドの残差形状は共有構造が支配的なので
form固有が1.4%に圧縮されるが、絶対厚みの地域差自体は大きい)が、混同しないこと。

---

## Part 5 — 「shared-shape + isochore 分解」予測器の検証(ユーザ提案)— **【否定】採用しない**

> 提案(ユーザ):6面を独立にクリギングするより、**共通残差場 S(X,Y) を1本だけクリギング**し、
> **層ごとの薄い補正=層厚 isochore t_f を積み上げ**て `form_f = S + t_f` とする方が整合的では?
> 実装 [`exp025_shared_shape.py`](exp025_shared_shape.py)(exp021 の機構を完全据え置き・surface 推定だけ差替)、
> 精査 [`exp025_shared_eval.py`](exp025_shared_eval.py)、**独立再現+反証監査**([`my_indep_shared_planar.py`](my_indep_shared_planar.py),
> [`skeptic_harness.py`](skeptic_harness.py)/[`skeptic_analyze.py`](skeptic_analyze.py))。全773 honest CV。

**結論:アイデアは地質的に正しく実装も正しいが、exp021 を頑健に上回らない → 採用非推奨。** 一見の利得は
**①テコ(高レバレッジ井10本)由来 ②リーク依存** で、まともな検定ではゼロと区別できない。

### 一見の結果(pooled RMSE, harness は flat=15.9099 / A=10.8638 で検証済)
| 変種 | pooled | Δ vs A |
|---|---|---|
| A exp021 UK(6面独立・knerr加重) | 10.8638 | — |
| B shared のみ(S を1本クリギング・候補1本) | 10.8452 | −0.019 |
| C shared + 平滑 isochore(a=20000) | 10.8359 | −0.028 |
| C shared + **平面** isochore(a→∞, 最良) | 10.8322 | **−0.032** |

### 反証監査でこの −0.03 が崩れた(★重要・初見の肯定的読みを撤回)
1. **独立再現が −0.032 を再現せず**(from-scratch 実装で **−0.0199**=モード B と同値)。B→C の上乗せは
   isochore のマスク詳細に依存し**再現しない**。利得の大きさ自体が実装で不安定。
2. **テコ駆動**:pooled SE 削減の **110〜169% を上位10井**(eval点の1.35%)が供給。**top10 を除くと符号反転**
   (C−A=+0.023/平面, +0.003/a20000)→ 残り763井は正味マイナス。
3. **符号検定は無**:379勝/394敗(平面 p=0.61)、a20000 は 362勝/**411敗**、per-well 中央値は **+**(典型井はむしろ悪化)。
   初見で「0を跨がない」とした bootstrap は **per-well 平均という誤統計**(テコに支配)。**正しい pooled bootstrap は0を含む**
   (平面 [−0.084,+0.027], p(≥0)=0.13)。
4. **リーク依存**:exp021 の mindist=500 dedup(近接クローン除外)で C−A が **−0.032→+0.134 に反転**(a20000 は +0.011)。
   利得は**近接クローンを持つ414井に偏在**(C−A=−0.060)、クローン無し359井では消失(−0.004)。
   「同じ近傍を組み替えるだけ」は**リーク中立ではなく**、typewell重複([[rogii-typewell-dedup]])クローンの
   利用度に依存。CV≫LB の楽観([[rogii-exp010-edge-extrap]])がそのまま出た形。
5. **最良値の~60%(−0.019)は isochore でなく variogram 入替**(6 per-form vgm→1平均 vgm, モード B)で、
   isochore 増分(~−0.013)こそが脆い・リーク依存・テコ駆動の部分。

### なぜ効かないか(機序)
exp021 は既に「絶対オフセットをアンカー除去・98.6%共有形状を6面でほぼ同形に復元」しており、shared-shape 分解は
**より整合的な再パラメータ化だが本質的にほぼ等価**。独立クリギングが有害な交差/不整合を起こして*いない*ので、
整合性を強制しても予測は実質変わらない。差分は信号でなく**ノイズ/テコ**。ユーザの「整合性」直観は地質的に正しく、
分解はクリーンだが、**この機構・この相関regime(shape98.6%共有)では測れる利得が無い**。

→ **exp021 を据え置く。** 唯一の(弱い)観察はモード B の正則化(6vgm→1)だが、それも dedup で反転するため提出前に
リーク中立で再検証が必要。本線の伸び代は stack/cloud-plane([[rogii-exp019-stack]],[[rogii-exp006-cloud-plane-stack]])側。

---

## 機構面の決定打 — exp021 はそもそも「形状」しか使っておらず、「厚み段差」はアンカーで除去済

exp021 の予測は `TVT = -Z + form_f(X,Y) + b_f` で、実装は
[`exp021_offset_uk.py:306-308`](../exp021/exp021_offset_uk.py#L306-L308):

```python
form_all = krige_uk(...)          # 地層面を復元
base = -Ze + form_all
p = anchor + base - base[aidx]    # ← 絶対レベル base[aidx] を引いて PS アンカーに合わせる
```

`base - base[aidx]` で **form_f の絶対オフセット(=地層厚 b_f 由来の段差)は消去**され、残るのは
アンカー点まわりの **相対形状だけ**。さらに地層選択は knerr(既知ゾーン適合度)加重で行う。
- co-kriging が唯一足せるのは form-specific 成分(=厚み段差, 全体の1.4%)だが、
  **その厚み段差は exp021 では surface 推定器ではなくアンカーが担っている**。
- 一方、surface 推定器に求められる **相対形状は6地層で98.6%同一** → co-kriging は形状について
  新情報ゼロ。**「co-kriging が改善し得る所(厚み)はアンカー済 / アンカーが扱えない所(形状)は
  6地層同一で借りる意味なし」** という二重の意味で効かない。

---

## 推奨(次の一手)

1. **co-kriging は実装しない。** 等方+残差ほぼ同一+intrinsic+form固有分1.4% の4点から、
   separate UK(exp021)に対し統計的にも機構的にも利得がほぼゼロと確定。実装・検証コストに見合わない。
   ([[rogii-exp021-kriging]] の「OK不可・異方性有害」に続く第3の否定的構造知見)。
2. **もし "地層間の冗長性" を積極利用するなら、co-kriging ではなく「6地層の統合(data pooling)」。**
   6地層は同一形状なので、`b_fg` を揃えて重ねれば **同じ形状を ~6倍の点密度**で推定でき、クリギングの
   ナゲット/雑音を下げられる(これは相互相関ではなく単純な情報統合)。ただし exp021 は既に6地層を
   knerr 加重平均しており実質これに近い → 期待利得は小。**先に exp021 の knerr 加重を "6地層 pooled
   1サーフェス" に替える軽い A/B** で測るのが筋(co-kriging より遥かに安い)。
3. 本線は [[rogii-exp024-uk-variance]] の通り、UK 材料を cloud-plane/stack に差し替えて全体CVを測る方。

---

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp025/exp025_resid_xcorr.py                  # 標本220井で Part0-3b(~5s)
$PY EXP/exp025/exp025_resid_xcorr.py --n-target 400 --seed 1   # 標本拡大・別seedで安定性確認
$PY EXP/exp025/exp025_plots.py                        # fig_resid_xcorr.png
$PY EXP/exp025/exp025_provenance.py                   # Part4 provenance(地質か計測か, ~30s)
```

| file | 役割 |
|---|---|
| [exp025_resid_xcorr.py](exp025_resid_xcorr.py) | 残差相互相関調査本体(topology/相互相関/cross-variogram/分散分解, 自己完結) |
| [exp025_provenance.py](exp025_provenance.py) | Part4: 地層がほぼ同一なのは地質か計測か(typewellドレープ/丸め/坑井間isopach) |
| [exp025_shared_shape.py](exp025_shared_shape.py) | Part5: shared-shape+isochore 予測器(モードA/B/C/iso_exact, exp021機構据置・honest CV) |
| [exp025_shared_eval.py](exp025_shared_eval.py) | Part5: paired/bootstrap・外挿層別・isochore平滑度 sweep |
| [my_indep_shared_planar.py](my_indep_shared_planar.py) / [skeptic_harness.py](skeptic_harness.py) / [skeptic_analyze.py](skeptic_analyze.py) | Part5 反証監査: 独立再現 + リーク/テコ/有意性の崩し(−0.03を否定) |
| [exp025_plots.py](exp025_plots.py) | 4パネル図(相関heatmap / ρ_fg(h) / form-specificバリオグラム / 分散分解) |
| [xcorr_result.json](xcorr_result.json) | seed=0,220井の数値(seed=1,400井は `xcorr_result_seed1.json`) |
| [provenance_result.json](provenance_result.json) | Part4 の数値(P1/P2/P3) |
| fig_resid_xcorr.png | サマリ図 |

### 安定性(seed=0/220井 vs seed=1/400井)
| 指標 | seed0/220 | seed1/400 |
|---|---|---|
| pooled 残差相互相関 off-diag 平均 | 0.980 | 0.981 |
| intrinsic spread(ρ_fg(h) の lag 範囲) | 0.039 | 0.025 |
| form-specific 分散割合 | 1.4% | 1.3% |
| form-specific nugget/sill | 0.06 | 0.09 |

[part0]: exp025_resid_xcorr.py
[part1]: exp025_resid_xcorr.py
[part2]: exp025_resid_xcorr.py
[part3]: exp025_resid_xcorr.py
[part3b]: exp025_resid_xcorr.py
