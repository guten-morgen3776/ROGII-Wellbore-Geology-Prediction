# exp088 — CNN emission + 経路尤度(CRF)+ モメンタム遷移 への作り替え【Phase 0 実測 → 標準予測は NO-GO】

> ステータス: **Phase 0 決定論 kill-gate を honest 773 フルで実走済(2026-06-19)**。
> 結論: **標準予測(standalone)では NO-GO**(モメンタム最良 Δ−0.56ft < GO 基準 −1.0ft)。詳細は直下「実測結果」。
> ベース: [exp077](../exp077/README.md)(最小 CNN-SDF 特徴量ハーネス)。実装: [crf.py](crf.py) / [phase0_gate.py](phase0_gate.py)。

---

## ⚑ 実測結果(Phase 0 kill-gate, honest 773 フル, 2026-06-19)

CNN 学習なしの決定論で「emission=生 GR 差分場 + **速度拡張グリッド PF(モメンタム)** + **分布デコード**」を 773 フルで測定([phase0_gate.py](phase0_gate.py))。

| 手法 | pooled RMSE | Δ vs persistence | 備考 |
|---|---|---|---|
| **persistence**(SANITY) | **15.9099** | 0 | 公式 15.9099 と完全一致 = 集計健全 |
| oracle level+slope(線形天井) | 6.6972 | −9.21 | exp087 linfit 6.70 と一致 = **ハーネス検証 OK** |
| oracle level only(within 床) | 9.0354 | −6.87 | within 床 9.04 と一致 |
| **モメンタム PF・分布デコード**(β2,κ20) | **15.3464** | **−0.56** | **非oracle 最良。GR紐マッチ族で歴代最良**(exp078 は −0.10) |
| モメンタム PF・MAP デコード(最良) | 15.8988 | −0.01 | MAP は ≒persistence(soft の方が良い) |
| 線形軌道 自由探索 (level,slope) | 26.9894 | **+11.08** | **自由に動かすと壊滅**(exp083 と同型) |

**識別性 corr(decoded, true)**(>0.2 で GR が当てている):

| 手法 | level_corr | slope_corr |
|---|---|---|
| lin_free(自由探索) | +0.192 | +0.064 |
| モメンタム PF(β2,κ20) | **+0.432** | **+0.352** |
| モメンタム PF(β2,κ200=剛体等速) | **+0.478** | **+0.383** |

### 結論(honest)
1. **標準予測は NO-GO**。モメンタム最良 = **15.35(Δ−0.56ft)**で GO 基準(Δ≤−1.0 かつ level_corr>0.2)を満たさない。
   幾何 stack 8.258・単一 HGB 10.41・oracle 6.70 とは隔絶。**CNN 学習(Phase 1/2)に Kaggle 計算を投じる根拠なし**。
2. **だが「全くの空」ではない(新知見)**: **2 次=等速モメンタム + soft 分布デコード**は GR レジストレーション族で**歴代最良**(−0.56 > exp078 の −0.10)で、
   level/slope の **向き**に corr **+0.4 前後**の弱い実信号を取り出す(exp083 の自由 hard 探索 corr≈0.02 を上回る)。
   1 次連続性・hard Viterbi・DTW(exp078–086)が取りこぼしていた**「滑らかな運動で偽ピークを枝刈りして向きを積分する」効果は実在する**。
3. **ただし向きだけで大きさが出ない**: 復元 level/slope の**振幅は persistence へ強く回帰**(corr は高いが pooled がほぼ動かない)=
   絶対 level/slope の**大きさ**は GR から取れない([exp080](../exp080/README.md) の情報不在・memory [[gr-registration-standalone-ceiling]] と整合)。**自由探索は確信的に誤り +11ft 悪化**(exp083 再現)。
4. **価値の在り処 = Phase 3(幾何アンカー + 多様性)**: level/slope の**大きさは幾何**(exp070/075)から、
   モメンタム PF の posterior(向き corr0.4 + 信頼度=位置分散)を **stack の多様性特徴**として渡す。
   honest 期待値は低い(exp085: GR を幾何 level に blend すると weight 0)が、**soft posterior を blend でなく特徴として使う**角度は未検証。

→ 図: [fig_phase0_bars.png](fig_phase0_bars.png)(手法別 pooled)/ [fig_phase0_identifiability.png](fig_phase0_identifiability.png)(level/slope の decoded vs true 散布)。数値: [phase0_summary.json](phase0_summary.json)。

---

---

## 0. TL;DR(結論先出し)

**やること**: exp077 の SDF 回帰(各セルに符号付き距離を強制する masked-MSE)を**外し**、CNN を
「水平列 j ごとの **多峰 emission(= どの型井行 i に対応するか の対応スコア)**」生成器に作り替える。
型井行 i を状態とする **線形鎖 CRF の経路尤度 NLL** で学習し、遷移に**モメンタム(等速運動 = 速度拡張状態)**を入れる。
デコードは **forward-backward の周辺分布(= 分布デコード)** + Viterbi。

**ユーザ仮説(なぜ理屈上効くはず)**: 局所(1 列)の証拠は多峰でも、**滑らかな運動と矛盾するピークを経路レベルで枝刈り**し、
200ft 積分すれば整合経路が一意に絞れる。「正解経路の積分尤度 > 対立経路」。単発で決まらなくても積分すれば決まる。
これは SDF-MSE の「各セルに正解を強制」とは逆で、ユーザの問題意識(各セルでなく経路全体を当てる)と一致している。

**★最重要・前提リスク(必読)**: この方向は **exp078–086 で網羅的に棄却済の「standalone GR レジストレーション」族とほぼ同型**。
決定打([exp083](../exp083/README.md)/[exp084](../exp084/README.md)・memory [[gr-registration-standalone-ceiling]]):
**絶対 TVT level は GR から corr≈0 で識別不能**、経路に動く自由を与えるほど悪化、最良動作点 = ほぼ動かさない = persistence。
CRF / CNN / モメンタムは **最適化・学習の精緻化**であって、[exp080](../exp080/README.md) が突き止めた
「評価ゾーンはジオステアで坑井ほぼ水平 → 縦 GR profile が未サンプル」という**情報の不在**を覆せない。
→ 「より良い解き方」では壁を越えられないことが 4 重(点/形/値/微分)・8 exp で実測確証されている。

**★唯一の新規レバー**: **モメンタム = 等速運動 = MD 線形ランプ**。
[exp087](../exp087/README.md) が「評価ゾーン TVT ≈ MD の線形関数」(linfit 6.70 < within 床 9.04)を実測した。
1 次連続性(平坦選好 → persistence)では捕れない**直線 dip ドリフト**を、等速モデルなら **0 曲率コスト**で張れる。
exp078–086 はこの **2 次(等速)モデルだけは試していない**(1 次連続性・物理バンド・DTW slope 制限まで)。
**ただし**:速度(傾き)と level の**値**は GR からは選べない(exp083 corr≈0、傾きは更に困難)→ **幾何/近傍井から供給が必須**。

**→ 本計画のキモ = Phase 0 の決定論 kill-gate**。CNN 学習なしで「正解経路マージン / level 識別性 / 等速ランプが
GR だけで効くか」を **数時間・773 フル**で測る。GR-only で失敗が濃厚なら(prior 上ほぼ確実)、
**Phase 3 の幾何アンカー CRF**(level+slope = 幾何、GR = warp / 多様性)へ即ピボットする。
高リスクだが、(a) 新規の等速レンズ、(b) 分布デコードの多様性材料、(c) 失敗しても**安価に**確証できる、の 3 点で実施価値がある。

---

## 1. 背景:exp077 の現状と「なぜ床に張り付くか」

[exp077](../exp077/README.md) の最小骨格(パネル幾何は本計画でも**そのまま流用**):

| 量 | 値 | 意味 |
|---|---|---|
| 型井軸 T | 256 行 | PS-TVT 中心、0.5ft グリッド、±128 |
| 水平軸 H | 768 列 | history 64 + future(評価対象) 704、1 列 = `H_S=12`ft ブロック平均 |
| SDF | `clip((h_tvt[j]-t_tvt[i])/40, ±3)` | 符号付き距離。列 j のゼロ交差行 = 真 TVT |
| デコード | `argmin_i |SDF[i,j]|` + アンカー貪欲 Viterbi | |

**なぜ SDF-MSE は held-out で persistence 床(Δ+0.4)に張り付くのか**:
masked-MSE は**各セル (i,j) に単一の符号付き目標**を強制する。学習は場を**単峰・平滑**に潰す方が損失を下げやすく、
結果として[fig_heatmap_sdf.png](../exp077/fig_heatmap_sdf.png) の [1] にある**列ごとの多峰証拠(GR エイリアスの複数谷)を捨てる**。
held-out では場が滲み・飽和し、argmin が彷徨う([fig_argmin.png](../exp077/fig_argmin.png) 38ft)。
**= 積分に必要な多峰性を、損失設計の段階で破壊している。** これがユーザ提案の出発点と完全に一致する。

経路尤度(CRF)損失は **gold 経路が対立に勝てばよい**だけで、各セルを単一値に固定しない → emission は多峰のまま保たれ、
遷移(運動)モデルが 200ft かけて一意化する、という分業になる。**formulation としては正しい方向**。問題は §0 の情報不在(後述)。

---

## 2. 定式化(CRF / グリッド PF)

### 2.1 状態空間
- 各 future 列 `j ∈ {0..H_F-1}`(12ft 刻み)の状態 = **型井行 `i ∈ {0..T-1}`**。`TVT(i,j) = t_tvt[i]`。
- 計算量のため**バンド化**:走行推定の周りの `i ∈ [î_j - R, î_j + R]`(R ≈ 40 行 = ±20ft)だけ active にする。
- 物理 prior(exp087/exp067):TVT は MD にほぼ線形 → 状態は **(位置 i, 速度 v)** に拡張する(§2.4)。

### 2.2 emission(CNN 出力)
- CNN(exp077 の小型 UNet、入力チャネルは `FEATURE_REGISTRY` をそのまま流用)が **emission スコア場 `E[i,j]`**(T×H)を出力。
- exp077 の head `tanh(·)*3` は**外す**(単峰飽和を誘発する)。head は **生の logit**(`Conv2d(w,1,1)` 出力そのまま)。
- `E[i,j]` = 「列 j が型井行 i に対応する」対数尤度(emission)。高いほど対応が尤もらしい。**列ごとに多峰でよい**(谷が複数 = GR エイリアス。CRF はそれを許容)。

### 2.3 遷移:1 次連続性(Phase 1)
- `A(i' → i) = -λ·|i - i'|`(隣接列で TVT が大きく跳ぶのを罰する)。`|i-i'| ≤ Δmax` でバンド。
- これは exp077 の `trans_pen·|rows-prev|`(decode 内)を**学習可能な CRF 遷移に格上げ**したもの。`λ` は学習 or 掃引。

### 2.4 モメンタム:速度拡張状態(Phase 2)= グリッド等速 PF
**本計画の新規レバー。** 状態を `s_j = (i_j, v_j)` に拡張。`v` = 1 列あたりの行移動(= TVT 傾き、rows/col)。
- 位置更新(決定論):`i_j = clamp(i_{j-1} + v_{j-1})`。
- 速度更新(過程ノイズ):`v_j = v_{j-1} + a`,加速度 `a ∈ {-A..A}`,コスト `-κ·|a|`(or `κ·a²`)。
- **等速 `a=0` は 0 コスト** → **直線ランプを罰なしで張れる**。これが exp087 の「TVT ≈ MD 線形」を捕る仕組み。
- emission は位置のみに依存:`E[i_j, j]`。
- forward 漸化(バンド `a`):
  `α_j(i,v) = E[i,j] + logsumexp_a [ α_{j-1}(i - v + a, v - a) - κ|a| ]`
- **= 過程ノイズ付き等速運動モデルの格子版 = 決定論的グリッド PF**。`(i,v)` の格子サイズ = `T × |V|`(バンドで縮約)。

### 2.5 経路尤度 NLL(forward / logsumexp)
- 経路 `π = (s_0..s_{J-1})` のスコア `S(π) = Σ_j E[i_j,j] + Σ_j trans(s_{j-1}→s_j)`。
- log 分配関数 `logZ = logsumexp_π S(π)` = **forward 再帰**(§2.4)で計算。最終列で全状態 logsumexp。
- **gold 経路** `g_j = argmin_i |t_tvt[i] - true_TVT(列 j)|`(SDF のゼロ交差行と同一定義)。gold 速度 = `g_j - g_{j-1}` を `V` にスナップ。
- **損失 `L = logZ - S(g)`**(gold 経路の NLL)。微分可能 → emission CNN(+ 任意で λ, κ, A)へ backprop。
- これが「各セルに正解を強制せず、**正解経路全体が対立より高い**を学習」=ユーザ要件そのもの。
- **soft Viterbi** = この forward(logsumexp)。hard Viterbi(max)は decode 用。

### 2.6 デコード:forward-backward 周辺分布(= 分布デコード)+ Viterbi
- forward-backward で各列の **posterior 周辺 `γ_j(i) = P(位置=i | 全証拠)`**(速度は周辺化)。
- **分布デコード(headline)**:`TVT_pred(j) = Σ_i γ_j(i)·t_tvt[i]`(期待値)。多峰が運動で 1 峰に絞れていれば期待値が真値に寄る。
- 併用:**Viterbi MAP 経路**(最尤経路)。両者を比較し、分散 `Var_j` を信頼度として出力(stack 材料)。
- **モメンタム枝刈り**の可視化:`a=0` 制約版(完全等速)と自由版の posterior を重ねて「偽ピークが運動で消えるか」を図示。

### 2.7 アンカー(PS)とマスク
- 初期状態 `s_0` を `(center_row, v_0)` に強くピーク(PS-TVT は既知 = exp077 `center_row`)。`v_0` = 0(Phase 1/2)or **幾何傾き**(Phase 3)。
- **マスク**:`h_mask=1` かつ実 future 長以内の列だけ emission・遷移を有効に。末尾の無効列で chain を打ち切り、logZ は最終有効列の状態で取る。
- **leak-free 厳守**:gold/true TVT は **train well の loss にのみ**使用。held-out では emission・遷移・anchor に真値を一切混ぜない(exp077 と同一規律)。

### 2.8 数値・torch 実装メモ
- `logsumexp` 安定化(max 引き)標準。emission は標準化(exp077 `build_panel` の valid 標準化を流用)。
- **704 列の逐次 forward scan**:バッチ・状態軸はベクトル化、列方向のみ Python ループ(704 step)。バンド遷移は `gather`/シフト畳み込みで実装。MPS で小バッチなら実用域。重ければ Phase 1 は **future を粗く(`H_S` を 24ft に)or 地平短縮(先頭 ~300ft)** で高速反復し、確定値だけ full 解像で。
- バンド幅 `R`・速度集合 `|V|`・加速度 `|A|` は小さく(R≈40, |V|≈9, |A|≈3)。格子 ≈ 256×9、704 列でも軽量。

---

## 3. なぜこれが「PF 系」なのか(ユーザ意図の確認)

| PF 要素 | 本 CRF での対応 |
|---|---|
| 粒子の状態(位置・速度) | 格子状態 `(i, v)`(連続 PF の決定論グリッド版) |
| 尤度(観測) | emission `E[i,j]`(CNN が GR パネルから生成) |
| 運動モデル(等速 + 過程ノイズ) | 速度拡張遷移(`a=0` 自由 + `κ|a|`) |
| 尤度伝播 / リサンプル | forward(logsumexp)= 全粒子の重み付き伝播 |
| 推定(平均/MAP) | forward-backward 周辺の期待値 / Viterbi |
| **学習(本計画の差分)** | emission CNN を **gold 経路尤度最大**で end-to-end 学習(従来 PF は emission 固定) |

→ 「PF を**学習可能**にして、観測(emission)を CNN に任せ、運動で積分する」= ユーザの「より PF 系に寄せた学習」の正確な実装。

---

## 4. 実装計画(段階)— 各 Phase に GO/NO-GO

> **物差し(CV 鉄則・[CLAUDE.md](../../CLAUDE.md)/exp012)**: サブセット = **方向確認のみ**。
> **採否・優劣は必ず 773 フル**。同一 held-out の **persistence Δ** で相対比較。persistence pooled が 15.91 から外れたら集計バグ。

### Phase 0 — 決定論 kill-gate【最優先・CNN 学習なし・773 フル・数時間】
**目的**: 「**等速(モメンタム)モデル + 分布デコードを GR だけで回すと、persistence/exp078 床を割れるか**」を、学習を挟まず**安価に決定論で**測る。
これは exp078–086 が**やっていない 2 次(等速)レンズ**なので冗長でない。失敗しても本 exp の主結論になる。

- 実装:emission = 固定の `-|GR_h[j] - GR_t[i]|`(or DDTW 風、exp078/082 のコスト場流用)。その上に §2.4 の**速度拡張格子 CRF** + forward-backward 分布デコード。
- ローダは **exp078/080 の torch 非依存 loader を複製流用**(persistence=15.9099 一致が検算)。
- 測る:
  1. **decoded honest 773 RMSE**(分布デコード/Viterbi 両方)。exp078 の 1 次=15.81、persistence=15.91。**目標: 等速で明確に <14**。
  2. **正解経路マージン** `S(g) - S(Viterbi best)`(held-out)。負/ゼロ近傍なら「gold は対立に勝てていない」=ユーザ仮説の反証。
  3. **level 識別性** `corr(decoded level, true level)`(exp083/084 と同じ診断)。**目標 >0.2**(prior は ≈0)。
  4. 等速 prior の効果:`v_0=0` vs **幾何傾き供給** `v_0=geom slope`(exp075 `combined_top30` の d_geom を per-column slope 化)で decoded RMSE がどう動くか。
- **GO**(→Phase 1 へ): decoded 773 が persistence を **−1ft 以上**割り、level corr >0.2。
- **NO-GO**(→Phase 3 へ即ピボット or 撤退): decoded が ≈persistence、margin≈0、corr≈0(= exp078–086 再現)。
  この場合「CRF/学習で解けない=情報不在」が確定し、**GR-only CNN-CRF 学習は実施しない**(Kaggle 計算を浪費しない)。

### Phase 1 — 最小 CRF 学習(exp077 ハーネス改造・1 次・subset Δ)
- exp077 `quick_rmse.py` の **SDF-MSE → 線形鎖 CRF NLL(1 次)**、**head の tanh*3 除去**、**decode → forward-backward**。
- subset(150 井×数 epoch)で **Δ(model − persistence)** を測り、exp077 SDF(Δ+0.4)と比較。**Δ が負へ動くか**が見どころ。
- GO: held-out Δ が exp077 SDF より明確に改善(理想は負)。NO-GO: SDF と同等 → formulation 変更単独では効かない。

### Phase 2 — モメンタム(速度拡張状態)【新規レバー本体】
- §2.4 を学習 CRF に投入。`v_0=0` で等速ランプを許容。**exp087 の線形構造を学習で捕れるか**を subset Δ → 773 フルで確認。
- 診断:decoded 経路の傾き分布 vs 真傾き(dip)、span(exp086 の 7.5 vs 19.5 vs 26.4 と対比)。
- GO: 773 フルで persistence を割る(prior 的には**ここまでで GR-only は頭打ちの可能性大**)。

### Phase 3 — 幾何アンカー CRF(level+slope = 幾何、GR = warp / 多様性)【唯一の正直な勝ち筋】
- exp085/087 の結論:**level+slope は幾何/近傍井から、GR は warp のみ**。
- 実装:anchor level = 幾何予測(exp070 geom_drift / exp075 `combined_top30` の OOF)、`v_0` = 幾何傾き、加速度ペナルティを**幾何傾きの周り**で締める。emission(GR)は ±band の微 warp だけ担う。
- **正直な期待値**: exp085 は「GR 形状は幾何 level に直交情報を足せない(blend weight 0)」を実測。
  → **standalone 改善はほぼ望み薄**。狙いは **stack の多様性材料**(分布デコードの posterior 分散・soft 予測が既存 stack 8.258 に直交成分を足すか)。
- GO 基準は standalone CV でなく、**honest OOF 残差の対 stack 直交性**(exp060 `oof_orthogonality.py` 流用)。

---

## 5. コード変更点(exp077 [quick_rmse.py](../exp077/quick_rmse.py) 具体)

流用するもの(**無改造**):`load_ctx` のパネル幾何、`FEATURE_REGISTRY`、`build_panel`、group 分割、`pooled_rmse`、CV 鉄則ログ。

| 箇所 | 現状(exp077) | exp088 での変更 |
|---|---|---|
| `load_ctx` | `sdf` を ctx に格納([:177]) | `sdf` は残しつつ **`gold_row[j] = argmin_i|t_tvt_c[i]-h_tvt[col]|`** を future 列ぶん追加(loss 用)。`momentum prior`(幾何 slope, Phase 3)も追加 |
| `SmallSDFNet.forward` | `tanh(head)*3`([:287]) | **`return self.head(u1)`**(生 emission、飽和を除去) |
| `masked_mse`([:290]) | SDF の masked-MSE | **`crf_nll(emission, gold_row, mask, trans_params)`** に置換(forward/logsumexp) |
| `decode`([:298]) | `argmin`/貪欲 Viterbi | **`forward_backward(emission, trans) → γ`** で期待値 TVT、+ Viterbi MAP、信頼度(分散) |
| 学習ループ([:446]) | `loss=masked_mse` / val=decode | `loss=crf_nll` / val=分布デコード。CV 鉄則ログ(Δ vs persistence)は不変 |
| 新規 | — | `crf.py`(forward/backward/viterbi/速度拡張、torch、バンド)を分離実装 + 単体テスト(極小格子で logZ ≥ S(g)、勾配有限、persistence 一致) |

---

## 6. 成果物・ファイル構成(予定)

```
EXP/exp088/
├── README.md              … 本計画書(実走後に結果・結論を追記)
├── crf.py                 … forward/backward/viterbi + 速度拡張格子(torch, バンド)+ 単体テスト
├── phase0_gate.py         … 決定論 kill-gate(CNN なし, exp078 loader 複製, 773 フル)
├── quick_rmse_crf.py      … exp077 quick_rmse.py の CRF 改造版(Phase 1/2 学習ハーネス)
├── fig_*.png              … (a)emission 多峰場 (b)forward-backward posterior (c)等速枝刈り (d)held-out 予測
└── summary.json / *.log   … 773 フル / subset の Δ・level corr・margin
```
(図は CLAUDE.md に従い `.png`、日本語は `japanize_matplotlib`。)

---

## 7. スケジュール目安
1. **Phase 0(最優先)**: `crf.py` 速度拡張 + `phase0_gate.py`(exp078 loader 流用)→ 773 フル決定論。**~半日**で GO/NO-GO。
2. NO-GO なら → Phase 3 幾何アンカー(多様性検証)へ。GO なら → Phase 1/2 の CNN-CRF 学習(ローカル subset で配管 → Kaggle で 773/確定)。

---

## 8. リスクと棄却基準(honest)

- **最大リスク = 情報不在(prior 上ほぼ確実)**: exp078–086 で「standalone GR は動かすほど悪化・≈persistence・honest 11ft 不可」を **8 exp・4 方式で確証**。
  CRF は**より良い解き方**だが、評価ゾーンに無い縦位置情報を生めない([[gr-registration-standalone-ceiling]]/[[exp073-gr-match-ceiling]]/[[exp066-which-is-geometry-not-gr]])。
- **「画像で正解が良い重なり」への注意**: その重なりは [exp079](../exp079/README.md) の通り **good 井(既に高精度)or 真 TVT を置いた図**で見える。
  exp083/084 は「**正解 level も対立 level も同程度に重なる**(level 方向エイリアス、margin≈0、corr≈0)」を 773 フルで実測した。
  **「正解が重なる」≠「正解が一意に最尤」**。Phase 0 の margin/corr 診断はまさにこの仮説の直接検証であり、ここを通らなければ積分しても決まらない。
- **棄却基準**: Phase 0 で decoded ≈persistence かつ margin/corr ≈0 → **GR-only CNN-CRF は棄却**(Kaggle 学習に進まない)。
  Phase 3 で standalone 改善なし & stack 直交性なし → 全面棄却。
- **撤退しても得るもの**: (a) exp078–086 が試していない**等速(2 次)レンズ**の決定論実測、(b) 学習可能 PF の分布デコードが **stack 多様性**を生むかの判定、(c) memory の確証強化。安価に決着するよう Phase 0 を最優先にしている。

---

## 9. 参考(関連 exp / memory)
- 直接の母体:[exp077](../exp077/README.md)(CNN-SDF 最小骨格)/ [exp042](../exp042/README.md)・[exp043](../exp043/README.md)(CNN-SDF 移植)/ [exp061](../exp061/README.md)(連鎖律整合損失=ソフト軌跡だが CRF ではない先行例)。
- 同型・棄却済の GR レジストレーション族:[exp078](../exp078/README.md)(紐 Viterbi)/[exp080](../exp080/README.md)(形状 NCC+物理バンド)/[exp081](../exp081/README.md)(DTW)/[exp082](../exp082/README.md)(DDTW)/[exp083](../exp083/README.md)(free-level=決定打)/[exp084](../exp084/README.md)(saliency)/[exp085](../exp085/README.md)(幾何アンカー+blend)/[exp086](../exp086/README.md)(真値域)。
- 新規レバーの根拠:[exp087](../exp087/README.md)(**評価ゾーン TVT ≈ MD 線形**, linfit 6.70)。
- 勝ち筋(幾何 level):[exp070](../exp070/README.md)(geom 13.0)/[exp075](../exp075/README.md)(combined_top30, stack 8.258)。
- memory:[[gr-registration-standalone-ceiling]] / [[exp087-eval-tvt-is-linear-in-md]] / [[exp066-which-is-geometry-not-gr]] / [[exp073-gr-match-ceiling]] / [[exp074-spike-only-matching]]。
</content>
</invoke>
