# exp089 — typewell を使わない「GR曲線形状 → TVT軌道」直接回帰 1D-CNN(seq2seq)【計画】

> ステータス: **計画段階(2026-06-19)**。ローカル(exp042 venv / MPS)で配管→subset Δ→773フル、の順で安価に GO/NO-GO を出す。
> Kaggle 計算は**ローカルでゲートを通過した場合のみ**投入する(後述 §6 / CV鉄則)。
> ベース流用: [exp077](../exp077/README.md) の `load_ctx`(データローダ。**無改造で再利用**)。

---

## 0. TL;DR(結論先出し)

**ユーザのアイデア(exp077 を見て)**: マッチ度合いが厳密でない **typewell を使わず**、水平井**自身の GR 曲線の形状**を
CNN に「視覚的に」見せて、`GR がこう変化したら TVT はこう変化する` という関係を **学習データから直接** 学ばせ、
**GR → TVT を回帰** できないか。統計的相関は皆無に近いと承知の上で、CNN が**何らかの傾向**を拾う可能性に賭ける。

**この計画の本質 = これまで一度も試していない唯一の角度を1本だけ正直に潰す**:
- 既存の CNN 群([exp042](../exp042/)〜[exp077](../exp077/)/[exp088](../exp088/))は**すべて typewell パネルを使う「重ね合わせ(registration)」**。
  → 壁は **correspondence**(どの typewell 深さに対応するか。[exp073](../exp073/)/[exp074](../exp074/) で dominance≈1.10=一意識別不可)。
- 既存の「GR 学習」([exp070](../exp070/))は **tabular GBDT・点ごと特徴**で GR-only ≈ persistence(15.99)。
- **本 exp = typewell 完全不使用 × 1D 系列CNN(TCN/UNet-1D)で GR 曲線形状から ΔTVT 軌道を直接回帰**。
  registration でない(correspondence 壁を**迂回**)・tabular でない(**多スケールの曲線形状/系列文脈**を学習)。
  **この組み合わせは未実施**(closest は exp070 tabular / exp042-088 typewell-CNN、いずれも別物)。

**正直な事前確率(必読)**: standalone で persistence/幾何を大きく割る見込みは**低い**。
[exp080](../exp080/)=評価ゾーンは坑井ほぼ水平 → 水平GR変動は**一定TVTでの横方向不均質**で、縦位置(TVT)は**原理的に未サンプル**。
[exp066-070](../exp066/) で GR は WHICH(絶対level)を線形でも非線形MI/MICでも教師ありでも説明できず(R²≈0)。
**∴ 絶対level は幾何の役目で GR からは取れない**、は不動。

**だが「全くの空」ではない(=やる価値の根拠)**:
[exp088](../exp088/) が **アンカー付き soft モメンタム**で level/slope の**向き**に **corr +0.43** の弱い実信号を取り出した
(hard/registration が取りこぼした成分が**実在**)。本 exp はその信号を、**手作りフィルタでなく学習CNNが・typewell無しで・系列文脈ごと**
拾えるかを問う。狙いは **standalone 勝利ではなく、(a) GR の限界の CNN 版の確証(exp070 を系列CNNで再現/反証)、
(b) 拾えた場合の stack 多様性特徴**([exp085](../exp085/) が未検証と認めた「blend でなく特徴として」の角度)。

---

## 1. これまでとの差分(なぜ冗長でないか)

| 系統 | typewell | モデル | GR の使い方 | 結果 | 本 exp との違い |
|---|---|---|---|---|---|
| exp042–077 CNN-SDF | **使う** | 2D CNN | TW⇔HW パネルを重ねる(registration) | held-out ~15(persistence床) | 本 exp は **TW 不使用**(correspondence 壁を迂回) |
| exp078–086 紐/DTW/形状 | **使う** | 決定論 align | TW へ warp | ≈persistence(動かすほど悪化) | 同上(registration 族) |
| exp088 CRF/モメンタム | **使う** | 固定emission+PF | TW 差分場の経路尤度 | Δ−0.56(向きcorr0.43) | 同上。本 exp は **TW 無し・学習回帰** |
| exp070 GR学習 | 不使用 | **tabular GBDT** | 点ごとGR値/ΔGR/近傍関係 | GR-only 15.99≈persistence | 本 exp は **系列CNN(曲線形状/多スケール文脈)** |
| **exp089(本計画)** | **不使用** | **1D系列CNN(seq2seq)** | **HW GR曲線形状→ΔTVT軌道を直接回帰** | (未測) | **未実施の組み合わせ** |

**要点**: 「typewell を外す」は実は前進。[exp073](../exp073/)/[exp074](../exp074/) が突き止めた壁は **correspondence**(どの深さか一意に決まらない)で、
typewell 無しの直接回帰は correspondence を**解かずに済む**。残るのは exp080 の**情報不在**(縦未サンプル)という**より深い壁**。
本 exp は「correspondence を外しても深い壁は残る」を実測し、**同時に exp088 の向き信号(corr0.43)を学習CNNが拾えるか**を測る。

---

## 2. 定式化(typewell-free seq2seq)

### 2.1 入出力(★ ここが設計のキモ)
- **入力**: 水平井**自身**の系列(MD 順)。exp077 の列ブロック表現をそのまま使い、`H` 列(history 64 + future 704、1列=`H_S`ft ブロック平均)。
  チャネル = `FEATURE_REGISTRY` の **`h_*` 系のみ**(typewell `t_*` / `gr_diff` は使わない):
  - **GR形状**: `h_gr`, `h_dgr`(微分), `h_gr_s`(平滑), さらに**多スケールΔGR**(σ=2/8/32ft の差分=人間が曲線を複数ズームで見るのに対応)。
  - **幾何(対照/併用用)**: `h_z`(坑道Z), `h_dz`, `h_md`, `f_x`, `f_y`。
- **ターゲット**: 各 future 列 j の **PS基準 ΔTVT** `y[j] = h_tvt[j] − last_known_tvt`。
  - **persistence = 全ゼロ予測**(`TVT_pred = last_known_tvt`)。CNN は **PS からの wander(逸脱)だけ**を予測する。
  - **なぜ ΔTVT か**: 絶対levelは GR から取れない(exp066-088 確証)。**level は PS アンカー(=persistence/幾何)に任せ、
    CNN は GR が触れる可能性のある「坑井内 wander の形」だけに集中**させる。これが exp088 の向き信号を狙う正しい的。
  - 予測: scoring 行で `TVT_pred = last_known_tvt + CNN_ΔTVT(eval_col)`。`eval_true` と pooled RMSE。
- **損失**: future 有効列(`h_mask=1`)上の **masked MSE on ΔTVT**(train well の真 TVT のみ loss に使用、leak-free は exp077 と同一規律)。
  - 追加検討: ΔTVT の**1階差(=傾き/速度)にも MSE**(exp087「TVT≈MDの線形」を素直に学ばせる補助項)。

### 2.2 モデル(「曲線を見る」= 多スケール1D畳み込み)
- **本命**: **TCN / 1D-UNet**(dilated conv, 受容野 ~数百ft)を future 列に対して seq2seq。
  - dilation を 1,2,4,…,64 と積む = **多スケールに曲線形状を見る**(σ小=細かい凹凸、σ大=大局トレンド)。これがユーザの「視覚的に曲線を見せる」の素直な実装。
  - 出力 head = 各列の ΔTVT(生の linear、飽和 head は付けない)。
- **小型から**: exp077 同様 ~50–100K params の小モデルで subset 高速反復 → 形が出たら容量/受容野を上げる。
- **任意の変種(Phase 2、形が出たら)**: GR-vs-MD を 2D 画像にレンダリングして 2D-CNN(ユーザの「視覚」を文字通り)。ただし 1D conv の方が自然・高速なので本命は 1D。

### 2.3 CV / 物差し(CV鉄則・[CLAUDE.md](../../CLAUDE.md)/exp012)
- **leak-free GroupKFold**: `EDA/typewell_groups.csv`(54群)。group 単位 split(exp077 と同一)。
- 指標 = **honest pooled ΔTVT RMSE**(評価ゾーン=`TVT_input`NaN)。**同一 held-out の persistence Δ** で相対比較。
- subset(150井)= **方向確認のみ**。**採否は必ず 773フル**。persistence pooled が 15.91(full)/~15(subset)から外れたら集計バグ。

---

## 3. ★ 決定的な測定 = 「marginal GR」(exp070 の系列CNN版)

幾何(`h_z` 等)は**それ自体が情報**(exp067: WHEN=大域dip+既知Z で AUC0.82)。
だから「GR+geom が persistence を割った」だけでは GR の手柄か不明。**測るべきは GR の限界寄与**:

```
marginal_GR = RMSE(geom-only CNN)  −  RMSE(GR+geom CNN)      … 同一 held-out, 773フル
```

- 3条件の honest 773フル比較:
  1. **geom-only**(`h_z,h_dz,h_md,f_x,f_y`) … 幾何だけの系列CNN(下限の対照)
  2. **GR-only**(`h_gr,h_dgr,h_gr_s,多スケールΔGR`) … ユーザ仮説の主役
  3. **GR+geom**(union) … 併用
- **これが本 exp の主結論**: marginal_GR が
  - **≈0** → 「系列CNN・typewell無し・多スケール形状でも GR は ΔTVT に寄与せず」= exp070(tabular)を**系列CNNで再現確証**(深い壁=情報不在)。
  - **明確に正(>0.3ft)** → tabular GBDT も registration も取りこぼした**新しい正の結果**。次の stack 特徴化(§4 Phase 3)へ。
- 併走診断(exp088 と同じ): **向き識別性** `corr(予測ΔTVT軌道の向き, 真の向き)`。**>0.2 で「GR が当てている」**(exp088 は手作りで +0.43)。

---

## 3.5 ★ 可視化(モデル化前の診断, 2026-06-19 実走)— [viz_md_gr_tvt.py](viz_md_gr_tvt.py)

train 387 井サンプル(評価ゾーン=`TVT_input`NaN)で MD–GR–TVT を可視化。`viz_summary.json`:

| 量 | 中央値 | 意味 / モデルへの含意 |
|---|---|---|
| 評価ゾーン wander(TVT 振れ幅) | **26.5 ft** | 予測対象=PSからの ~26ft ドリフト。persistence はこれを 0 と置いて 15.91 |
| **corr(GR, TVT)**(値↔絶対位置) | **−0.023**(\|·\|平均0.25) | **≈0 = GR 値は TVT 絶対位置を語らない**(exp066 を可視化)。→ **絶対level予測は捨て、ΔTVT(PSアンカー)を予測**で正しい |
| **corr(ΔGR, ΔTVT)**(1ft 点ごと向き) | **−0.004** | **生の点ごとは ≈0**。tabular/点ごと回帰(exp070)が 0 になる理由がこれ |
| sign(ΔGR)==sign(ΔTVT) 一致率 | 0.408 | コイン(0.5)近傍、わずかに下。点ごとには向きも出ない |
| **TVT を MD で直線fit した残差RMS** | **5.44 ft** | wander 26.5 に対し残差 5.4 = **評価ゾーン TVT はほぼ『MD の線形関数』**(exp087 を独立再現) |
| 傾き \|slope\| | 2.57 ft/1000ft | 構造 dip に沿った緩やかな直線ドリフト |
| **\|d²TVT/dMD²\| RMS(曲率)** | **0.037 ft/ft²** | **隣接1ftで TVT はほぼ直進 = 極めて滑らか** → 連続性/等速(モメンタム)制約が強く正当化される |

**3つの図**:
- [fig1_md_gr_tvt_examples.png](fig1_md_gr_tvt_examples.png): 例示6井を**評価ゾーンにズーム**。**TVT(赤)は数十ft を滑らかにドリフト**、**GR(青)は激しく変動**。山谷が対応して見える井もあれば全く無関係な井もある(=井ごとにバラバラ=相関≈0 の正体)。
  - **3D 版(回転可)**: [fig1_md_gr_tvt_3d.html](fig1_md_gr_tvt_3d.html)([viz_md_gr_tvt_3d.py](viz_md_gr_tvt_3d.py))。同6井を **(MD,GR,TVT) の 3D 曲線**にし、ブラウザで視点変更できる plotly HTML(自己完結・オフライン可)。灰=TVT既知/赤=評価ゾーン真TVT/黒◆=PS/赤点=persistence、壁の影=MD–TVT(赤)・MD–GR(青)で回転すると元の 2D 曲線が復元。GR(y)と TVT(z)が立体的に対応しない=aliasing を直接見られる。
- [fig2_tvt_gr_relationship.png](fig2_tvt_gr_relationship.png): corr(GR,TVT)・corr(ΔGR,ΔTVT)・向き一致率いずれも 0 中心。pooled hexbin は**同じ GR で ΔTVT が縦に広く分散=aliasing**。
- [fig3_md_structure.png](fig3_md_structure.png): (a)ΔTVT vs MD は 0 から滑らかに開く扇(±40内・概ね単調)、(b)直線fit残差小、(c)曲率極小、(d)typewell の GR(TVT) は**非単調=1つのGR値に複数TVT**(反転不能)。

**★ この可視化が直接示すモデル設計指針(3点)**:
1. **MD 軸は load-bearing**: TVT は MD で**滑らか(曲率0.037)かつほぼ線形(残差5.4≪wander26.5)**。
   → 連続性(1次)+ **等速/モメンタム(2次)** の物理制約を強く効かせられる。**MD を軸に持つのは必須**(ユーザの直観は正しい)。
2. **絶対 level でなく ΔTVT を予測**: corr(GR,絶対TVT)≈0・aliasing 明白 → level は PS/幾何アンカーに任せ、CNN は wander 形状のみ(§2.1 の設計を実測が支持)。
3. **★最重要 = 信号は『点ごと』でなく『MD積分』に宿る**: 生 1ft の ΔGR↔ΔTVT は **≈0**(だから exp070 tabular は 0)。
   一方 exp088 はモメンタムで**経路を ~200ft 積分**して向き corr **+0.43** を得た。
   → **本 exp の CNN は受容野を大きく(数百ft)取り、滑らかな ΔTVT 軌道を出す**こと。点ごと特徴では何も見えない(可視化で確定)。
   これは「典型的な小受容野/点ごとでは GR は無力、大受容野+滑らかさ制約でのみ弱信号が出るか」という**Phase 1/2 の具体的な勝負所**を定める。

---

## 4. 実験段階(各 Phase に GO/NO-GO)— すべてローカル先行

### Phase 0 — 配管 & persistence 検算【半日・subset】
- exp077 `load_ctx` から `(h_gr系チャネル, ΔTVTターゲット, mask, eval_col/eval_true)` を取り出す薄い Dataset を書く(loader 改造ゼロ)。
- 小型 TCN を smoke で 1 well 過学習(loss が下がる/勾配有限)→ 配管確認。
- **検算**: 全ゼロ予測の pooled が subset~15 / 773フルで **15.9099** に一致(集計健全)。

### Phase 1 — 最小 seq2seq・GR-only【subset Δ・高速反復】
- 小型 TCN を GR-only で subset(150井×数十epoch)学習、**held-out Δ(model − persistence)** を測る。
- **見どころ**: exp077 CNN-SDF は Δ+0.4(床張り付き)だった。typewell-free 回帰で **Δ が負へ動くか**。
- **GO**: held-out Δ が明確に負(or exp077 SDF より明確に改善)+ 向きcorr>0.2 → Phase 2 へ。
- **NO-GO**: Δ≈0/正、corr≈0 → 「形状回帰でも GR は wander を当てない」。§3 の marginal を 773フルで確定して**主結論として記録**(撤退 or Phase 3 のみ)。

### Phase 2 — 受容野/容量スケール + marginal GR を 773フルで確定【本判定】
- 受容野(dilation 深さ)・容量・多スケールΔGR・(任意)2D画像変種をスイープ。**過学習に注意**(773井・弱信号)。
- **§3 の 3条件 ablation を 773フルで実測** = 本 exp の主成果物。診断: 予測 span(exp086 の 7.5/19.5/26.4 と対比)、傾き分布 vs 真dip、向きcorr。
- **GO(standalone)**: 773フルで GR+geom が geom-only を **−0.5ft 以上**割り、向きcorr>0.2。

### Phase 3 — stack 多様性特徴として(★現実的な勝ち筋)【exp085 未検証の角度】
- exp085 の結論=「GR形状を幾何levelに **blend** すると weight 0」。**だが「特徴として渡す」は未検証**(exp085/088 が明記)。
- CNN の OOF ΔTVT(+ 予測の信頼度=分散 / 多スケール一致度)を、既存 stack([exp075](../exp075/) `combined_top30`, OOF 8.258)に **1〜2 特徴**として追加。
- **GO 基準は standalone CV でなく、対 stack 直交性 / feature importance / honest OOF RMSE が 8.258 を割るか**([exp060](../exp060/) `oof_orthogonality.py` 流用)。

---

## 5. 実装(2026-06-19・MD軸 1D-TCN / velocity積分)

ユーザ承認の方向性: **MD を軸にした 1D-TCN(大受容野)・GR+幾何+既知TVT を入力チャネル・出力は velocity を積分**。

```
EXP/exp089/
├── README.md         … 本書(実走後に結果追記)
├── viz_md_gr_tvt.py  … §3.5 の可視化(MD–GR–TVT, fig1/2/3 + viz_summary.json)
├── seq_data.py       … typewell-free 系列ビルダー。MD粗視化・チャネルgrループ(base/gr/geom)・GroupKFold map
├── tcn.py            … 非因果 dilated 1D-TCN(dilation 1..128, RF≈1021step) + velocity積分ヘッド(integrate)
├── run_tcn.py        … honest GroupKFold ハーネス(--ablate で base/+geom/+gr/+geom+gr 一括, Δ・向きcorr・図)
├── fig_pred_*.png    … held-out 予測軌道(真/persistence/TCN)
├── fig_ablation.png  … Δ vs persistence と 識別性(dir/level corr)バー
└── feature_sweep.jsonl … 全 run の Δ・dir_corr・level_corr 追記ログ
```

**設計の要点(可視化 §3.5 を反映)**:
- **入力チャネル**(`seq_data.GROUPS`, すべて MD で co-index・評価ゾーンでも survey 既知):
  - `base`(常用): `md_from_ps`, `known_mask`, `tvt_input_rel`(PS手前の既知TVT形=**初期条件**)。
  - `gr`: `gr_z`(井内z) + 多スケール `dgr_s2/s8/s32`(σ=2/8/32ft の平滑微分=曲線を複数ズームで見る)。
  - `geom`: `z_rel`, `dz_dmd`(傾斜), `x_rel`, `y_rel`(坑井**自身**の軌道。近傍井構造は未使用=exp070幾何より弱い点に注意)。
- **出力 = per-step velocity → PS から cumsum 積分**([tcn.integrate](tcn.py))。ヘッドを小初期化(std1e-3)で
  **初期状態 = velocity≈0 = persistence から学習開始**(実測: epochs0 で RMSE≈persistence Δ+0.05 を確認)。
- **長系列 cumsum の数値安定化**(重要): velocity を `scale=0.001·stride` で物理単位化(net出力をO(1)に)+
  **勾配クリップ(norm1.0)+ velocity L2(`--vl2`, persistenceへshrink)+ TV平滑(`--tv-lambda`)**。
  これ無しだと ~800step の積分で勾配増幅し RMSE が発散(初期実装で193まで暴走→対処済)。
- **損失**: future(PS先)有効列のみの masked MSE on 積分ΔTVT(真TVTは train well のみ・leak-free)。
- **採点**: coarse 予測TVT を 1ft 評価行(`TVT_input`NaN)へ補間 → pooled RMSE。**persistence pooled が full で 15.9099 一致**を検算。
- **★主測定**: `--ablate` で `marginal_GR = RMSE(base+geom) − RMSE(base+geom+gr)` と向き/level corr を出す。

**使い方**:
```bash
PY=EXP/exp042/.venv/bin/python
$PY EXP/exp089/run_tcn.py --n-wells 40 --epochs 4 --stride 8 --features base geom gr   # スモーク
$PY EXP/exp089/run_tcn.py --n-wells 200 --epochs 15 --stride 6 --ablate --fig          # subset 主測定
$PY EXP/exp089/run_tcn.py --n-wells -1 --epochs 20 --stride 4 --ablate --fig           # 773フル(確定・CV鉄則)
```

### 5.1 実測結果

**subset ablation(200井, stride6, 15ep, 4fold, 2026-06-19)** — [ablation_subset.log](ablation_subset.log) / [fig_ablation.png](fig_ablation.png):

| 入力 | RMSE | Δ vs pers(15.728) | dir_corr | level_corr |
|---|---|---|---|---|
| **base**(モメンタムのみ) | **15.641** | **−0.087**(最良) | 0.103 | −0.040 |
| base+geom(自井軌道) | 16.102 | +0.374 | 0.225 | 0.229 |
| base+gr | 15.664 | −0.064 | 0.156 | −0.032 |
| base+geom+gr | 15.994 | +0.266 | 0.183 | **0.291** |

**marginal_GR = RMSE(base+geom) − RMSE(base+geom+gr) = +0.108 ft**(正=GRが幾何に微上乗せ)

**読み(subset=方向確認のみ・採否は773フル)**:
1. **standalone は ≈persistence(NO-GO 濃厚)**: 最良は **momentum-only(Δ−0.09=PS傾き外挿の微益, exp087 と整合)**。
   GR を足しても標準 RMSE は動かない(base+gr Δ−0.06)。全条件が persistence ±0.4ft 内 = **prior(exp066-088)どおり**。
2. **だが弱い向き信号は実在し、GR がそれに上乗せする**:
   - dir_corr: base 0.10 → **base+gr 0.16**(GR が向きを足す)。
   - level_corr: base+geom 0.23 → **base+geom+gr 0.29**(GR が level 向きを足す)。
   - marginal_GR=**+0.108**(geom がある時 GR は RMSE も微改善)。
   → **exp088 の『corr は上がるが振幅は persistence へ回帰』を、学習・typewell無しの CNN で再現**([fig_pred](fig_pred_base+geom+gr.png): 青=TCN は滑らかに drift=向きは部分的に追うが、赤=真の鋭い wander には振幅が届かない)。
3. **自井軌道 geom は pooled を悪化**(+0.37): corr は上げるが**振幅を過学習**。
   exp066「WHICH は**近傍**構造で自井Zでない」と整合(自井軌道だけでは level は出ない)。
4. **現状の corr(0.1–0.3)は exp088 の手作りモメンタム 0.43 に未達** = 学習版はまだ最適でない
   (shrink 強め `vl2`・epoch・自井 geom の弱さが原因候補)。

**暫定結論**: subset 段階では **standalone NO-GO(≈persistence, prior 確証)**。価値があるとすれば
**GR の弱い向き信号(corr 実在・marginal 正)を stack 多様性特徴に渡す Phase 3**(exp085 未検証角度)。
**ただし採否は CV鉄則どおり 773 フルで確定**(subset は楽観・小デルタはノイズ込み)。

### 5.2 ★ shrink(velocity L2 = `vl2`)sweep — 「CNN 自身はどれだけ捉えているか」(2026-06-20)

[shrink_sweep.py](shrink_sweep.py) / [shrink_sweep.log](shrink_sweep.log)・[shrink_unleashed.log](shrink_unleashed.log) / [fig_shrink_sweep_vl2.png](fig_shrink_sweep_vl2.png)

**動機(ユーザ仮説)**: §5.1 で「向きは滑らかに追えるが振幅が persistence に潰れる」とわかった。
**shrink(`vl2`=velocity を 0=persistence へ引く罰則)を弱めれば、CNN が本来捉えている量がもっと現れるのでは?**

**診断設計**: shrink を弱めると素 RMSE は振幅オーバーシュートで悪化しがちなので、**振幅と捉え度を分離**する量を出す:
`amp_ratio`=std(予測wander)/std(真wander)(振幅がどれだけ解放されたか)、`dir/level corr`(振幅に**不変**な形/level 向きの捉え度)、
`α*`=pooled eval 上で `persistence+α·(予測wander)` を最小化する単一ゲイン+`RMSE@α*`(=形が正しければ最適振幅で届く oracle 床。1自由度 oracle・実戦値ではない)。

**(a) `vl2` sweep(200井 stride6 20ep 4fold, base+geom+gr, persistence=15.73)**:

| vl2 | amp_ratio | dir_corr | level_corr | α* | RMSE@α*(Δ) | 素RMSE(Δ) |
|---|---|---|---|---|---|---|
| 5e-3(強) | 0.405 | 0.076 | 0.206 | 0.32 | 15.39(−0.34) | 16.90(+1.17) |
| 2e-3 | 0.478 | 0.115 | 0.219 | 0.31 | 15.36(−0.36) | 17.09(+1.36) |
| 5e-4 | 0.450 | 0.104 | 0.208 | 0.31 | 15.38(−0.35) | 17.00(+1.27) |
| 1e-4 | 0.441 | 0.100 | 0.203 | 0.32 | 15.40(−0.33) | 16.87(+1.14) |
| **0(無)** | **0.451** | 0.099 | 0.203 | 0.31 | 15.40(−0.33) | 16.89(+1.16) |

→ **全捉え度メトリクスが sweep 全域でフラット**。`vl2` を完全に切っても amp_ratio は 0.40→0.45(1.0 に程遠い)、
dir/level corr・α*・RMSE@α* は不変。**shrink は律速ではなかった**。

**★ なぜ動かないか = MSE 損失が自己 shrink する**: 弱相関の推定では MSE 最適な出力振幅は最初から相関分まで縮む
(Wiener/平均回帰)。`vl2` はその上の冗長な罰則にすぎず、外しても何も解放されない。
しかも CNN 自身の 0.45 振幅すら**過剰**で、最適ゲイン α*≈0.31 は「出力を 0.31 倍に縮めろ」=実効振幅は真の ~0.14 倍。

**(b) 完全解放 confirming run(vl2=0 **かつ** tv_lambda=0 **かつ** head_init=0.3、初期から振幅を持たせ全正則化を撤去)**:

| 条件 | amp_ratio | dir_corr | level_corr | α* | RMSE@α*(Δ) | 素RMSE(Δ) |
|---|---|---|---|---|---|---|
| 自己shrink(vl2=0,tv=1e-3,init小) | 0.451 | 0.099 | **0.203** | **0.31** | **15.40(−0.33)** | 16.89(+1.16) |
| **完全解放**(tv=0,init=0.3) | **0.616** | 0.184 | **0.122** | **0.11** | **15.64(−0.09)** | **20.45(+4.72)** |

→ **「解放が足りなかった」説を最終棄却**。最大限解放すると振幅は確かに増える(0.45→0.62)が、**増えた分はノイズ**:
素 RMSE は 20.5 に暴走(Δ+4.7、積分の誤差蓄積)、**oracle 床 RMSE@α* がむしろ悪化(15.40→15.64)**、
**level 信号は劣化(0.20→0.12)**、**α* は 0.11 に崩落**(=「この出力は 11% しか信用するな」)。
dir_corr だけ 0.18 に上がるが、これは局所 GR の細かい揺れに過学習しただけ([fig_pred_unleashed.png](fig_pred_unleashed.png): 青が真を超えて大きく振れ発散)。
12井の解放↔正則化比較= [fig_unleashed_examples.png](fig_unleashed_examples.png)([viz_unleashed.py](viz_unleashed.py)):
青(解放)は数十ft規模で大きく動くが per-well RMSE は persistence を大きく超える井が多く、真(赤)の鋭い wander と位相も振幅も合わずオーバーシュート/発散。緑(正則化)の控えめな滑らかドリフトの方が真に近い、が全パネルで一貫。

**★ 主結論(ユーザ質問への直接の答え)**: **shrink を弱めても CNN の「捉え度」は増えない。むしろ減る。**
- 弱めの shrink(vl2 sweep): MSE 自己 shrink により何も変わらない。
- 最大限の解放(正則化全撤去+大初期化): 振幅は増えるが**全部ノイズ**(oracle 床も level も α* も悪化、素 RMSE 暴走)。
- **正則化版こそが実信号の捉えに最適**だった。shrink は「隠れた捉えを潰していた」のではなく、**ノイズを正しく抑えていた**。
- CNN が真に捉える量は**小さく固定**: level_corr≈0.20(向きは当てている目安 0.2 ちょうど、exp088 手作り 0.43 には未達)、
  最良でも oracle Δ≈−0.34ft(=形を最適振幅で通しても persistence を 0.34ft しか割れない)。
- **壁は shrink ではなく信号そのもの**(exp066–088 prior の再確証)。[fig_pred_selfshrunk.png](fig_pred_selfshrunk.png)=滑らかに向きを追う良挙動 vs [fig_pred_unleashed.png](fig_pred_unleashed.png)=解放したら発散、の対比が全て。

**含意**: standalone での増幅は筋が悪い(α*<1 が「振幅を上げるな」と証明済)。価値があるとすれば §4 Phase 3 =
**level_corr≈0.2 の向き信号を、振幅は幾何 level アンカーに任せて stack 特徴として渡す**角度のみ(採否は 773 フル + 対 stack 直交性)。

---

## 6. ★ Kaggle 投入規律 & 棄却基準(honest)

- **ローカル先行**: Phase 0–2 は exp042 venv(torch2.12+MPS)で完結。**Kaggle は Phase 1/2 でローカル GO が出た場合のみ**(確定値・本番学習)。
  exp088 が「**CNN学習に Kaggle 計算を投じる根拠なし**(Δ−0.56<基準−1.0)」と結論済 → **exp089 はこれを覆すローカル根拠
  (marginal_GR>0.3 or 向きcorr>0.2 かつ standalone Δ<−0.5、または Phase 3 で stack OOF<8.258)を先に出してからでないと Kaggle に行かない**。
- **最大リスク = 情報不在(prior 上ほぼ確実)**: 評価ゾーンに縦GR profile が無い(exp080)/ GR は WHICH を説明しない(exp066-070)。
  typewell を外しても correspondence 壁を迂回するだけで、この深い壁は残る。
- **「画像で正解が良く重なる」への注意**(exp079/083/084): その重なりは good 井 or 真TVTを置いた図で見える幻。
  **「正解が重なる」≠「正解が一意に最尤」**。§3 の向きcorr/marginal が直接の反証テスト。
- **棄却基準**: Phase 1/2 で marginal_GR≈0 かつ 向きcorr≈0 → **GR-only seq2seq は棄却**(exp070 を系列CNNで確証, Kaggle に進まない)。
  Phase 3 で stack 直交性/improvement なし → 全面棄却。
- **撤退しても得るもの**: (a) exp070(tabular)の結論が**系列CNN・typewell無し・多スケール形状**でも成り立つかの確証/反証、
  (b) exp088 の向き信号(corr0.43)を**学習で・stack 特徴として**使えるかの判定、(c) memory の壁の強化。**安価に決着する設計**。

---

## 7. 参考(関連 exp / memory)
- 母体ローダ: [exp077](../exp077/README.md)(`load_ctx`)/ [exp042](../exp042/README.md)・[exp043](../exp043/README.md)(CNN-SDF, ただし typewell 使用)。
- GR の限界(本 exp が系列CNNで再検証する相手): [exp066](../exp066/README.md)–[exp070](../exp070/README.md)(GR は WHICH≈0, tabular GR-only≈persistence)/ [exp073](../exp073/README.md)/[exp074](../exp074/README.md)(correspondence 壁)。
- 情報不在の物理: [exp080](../exp080/README.md)(評価ゾーン=横方向不均質, 縦未サンプル)。
- 弱信号の実在(本 exp が学習で狙う相手): [exp088](../exp088/README.md)(アンカー付きモメンタムで向きcorr0.43)/ [exp087](../exp087/README.md)(TVT≈MD線形)。
- 勝ち筋(level=幾何)と stack: [exp070](../exp070/README.md)(geom 13.0)/ [exp075](../exp075/README.md)(stack 8.258)/ [exp085](../exp085/README.md)(blend weight 0=「特徴として」は未検証)。
- memory: [[gr-registration-standalone-ceiling]] / [[exp066-which-is-geometry-not-gr]] / [[exp073-gr-match-ceiling]] / [[exp074-spike-only-matching]] / [[exp087-eval-tvt-is-linear-in-md]]。
```
