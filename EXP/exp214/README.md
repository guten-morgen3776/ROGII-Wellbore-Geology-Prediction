# exp214 — なぜ「純GR WARP(exp204/207)」はそこそこ効くのか — モデル/特徴の比較調査

## 問い(ユーザ)

> exp207 の U2Net(WARP)は、単体ではほとんど意味をなさなかった GR 系統しか使っていないように見えるのに、
> そこそこ(~11.3ft)出せている。何が良かったのか? 過去にも GR を ML に入れる実験はやっていたはず。
> モデル・特徴の観点で比較調査せよ。

## ★結論(先に): 「GRが効いた」でも「幾何が主」でもなく、**幾何×GR のシナジー**

**GR 単独はほぼ無力(15.64≈flat)、幾何単独も弱い(14.15)。両方揃って初めて 11.31 に届く**
(= 交互作用 −2.31ft が主項)。しかもそれは **シーケンス CNN でのみ発現**する(同一入力の
point-wise HGB は 14.74=シナジー無し)。物理的には **幾何(z_rel+persistence アンカー)が"今おおよそ
どこか"の粗い位置を与え、GR が"型井 GR-TVT への系列登録"で精密に締める** = ジオステアリングそのもの。
過去の GR-in-ML は GR を点特徴(importance≈0)や剛体マッチ(aliased 天井12.8-13/15.35)で使い、
**この幾何×GR登録シナジーをシーケンスで作れなかった**。typewell ruler(−0.26)も cumsum(むしろ幾何を
+0.88悪化)も脇役。standalone 11.31 は依然 HGB+cross-well(10.41)/PF(10.72)/full-U2Net(10.18)より弱く、
**WARP の真価は精度でなく PF からの異手法脱相関(blend −1.6)**。

---

## 前提の訂正: WARP は「GR だけ」ではない(コード実測)

- 入力 = **GR系 7ch**(hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd) + **自坑井の軌道幾何 8ch**
  (z_rel=Z−last_Z, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth) + **typewell ruler**(型井 GR–TVT
  曲線を cross-attention の key/value に)。
- target = **per-ft の dTVT 増分**を予測 → **last known TVT を起点に cumsum 積分**。full-U2Net(exp140)・
  HGB(exp075/102)も delta-from-last_tvt は共通だが、**増分の cumsum 積分は WARP 固有**。

## ★特徴の観点: 完全な帰属分解(5-fold 100ep honest OOF, raw, `train_ablation.py`)

集計 flat=15.9099✓(=exp001)。exp140 と同一 recovered_fold。図 `figA_warp_attribution.png` / `figD_synergy.png`。

| config | 入力 | pooled RMSE | Δ vs flat | 追加要素の寄与 |
|---|---|---|---|---|
| flat persistence | — | 15.9099 | — | — |
| **gr-only** | GR7ch + ruler(幾何無) | **15.6444** | −0.27 | **GR単独 ≈ ほぼ無力** |
| **geom-only** | 幾何8ch(cumsum有, GR無) | **14.1487** | −1.76 | 幾何単独(弱い) |
| geom_direct | 幾何8ch(**cumsum無**, GR無) | **13.2646** | −2.65 | ★cumsum を外すと幾何は **−0.88改善** |
| **all_notw** | 幾何+生GR7ch(ruler無) | **11.5705** | **−4.34** | +生GRch = **−2.58(シナジー)** |
| **full(=exp207)** | 幾何+生GR+ruler | **11.3089** | −4.60 | +typewell ruler = **−0.26のみ** |

### 分解から読める4点

1. **★シナジーが主(加法でない)**: 幾何単独 −1.76 + GR単独 −0.27 = 加算予測 **−2.03**。実測(both, all_notw)
   **−4.34** → **交互作用 −2.31 が最大項**。**どちらか片方では絶対に出ない**(`figD_synergy.png`)。
2. **★GR の寄与は"生GRch"が主(−2.58)、typewell ruler は脇役(−0.26)**。CNN が**生 GR wiggle を畳み込んで
   汎用 dGR→dTVT 応答([[exp101]])を学習し、幾何で位置を錨づけて登録**している。明示的 cross-attention
   ruler(型井 well-specific)は −0.26 の微修正のみ = exp204 40ep の ruler −0.42 と同オーダーで整合。
3. **★cumsum 積分はレバーでない(むしろ幾何に有害)**: geom_direct(13.26) < geom cumsum(14.15) で **−0.88**。
   exp204 writeup の「well-conditioned cumsum が肝」は**過大**。full-U2Net(exp140)が direct-delta(cumsum無)で
   10.18 を出すのと整合。WARP の力は積分の連続性事前でなく **シーケンス文脈 × 特徴シナジー**。
   (注: これは幾何単独での測定。GR併用時の cumsum 寄与は all_direct 未実行で未測定だが、exp140 が
    direct-delta で最良ゆえ cumsum は非本質と判断。)
4. **GR 単独(幾何無)は ruler+積分+シーケンスを総動員してもほぼ flat**(15.64, Δ−0.27) = **GR には
   絶対 level/位置を出す力が無い**(exp002/073/101/153 の壁の再確認)。効くのは幾何と組んだ時だけ。

## ★モデルの観点: 同じ入力でも point-wise では無力 — シナジーはシーケンスでのみ発現

WARP と**完全同一の自坑井特徴**を point-wise HGB(target=Δ, honest 773井 OOF, `hgb_ablation.py`)に投入:

| 入力 | point-wise HGB | sequence WARP(ruler無) | アーキ差 |
|---|---|---|---|
| GR 7ch | 15.998(flat未満) | 15.64(gr-only) | ~同じ(−0.35) |
| 幾何 8ch | 14.84 | 14.15(geom-only) | わずか(−0.69) |
| **幾何+GR 15ch** | **14.74** | **11.57(all_notw)** | **★−3.17** |

- **幾何のみ/GRのみでは HGB≈WARP**(アーキ差 小)。**両方揃った時だけシーケンスアーキが −3.17 の大差**を生む
  = **シナジーはシーケンスでのみ発現**(point-wise は幾何と GR を独立点特徴として扱い登録を作れない)。
- fold0 permutation importance: **z_rel=6.579 突出、GR全7本≤0.015**(生 hgr=0.0002)= exp075「GR importance≈0」を
  独立再現。**GR を"点特徴"として見れば依然無力**。効くのは"系列登録"として使った時だけ。図 `figB_model_perspective.png`。

## 歴史比較 + 敵対検証(17エージェント workflow, `history_comparison.md`)

- **matching/registration(exp002/073/078/083/088)**: 自坑井 GR を型井 GR(TVT)へ剛体/DTW/PF で合わせるのみ。
  絶対 level が aliased(dominance≈1.10)。best は **exp088 momentum grid-PF 15.35ft**(persistence −0.56)。
  ★**exp088 は WARP の最近縁**(速度状態 iⱼ=iⱼ₋₁+v = dTVT を cumsum積分)だが**幾何が無い**ため 15.35 止まり
  = 本 exp の **gr-only 15.64 と一致**(GR+積分だけでは幾何が無いと無力)。
- **point-wise HGB(exp075)**: 10.41 は **cross-well 近傍幾何**(tvt_dense50_d/pf_ancc_delta/geom_drift_o)由来で
  自坑井 GR は importance≈0。**自坑井のみの HGB は 14.7-16**(上表)。10.41 と WARP を比べるのは不公平。
- 自説の敵対検証で当初仮説を精緻化: **C1「WARPは実質GRを使わない」不支持**(40ep −0.42 は撤回値・本 exp が
  収束で決着=実は幾何×GRシナジー)/**C3「GRは原理的にlevel不可」不支持**(exp143 likpf が between-level 0.80回収)/
  **C2(anchor共通/cumsum固有)・C4(HGB10.41はcross-well前提)・C5(価値=PF脱相関−1.6)支持**。

## 価値の観点: standalone は最弱、真価は脱相関

standalone 11.31 は full-U2Net(10.18)/HGB+cross-well(10.41)/PF(10.72)より**弱い**。WARP の存在価値は
精度でなく **PF 族 corr 床0.88 を破る異手法脱相関**(full: corr 0.378, PF×WARP blend **−1.60**, P=1.0)。
各 config の PF 相関/blend は `figC_pf_decorrelation.png`(全 config で corr~0.40-0.43=どれも良い脱相関相手だが、
blend 利得は standalone が強い full が最大 −1.60)。

## ユーザの問いへの答え(確定版)

**「GR系統しか使っていないのに効く」は誤解**。GR 単独は無力(gr-only 15.64≈flat)、幾何単独も弱い(14.15)。
WARP の そこそこ精度は、**自坑井幾何(粗い位置+persistence アンカー)× GR(型井への系列登録=dGR→dTVT)の
シナジー(交互作用 −2.31)** で、これは **シーケンス CNN でのみ発現**する(point-wise HGB は 14.74=シナジー無し)。
過去の GR-in-ML は GR を点特徴(importance≈0)や剛体マッチ(aliased 天井)で使い、**この幾何×GR登録シナジーを
作れなかった**。typewell ruler(−0.26)も cumsum(非本質・むしろ幾何に有害)も脇役。standalone 精度は最弱で、
WARP の実利は **PF からの異手法脱相関(−1.6)**。

## ファイル

- `hgb_ablation.py` → `res_hgb.json` … 同一自坑井 G/R/G+R を point-wise HGB(honest OOF)+ permutation importance。
- `train_ablation.py` … exp204 特徴キャッシュのチャネル subset(geom/gr/all)を exp207 の train_fold で WARP
  honest 5-fold 学習(`--direct` で cumsum 無)。重み保存先を exp214 に付替(exp207 破壊せず)。
- `warp_direct.py` … cumsum 積分を外した WARP 変種(direct-delta)。
- `run_ablations.sh`/`run_resume.sh` … 収束ablation ランナ(全完了)。
- `make_figs.py` → `figA`(帰属ラダー)/`figB`(モデル観点)/`figC`(PF脱相関)/`figD`(シナジー)。
- `res_{geom,gr,all_notw,geom_direct}.json` / `oof_*.npz` … 各 config の 5-fold pooled 結果。
- `history_comparison.md/json` … 歴史的 GR-in-ML の構造化比較 + 敵対検証 verdict。

## 付録: 過去の 1D CNN 予測実験との違い(コードから読める範囲のみ, 追加学習なし)

WARP(exp204/207)自体が 1D CNN(SCA-U2Net)。過去にも 1D CNN で TVT を予測した実験が複数あり、
コードを読むと **WARP は新機構でなく、過去の CNN 群の"部品の組合せ"** であることが分かる。

| exp | backbone(コード) | 入力特徴 | ★target/予測写像 | typewell | WARP との差(コードから) |
|---|---|---|---|---|---|
| **exp089** [tcn.py](../exp089/tcn.py) | dilated **TCN**(ResBlock×8, dil 1..128, 非因果) | base(md_from_ps/known_mask/tvt_input_rel)+**GR**(zスコア+多スケールΔGR σ2/8/32)+**geom**(z_rel/dz_dMD/x_rel/y_rel) | ★**velocity(per-step ΔTVT)→PSから cumsum 積分**([tcn.py:55 `integrate`](../exp089/tcn.py#L55))。head小初期化=persistence開始 | **無** | ★**WARP と機構ほぼ同一**(velocity+cumsum+persistence init+GR+geom)。差= backbone(TCN vs U2Net, [[exp205]]でU2Net>TCN)/typewell無/**粗視化MD(block_mean)**。exp089の主目的=marginal GR測定=**exp214 の geom/gr 分解の前身**(粗い版) |
| **exp123** [tcn.py](../exp123/tcn.py) | exp089 と同 TCN | exp089 と同(base/gr/geom) | ★**pos(=Z+TVT)を velocity cumsum + 運動モデル傾き**、pos→TVT は真Z減算 | 無 | velocity-cumsum は同じだが **target が pos化**。→ NO-GO(flat-TVT に大敗, [[exp123]])。**WARP は dTVT(flat-TVT尊重)が正しいと実証** |
| **exp129** [rogii_tcn_training_exp129.py](../exp129/rogii_tcn_training_exp129.py) | **SymmConv**(対称 dilated conv)TCN | C_IN=5(GR/ANCC/Z/TVT_input埋め/TVT_mask+MD) | ★**残差空間(TVT−last_tvt)** + **RevIN**(per-well 既知ゾーン統計で正規化) | 無(ANCC=型井相関を特徴に) | **cumsum なし**(直接残差回帰)。差= level 処理を **RevIN(既知ゾーン平均/分散で正規化)** で行う点。★exp129の教訓=RevIN を**評価ゾーン統計**で取るとリーク(0予測で真平均回収) |
| **exp137/140** [model.py](../exp140/src/model.py) | **SCA-U2Net**(=WARP と同 backbone, 6段+SAM/CAM+deep-sup 6 side) | **56ch**(GR+幾何+**PF/likpf/beam/dtw/地層=cross-well強特徴**) | ★**direct-delta**(delta=TVT−last_tvt を直接回帰, [train.py:175 `ensemble_delta+last_tvt`](../exp140/src/train.py#L175)) | 無(型井は特徴に畳込) | ★**backbone 完全同一**。差= (a)特徴が **56ch強特徴 vs 15ch純GR**、(b)**direct-delta vs cumsum増分**。→ 10.18(WARP 11.31 より強い=exp214 の「強さは特徴由来・cumsum非本質」を裏づけ) |
| **exp049** [exp049_v1b_cv.py](../exp049/exp049_v1b_cv.py) | **Branch1D/BiEncoder**(Conv1d dil 1/2/4/8) | 生GR(zスコア) | ★**回帰でなく**: 対照学習埋め込み→**コストボリューム→Viterbi デコード** | 型井GRを対照ペアに | **CNN の使い方が別系統**(seq2seq 回帰でなく GR マッチの学習コスト計算) |
| **exp060** [cost_volume_sdf.py](../exp060/cost_volume_sdf.py) | Siamese **GRDescriptor**(Conv1d)+ UNet-SDF | 型井/横坑GR→記述子 + 21ch panel | ★**コサインコストボリューム→UNet-SDF** | Siamese 記述子で型井とマッチ | 同上(matching/SDF系)。exp060の教訓=「plain UNet-SDF は persistence(条件付き平均)に潰れる→match と decode を分離せよ」 |

### コードから言える WARP との違い(要約)

1. **機構(velocity+cumsum+persistence init)は WARP 固有でない**: exp089/exp123 が既に実装済。WARP の新規性は
   **(a) backbone を SCA-U2Net(deep-sup)に**、**(b) typewell cross-attention を明示追加**、**(c) 粗視化せず 1ft 全解像度**、
   **(d) 100ep 収束**([[exp207]])した点だけ。exp214 の分解では (b)ruler は −0.26、cumsum はむしろ幾何に有害 = **機構の差は
   ほぼ効かず、効くのは幾何×GR シナジー**。
2. **target パラメータ化の系譜**: pos-cumsum(exp123, NO-GO) → dTVT-cumsum(exp089/WARP) → direct-delta(exp140/exp129)。
   exp214 の geom_direct(13.26<geom 14.15)は **direct 系(exp140/129)の方が良い**ことを純GR側でも再確認。
3. **CNN の2系統**: ①**seq2seq 回帰**(exp089/123/129/140/WARP=特徴→TVT を直接出力) vs ②**cost-volume/matching**
   (exp049/060=CNN で GR 記述子→明示コスト→デコード)。WARP は①。②は「GR 登録を学習でなく計算」する路線で、
   exp214 が示した「登録シナジー」を明示コストで作る発想(だが標準は persistence 潰れ, exp060)。
4. **最強 CNN は exp140(10.18, direct-delta + 56ch強特徴)**で、WARP(11.31)より上。これは exp214 結論
   「WARP の強さはアーキでなく特徴シナジー、standalone は最弱」と整合。

## 結論

- **特徴(確定)**: WARP の精度は **幾何×GR のシナジー(交互作用 −2.31)**。GR単独 15.64(≈flat)/幾何単独 14.15/
  両方 11.31。GR の寄与は**生GRch(−2.58)が主・typewell ruler は −0.26**。**cumsum は非レバー**(geom で −0.88 有害)。
- **モデル(確定)**: シナジーは **シーケンス CNN でのみ発現**(同一入力 point-wise HGB 14.74 vs WARP 11.57 = −3.17)。
  GR は"点特徴"では無力(importance≈0=exp075再現)、"系列登録"として使えたときだけ効く。exp088(GRマッチ+cumsum,
  幾何無)が 15.35 止まり=幾何が無いと登録シナジーは立たない。
- **価値(確定)**: standalone は最弱、真価は **PF からの異手法脱相関(−1.6)**。
- **当初仮説の変遷**: 「幾何が主(GR無視可)」(exp204 40ep の誤帰属)→「GR が主」(fold0 の一時解釈)→
  **確定=幾何×GR シナジー**(収束5-fold で決着)。honest CV を収束・5-fold・チャネル単離で測って初めて正体が判明した。
