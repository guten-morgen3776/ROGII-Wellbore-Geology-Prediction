# exp194 — exp178 balanced の per-well ブレンド(gate / ridge / ML)

> ユーザ依頼(2026-07-07): CV-LB 総合で最良の **exp178 balanced**(PF exp169C ⊕ HGB exp170 ⊕ CNN exp176
> + projection の線型結合)を、**well ごとにブレンドすればより良くなるはず**。何かしらの gate / ridge / ML で
> well ごとの最適 blend を定める方法を模索。実装は exp194。

## TL;DR(結論)

**per-well ブレンドは honest CV で global 固定ブレンドを超えない**(leak-free typewell 5-fold OOF)。
4 モデル族(ridge honest-objective / binned / exp168-rescue-gate / diffuse GBDT stacker)+ 敵対 6 攻撃を
総当たりしたが、**global affine の壁 raw 8.1551 / +proj 7.9938 を割るものは無い**。

- **機序**: per-well 最適重みは **その井の残差実現(空間 pure-nugget=井固有 level offset)の関数**であって、
  leak-free 特徴(arm 不一致・幾何)の関数ではない。in-sample oracle は raw 6.79 まで下がる(巨大 headroom)が、
  **その gain は 5-fold OOF では 1 点も回収できない**。ridge(厳密に metric を最小化する線型 per-well 写像)は
  λ→∞(=global)で最良、per-well 逸脱するほど**単調悪化**=学習可能な per-well 信号がゼロである事の証拠。
- これは **exp168 の結論②「per-well routing は raw CV で global 固定ブレンドを超えない」**の exp178 3アーム版再演。
  深い先行知見と整合: 井固有 offset は空間 pure-nugget & GR 不可視([[exp029]]/[[exp153]])、leak-free 井選択は
  ~0% 回収([[exp188]]/[[exp189]])。

- **唯一の CV レバーは per-well ではなく global の重み**: CV 最適 global affine(0.125/0.679/0.292/−0.096, **hgb 寄せ**)
  は proj **7.9938** で balanced(8.0779)を −0.084 上回る。**だがこれは exp178 の private_safe の轍**
  (CV 最良 7.987 なのに public LB 最悪 8.342)=hgb は UK spatial 楽観で **LB 不利(2軸, [[exp175]])**。
  exp178 balanced が pf 寄せ(LB-favorable)を選んだのは意図的で、CV を下げる=LB を犠牲にする方向。

**→ per-well ブレンドで global の CV-壁(7.9938)を割る余地は無い(NO-GO, 堅牢)。**
**唯一の実利は exp168 型の downside 保護救済(M1)**: balanced を 8.0779→**8.0331**(proj)へ、mean pf=0.35 を保ち易井も助けつつ改善
(per-well 付加価値 −0.024)。ただし per-well 分は thin-tail(top10=218%)=exp168 と同型の「downside 保護つき賭け」
(exp168 は LB−0.028 で転移した前例あり)。壁を割る「真の per-well 勝ち」ではない。

## 土台(再利用 exp178 + exp168)

- **3アーム + pers を per-well 残差 Gram G(773,4,4)** に集約(`blend178.assemble_arms/build_gram`, exp034 canonical
  3,783,989点)。per-well 重み w(773,4)の honest CV は `wᵀG_well w` の pooled RMSE で **PF/CNN 再実行ゼロ**(exp168 と同じ leak-free Gram トリック)。
- ARM = [pf, hgb, cnn, pers]。**pers は delta=0 のダミー**(残差=−target なので Σw=1 を保ちつつ実3アームの重み和>1=de-shrink にできる bookkeeping)。
- **fold** = exp166 per_well.csv の typewell 5-fold(gate を nested OOF で honest 評価)。
- **leak-free 特徴**(真値非依存): arm 不一致 `dis_ab=√((g_aa+g_bb−2g_ab)/n)`(pf-hgb/pf-cnn/hgb-cnn)、`spread3`、
  幾何(n_eval, md_span, |dz|平均, dz_std)。`rms_a`(自己RMS)は真値含むので gate 入力から除外。

## 天井とベースライン(raw Gram, projection 前)— `ceilings194.py`

| | raw CV | +proj CV |
|---|---|---|
| pf / cnn / hgb 単体 | 9.778 / 9.259 / 8.428 | — |
| exp178 balanced(fixed, LB-deploy) | 8.2575 | **8.0779** |
| global optimal convex(3-arm ≥0) | 8.4024 | — |
| **global optimal affine(CV最適, hgb寄せ)** | 8.1118 | **7.9492**(in-sample)|
| global affine **5-fold OOF(壁)** | **8.1551** | **7.9938** |
| oracle per-well convex(in-sample 天井) | **6.7896** | 6.9478 |
| oracle best-single-arm routing | 6.9117 | — |

- **headroom は巨大**(壁 8.155 → in-sample oracle 6.79)だが in-sample(4自由度/井を各井 ~4900 点に fit)=過学習上限。
- oracle の gain は比較的 **diffuse**(top10井=約19-27%, 696/773井が改善)。exp124 の thin-tail 破滅(top10=97%)とは異質。
  だが diffuse でも **leak-free では回収不能**(下記)。

## per-well モデルの honest 5-fold OOF — `gate194.py`

| model | best raw OOF | +proj | vs 壁(8.1551) |
|---|---|---|---|
| **global affine OOF(壁)** | **8.1551** | **7.9938** | — |
| (R) ridge honest-objective | 8.1551(λ→∞)| 7.9939 | ±0(逸脱で単調悪化 →8.45) |
| (B) binned(dis_hgb_cnn, K3) | 8.1655 | 8.0018 | +0.010 |
| (G) rescue gate exp168式(α=0.1) | 8.1609 | — | +0.006(発火≈0=壁)|
| (H) diffuse GBDT stacker | 8.3236 | — | +0.169(easy井 harm +0.19)|

- **ridge が決定的**: leak-free 特徴からの per-well 重みの**厳密に最適な線型写像**を metric 直接最小化で解いても、
  λ→∞(全井共通=壁)が最良で、per-well 逸脱を許すほど OOF は単調に悪化。**per-well 方向に学習可能な情報が無い**。
- binned / gate は壁に貼り付く(≈no-op)。GBDT は easy 井を壊して悪化(exp124「gate は diffuse に保て」の再現)。

## 敵対検証(workflow `exp194-attack-wall`, 6 独立攻撃 + 独立監査 + completeness critic)

> **目的**: 「NO-GO」を独断で断定しない(feedback: thin-tail は分散/上位の芽を潰すな)。独立エージェントが
> 別手法・別特徴で壁 8.1551 を割りに行き、全滅なら NO-GO が堅い。ハーネスの leak/バグも独立再現で監査。

**6 攻撃(全て honest nested typewell 5-fold)**: どれも壁を transferable な差で割れず。

| 攻撃 | best honest OOF | 判定 |
|---|---|---|
| a1 rich-65特徴 + ridge/MLP/ElasticNet | 8.1736(+0.019)| NO-GO。特徴を増やすと holdout-tune で thin-tail 谷に落ちるだけ(top10=314%, 398井 harm)|
| a2 kNN local-affine | 8.1192(fixed)/ 8.1597(honest wide-grid, +0.005)| NO-GO。fixed 8.12 は holdout-tune の thin-tail(top10=112%, 381井 harm, easy 63% bulk +0.037 harm)|
| a3 per-well de-shrink only | 8.1509(壁上のノイズ)| NO-GO。壁は内点最適 → de-shrink 方向の勾配=0。oracle s std0.60 だが leak-free R²=−0.13 |
| a4 confidence 逆不一致 | 8.1696(+0.015)| NO-GO。**信頼方向が逆**=外れarmを下げると悪化(外れarmの脱相関誤差が必要)|
| a5 balanced-center rescue | 8.1551(=壁)| NO-GO(壁越えず)だが**deploy 実利あり**=下記 M1 |
| a6 softmax router + collapse検知 | 8.1474(唯一 raw<壁)| **REFUTED**。honest nested=8.2241(+0.069)、1井=gain 75%, 761/773井 harm |

**独立監査(from-scratch)**: arms178.npz から Gram を独立再構成=**bit 一致**(max\|diff\|=0)、自作 affine solver で壁 **8.1551 再現**、
pers=15.9099=exp001 公式 CV(集計は真の 773 pooled CV)。**harness_sound=TRUE / any_real_winner=FALSE**。
**hard な truth-leak はゼロ**=全 sub-wall 数値は「hyperparameter を outer-OOF で選ぶ soft holdout-tuning + 発散井 thin-tail 分散」。

**completeness critic**: **nogo_robust=TRUE**。全攻撃が共有した弱点(arm 不一致+基本幾何のみ)を突くため、**生データから 18 新 leak-free
チャネル**(pre-PS 型井GRフィット品質 / eval GR テクスチャ・autocorr / EGFDL 構造dip・曲率 / dogleg / 層厚)を engineer → **全て DEAD**
(oracle 重み偏差との max\|corr\|=0.119, honest nested ridge は壁+0.048 のまま)。**唯一の未検 SIGN 機序 = pre-PS per-arm 誤差 persistence**
(各 arm の既知 pre-PS 誤差を per-well confidence に。arm を pre-PS 再走する必要=本 exp 範囲外、[[exp131]] 弱陽性だが [[exp134]]/[[exp154]]
の PS-anchor + nugget 非転移で likely dead)。

**機序(全攻撃の収束結論)**: leak-free 特徴(不一致・幾何・GR・構造)は per-well の**難易度**(global affine が既に hgb=0.679 で価格付け済のスカラー)を
符号化するが、**「どの arm がその井で正しいか」= 最適重み偏差の符号**の情報を持たない。符号は各井の**実現 level-offset**(空間 pure-nugget & GR 不可視,
[[exp029]]/[[exp153]])が決め、leak-free では回収不能([[exp188]]/[[exp189]])。

## ★deploy 実利: M1(balanced-centered per-well rescue)— `verify_m1.py`

**per-well は壁を割れないが、exp178 balanced の deploy アンカーを LB-safe に改善する余地はある**(exp168 型 downside 保護)。
M1 = `w=(1−g)·balanced + g·wall`, `g=clip(α(z−τ))`(z=arm 不一致)=**高不一致井だけ hgb-heavy 壁へ寄せ、易井は balanced 維持**。

| | honest raw | +proj | mean pf | easy harm | 転移診断 |
|---|---|---|---|---|---|
| exp178 balanced(現行 deploy) | 8.2575 | 8.0779 | 0.374 | — | LB 8.014(実測)|
| **M1 honest nested** | 8.2061 | **8.0331** | **0.349** | **−0.034(易井を助ける)** | top10=218% だが 61井 harm/P(imp\|grp)=72% |
| 同 pf の GLOBAL 補間(per-well 無)| 8.2333 | 8.0568 | 0.349 | −0.016 | per-well なしの公正 baseline |
| global 壁(hgb寄せ, CV最適)| 8.1551 | 7.9938 | 0.126 | — | **private_safe 轍=LB 不利**(2軸)|

- **M1 の per-well 付加価値 = M1 − 同 pf の GLOBAL 補間 = −0.027 raw / −0.024 proj**。=同じ LB-safety(pf=0.35)で per-well が **frontier の下**に出る(図③★)。
- 機序は **exp168 と同型**: 壁を割るのでなく、balanced を保ちつつ発散井だけ救済 → 易井 no-harm(むしろ −0.034 助)。だが per-well 分は **thin-tail**(top10=218%)。
- **判断**: exp168 は同種の thin-tail 救済が **LB −0.028 で転移**した(易井保護で downside-protected)。M1 も同じ downside 保護型なので **転移の見込みはあるが thin-tail 賭け**(P(imp\|grp)=72%)。
  ⚠M1 の proj 改善 −0.045 のうち **約 −0.021 は「壁へ global に寄せた分」=hgb 方向=public LB では不利になりうる**(2軸 [[exp175]]/[[exp178]] private_safe)。純 per-well 分(−0.024)のみが LB-safe な旨味。

## ファイル

- `lib194.py` … 土台(arms/Gram/fold/geom/leak-free特徴 + affine QP)。exp178 blend178 / exp094 postproc 再利用。
- `ceilings194.py` … 天井 & ベースライン(global 最適 vs per-well oracle, gain 集中度)→ `ceilings.npz`。
- `gate194.py` … per-well gate/ML の honest 5-fold OOF(ridge / binned / rescue-gate / GBDT)→ `gate_oof.npz`。
- `dump_cache.py` … 攻撃エージェント用共有キャッシュ `cache194.npz`。
- `wf_attack.js` / `attacks/` … 敵対 workflow のスクリプトと各攻撃の実装(a1..a6 + 監査 + critic)。
- `verify_m1.py` … ★M1(balanced-centered rescue)の deploy 価値を「同 pf の global 補間」と突き合わせ検証 → `verify_m1.npz`。
- `make_figs194.py` → `fig_exp194.png`(① 梯子 / ② ridge λ / ③ deploy frontier+M1 / ④ gain 集中)。
