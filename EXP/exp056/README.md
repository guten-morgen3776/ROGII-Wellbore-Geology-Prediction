# exp056 — PF×offset-KNN ブレンドで「ベクトル和(外挿度 R)」を特徴に使えるか

> 依頼(ユーザー, exp041 の PF×offset アンサンブルの文脈): ブレンド時に exp055 のベクトル和を特徴量に使うのはどうか。まず
> **(Q1)** KNN-offset と PF はどの程度補完的か(KNN が弱い時に PF が強いか)、**(Q2)** その補完性の指標に **ベクトル和 R** が使えそうか、を検証。

```bash
EXP/exp008/.venv/bin/python EXP/exp056/exp056_analyze.py   # exp056_report.txt + fig1..5
```

データは全て既存キャッシュの結合(leak-free, 全773井, per-eval-point 378万点):
exp034_components.npz(`sel_delta`=selector-PF / `uk_delta`=offset-UK / `target`=真の偏差 / `sel_seed_std`)+
exp055_point.npz(`R_cloud`=ベクトル和 / h / gap, **exp034 と同一順序=検証済**)+ exp041/combiner_perwell.csv(整合性特徴・oracle重み)。
pooled で flat=15.910 / UK=10.641 / PF=10.586 を再現(集計健全性)。

---

## 結論(先に)

- **Q1: 補完性は強い ✓**。KNN-offset と PF の井別 RMSE は corr P+0.37 / **S+0.28**(=1から遠い→誤差が独立=補完的)、
  **KNN が最弱の四分位(193井)では 85% の井で PF が勝つ**(中央 +6.97ft)。逆も 77%。固定ブレンド 9.20 → **oracle 井別 7.17(−2.0ft)** の大きな余地。
  (※exp018 の ρ0.16 とは *apples-to-apples で Spearman+0.278 vs 0.156*。Pearson+0.367 は直接比較不可=指標も成分も別[raw PF/IDW vs refined selPF/UK]。いずれも補完性ありで結論不変。)
- **Q2: だが ベクトル和 R はゲートに使えない 🔴**。R は AUC(PFが良いか)=**0.527 ≈ 当てずっぽう**、honest holdout の R ゲートは固定より
  **悪化(+0.184)**。理由=**R は UK が弱い所を当てる(corr +0.17)が、同時に PF も弱い所と相関(corr +0.11)**=「両方が難しい井」を
  指すだけで**どちらが勝つかを判別しない**。判別できるのは **seed_std(PFの不安定軸, honest −0.089 改善)/ sel_uk_corr(予測整合性)**
  =exp041 の deployable(consistency-only −0.222)と同じ軸。**外挿度系(R/h/gap)は全て無力**。

→ **R をブレンド特徴に足す価値は無い**(exp041 が `cloud_onesided_R` を既に持ち consistency に何も足さなかった事実を機序で説明)。

---

## Q1 — KNN-offset と PF の補完性(fig1/fig2)

| 指標 | 値 |
|---|---|
| corr(rmse_uk, rmse_pf) | **+0.367**(P)/ +0.278(S) ← 1から遠い=誤差が独立=補完的 |
| pooled UK / PF / flat | 10.641 / 10.586 / 15.910 |
| best 固定 convex blend(w_uk=0.50) | 9.196 |
| 無制約2スカラ lin2(0.707·uk+0.627·pf) | 8.568 |
| **oracle 井別pick(leaky上限)** | **7.170**(blend から −2.03) |
| oracle 点別pick(下限) | 6.492 |

**rescue(一方が弱い井で相方は強いか)**:

| 層(四分位) | mean rmse | 相方 mean rmse | 相方が勝つ井 | 相方優位 中央 |
|---|---|---|---|---|
| UK(KNN)最弱 Q4(193井) | 16.48 | PF=10.56 | **85%** | +6.97ft |
| PF 最弱 Q4(193井) | 16.41 | UK=10.66 | 77% | +5.95ft |

→ **補完性は実在し大きい**(exp018「PF⊥KNN・KNNがPF破綻9/10を直す」を全773で定量再現。oracle余地 9.20→7.17)。
「KNN が弱い時 PF が強いか」= **概ね YES(85%)**。

## Q2 — ベクトル和 R はその補完性のゲートになるか(fig3/fig4/fig5)

### per-well: 各指標が「UKとPFどちらが良いか(adv=rmse_uk−rmse_pf)」を当てる力

| 指標 | corr(adv) | **AUC(PF良)** | corr(,rmse_uk) | corr(,rmse_pf) |
|---|---|---|---|---|
| **R(ベクトル和=外挿度)** | +0.048 | **0.527** | **+0.173** | **+0.108** |
| h(凸包距離) | +0.061 | 0.511 | +0.123 | +0.048 |
| gap(角ギャップ) | +0.052 | 0.534 | +0.205 | +0.132 |
| disagree_rms(整合性) | −0.081 | 0.503 | +0.489 | +0.541 |
| **\|sel_uk_corr\|(整合性)** | +0.216 | **0.617** | −0.027 | −0.259 |
| **seed_std(PF不確実)** | −0.223 | **0.375**(=UK寄0.625) | +0.173 | +0.402 |

- **★R が効かない機序**: R は `corr(,rmse_uk)=+0.17`(UKが弱い所=exp055 で確立)**だが `corr(,rmse_pf)=+0.11` も正**
  =**高R井は PF も弱い**(高Rは「孤立・端=一般的に難しい井」の代理でもある)。→ R は**両方が難しい井を指すだけで判別しない**
  → AUC 0.527 ≈ コイン。**h/gap も同様に無力**(外挿度系は全滅)。
- **判別できるのは弱さ軸が片方に固有な指標**: `seed_std`(PF固有の不安定=AUC 0.375 で UK優位を強く当てる)、
  `sel_uk_corr`(予測一致=PF優位 AUC 0.617)。**disagree_rms は corr(,rmse_uk)も(,rmse_pf)も大=「難しい井」検出器で方向は無い**。

### per-point(378万点)・井内demean

| 指標 | corr(生,adv) | corr(井内demean) | AUC(PF良) |
|---|---|---|---|
| R | +0.012 | +0.003 | 0.506 |
| disagree \|uk−pf\| | −0.082 | −0.107 | 0.521 |
| seed_std | −0.158 | −0.084 | 0.422 |

→ R は点別でも**ほぼ無情報**(井内demean +0.003)。

### honest typewell群 holdout(per-point convex blend を feature でゲート)

| ゲート特徴 | Δ vs 固定ブレンド | 判定 |
|---|---|---|
| **R** | **+0.184** | ✗ むしろ悪化 |
| disagree | +0.117 | ✗ 悪化 |
| **seed_std** | **−0.089** | ✓ 改善 |
| R+disagree | +0.172(≈R単独) | ✗ R は何も足さない |

→ **R ゲートは害**、改善するのは **seed_std**(PF弱さ軸)。R を disagree に足しても改善ゼロ(partial corr R|disagree=+0.063)。
(※Part C のベースは convex-w 固定 ~9.2 で lin2 8.57/exp041 combiner 8.40 より弱い。よって絶対値でなく**特徴の順位**=「seed_std>整合性≫R(=害)」が結論。
**強い lin2 ベースで再検でも R は依然+0.135 害・seed_std −0.057 改善**=R の評は不変。**seed_std の −0.089 は弱ベース相対の利得で exp041 を超える新レバーではない**
[exp041 は別ゲート(per-well GBDT+λ縮小)を lin2 8.618 上で測り seed_std単独−0.009飽和]=本 exp は **R をブレンドに足す価値が無い**ことのみ主張。)

## 機序のまとめ — なぜ補完性はあるのに R で掴めないか

- **2手法は直交した軸で壊れる**: UK は**外挿(R)**で弱り、PF は**aliasing/不安定(seed_std)**で弱る([[rogii-exp031-pf-hardness]])。
  この**直交性こそ補完性の源泉**(片方が苦手な所をもう片方が拾う)。
- だが**ブレンドのゲートには「今この井でどちらが負けているか」の判別**が要る。**seed_std は PF 固有の故障**を直接指すので判別でき、
  honest に効く。**R は「UKの外挿弱さ」を指すが、それは同時に一般的な井の難しさ(PFも弱る)と交絡**するので**判別に使えない**。
- = exp055「**R は誤差*場所*の鋭い診断だが*直せる/勝てる*かは別**」を、ブレンド選択という action で再確認。
  exp041 が `cloud_onesided_R` を 29特徴に含めても consistency-only に何も足さなかった事実の**機序的説明**。

## 敵対検証(5エージェント, `verify_workflow.js`)

alignment-leak / complementarity / R-gate-power / realizability / prior-consistency を独立検証 → **5/5 confirmed・実質的相違なし**:
①per-point結合は妥当(exp034 well==exp055 wid 全378万点一致・pooled 15.9099/10.6414/10.5862 再現・**全特徴⊥truth |corr|≤0.16=leak無**・oracle列a_star/b_star は dead-load で未使用)
②補完性 corr P+0.367/S+0.278・rescue 85%/+6.97ft 再現
③**R は両アームに同符号でロード**(rmse_uk+0.173/rmse_pf+0.108)→adv で相殺=AUC0.527 bootstrap CI[0.484,0.566]が0.5含む=コインと統計的に区別不能。seed_std/sel_uk_corr は非対称ロードで判別
④honest holdout 符号再現(R+0.184害/seed_std−0.089改善)・強lin2ベース再検でもR害不変
⑤exp018/exp031/exp041/exp055 と整合(2 framing nit=Pearson直接比較回避・seed_std非新レバー、共に上で訂正済)。

## 生成物

| file | 役割 |
|---|---|
| `exp056_analyze.py` | exp034×exp055×exp041 結合 / 補完性 / R ゲート力 / honest holdout + fig |
| `exp056_report.txt` | 全数値ログ |
| `verify_workflow.js` | 5エージェント敵対検証 |
| `fig1_complementarity.png` | 井別 rmse_uk vs rmse_pf(色=R)= 補完性 |
| `fig2_pooled_ladder.png` | flat/PF/UK/blend/oracle のヘッドルーム |
| `fig3_gate_auc.png` | 各特徴の「どちらが良いか」判別力(R系=無力 / seed_std・整合性=有効) |
| `fig4_R_vs_adv.png` | R vs adv(PF優位)散布 |
| `fig5_two_axes.png` | R(UK弱さ)× seed_std(PF弱さ)の直交2軸, 色=どちらが良い |

## 一行サマリ

**KNN-offset と PF は強く補完的**(KNN最弱井で PF が 85% 勝つ・oracle 9.20→7.17)。**だがベクトル和 R はそのゲートに使えない**
(AUC 0.527≈コイン・honest holdout で R ゲートは固定比 +0.184 悪化)。理由は **R が UK 弱さと同時に「井の一般的難しさ(PFも弱る)」と交絡し
判別しない**から。ブレンドを助ける軸は **seed_std(PF固有の不安定)/ sel_uk_corr(予測整合性)** = exp041 の consistency-only と同じ。
→ **R をブレンド特徴に足す価値は無い**(exp041 で既に検証済の事実を機序で説明)。底上げは依然オフセット井空間([[rogii-key-lever-offset-well]])。
