# exp123 — pos(=Z+TVT) 追従 + 運動モデル外挿 × 1D-CNN わずか補正

> ステータス: **実装・subset実測(2026-06-24)**。母体は [exp089](../exp089/README.md)(MD軸 1D-TCN / velocity積分)を流用。
> 採否は CV鉄則どおり 773フルで確定（subsetは方向確認のみ）。

---

## 0. アイデア（ユーザ発案）

exp089 は `target = ΔTVT`（PS基準）で、velocity→0 = **定数TVT(persistence)** を初期点に学習した。
ユーザの問い:

> TVTじゃなくて **pos(=Z+TVT)** を追従する予測だとどうか。pos はマクロで見ると線形だし、
> **運動モデルで dip を外挿**したら、1step で見ると修正分はわずか。1DCNN はざっくり方向は追えていたので、
> その予測に基づいて **わずかに補正**する方法ならどうか。

**狙い**: pos の「線形＋滑らか」という強い構造を**運動モデル(線形dip外挿)で先に取り込み**、
CNN には **残差(motion modelからのズレ)だけ**を小さく出させる。velocity≈0 = 運動モデルが良い初期点になる、という帰納バイアスの差を測る。

---

## 1. ★ 設計上の核心（情報は同一・違うのは帰納バイアス）

pos = TVT + Z で、**Z は評価ゾーンでも survey 既知**。ゆえに pos 予測 = 既知Z + 予測すべきTVT で、
**最適解は ΔTVT 予測と恒等**（[[exp102-pos-regression-no-gain]] / [[exp116-tvt-egfdl-z-identity]]）。
損失も `MSE(pred_pos − true_pos) = MSE(pred_tvt − true_tvt)`（Z が相殺）で**数値的に同一**。

→ **違いが出るとすれば最適解ではなく、CNN にとっての"解きやすさ"**:
- **(a) 正則化の向き先**: velocity→0 が何を意味するか。`tvt_const`=定数TVT / `pos_const`=定数pos(悪い) / `*_motion`=運動モデル。
- **(b) 最適化の地形**: CNN の velocity が積分して何へ向かうか（ΔTVT へ vs Δpos へ vs 残差へ）。

exp102(GBDT tabular)は「素のpos回帰」が ΔTVT 回帰に負ける(13.08 vs 10.41, MSEが既知dz分散に支配)ことを示したが、
**運動モデル残差形は未検証**かつ**モデルが系列CNN**なので、ここで素直に実測する。

## 2. 4条件 ablation（同一fold・同一井で head-to-head）

predict は coarse velocity `v` → `I = integrate(v)`（exp089の積分ヘッド）。`s` は運動モデル傾き(後述)。

| mode | 予測の組み立て(coarse, PS基準) | velocity→0 の意味 | 位置づけ |
|---|---|---|---|
| **tvt_const** | `pred_TVT = tvt_ps + I` | 定数TVT(persistence) | exp089 再現（参照） |
| **tvt_motion** | `pred_TVT = tvt_ps + s_tvt·Δmd + I` | 線形TVTドリフト外挿 | 「運動モデル」効果をTVT空間で分離 |
| **pos_const** | `pred_pos = pos_ps + I`,  `pred_TVT = pred_pos − Z` | 定数pos（悪い基準） | 素のpos回帰（exp102相当） |
| **pos_motion** | `pred_pos = pos_ps + s_pos·Δmd + I`,  `pred_TVT = pred_pos − Z` | 線形pos外挿(=dip運動モデル) | **★ユーザのアイデア本体** |

- **`s`(運動モデル傾き)** = PS直前 `dip_window` ft の既知系列を直線fitした傾き。
  - `s_pos` = 既知 pos(`=TVT_input + Z`, PS手前は両方既知)の傾き。
  - `s_tvt` = 既知 TVT_input の傾き。
  - 運動モデルは**外側(解析的)**に足し、CNN の velocity `I` は純粋に**残差**（vl2/tv 正則化は残差にかかる＝「わずかに補正」を構造化）。
- **損失**: future列のみ masked MSE。pos modeは `MSE(pred_pos − target_pos)`（=tvt空間と同値だが velocity勾配は pos へ向く）。
- **採点**: coarse予測を 1ft 評価行へ補間。pos modeは `pred_pos` を補間してから **真の1ft Z** を引いて TVT 復元（Z平滑誤差を避ける）。
- **入力チャネル**: exp089 と同じ `base+geom+gr`（GRの弱い方向信号 level_corr≈0.2 を載せる）。

## 3. 判定軸（CV鉄則）

- leak-free typewell-group GroupKFold（54群）。persistence pooled が subset~15 / 773フル **15.9099** 一致を検算。
- 比較は同一 held-out の **Δ = RMSE − persistence**。
- **GO の芽**: `pos_motion` が `tvt_const`(exp089最良≈persistence) を**明確に下回る**(Δがより負)＋向き/level corr 維持。
- subset は方向のみ。**採否は 773フル**（重ければ Kaggle、CLAUDE.md 方針）。

## 4. ファイル

```
EXP/exp123/
├── README.md      … 本書
├── seq_data.py    … exp089流用+拡張(pos target / eval_z / 既知pos傾き)
├── tcn.py         … exp089 と同一(非因果 dilated TCN + velocity積分)
├── run_pos.py     … 4-mode ablation honest GroupKFold ハーネス
├── fig_ablation_pos.png … Δ vs persistence と 識別性バー
└── pos_sweep.jsonl
```

---

## 5. 実測結果（subset 200井, stride4, 18ep, 5fold, 2026-06-24）

[fig_ablation_pos.png](fig_ablation_pos.png) / [pos_sweep.jsonl](pos_sweep.jsonl)。persistence=15.728。

| mode | RMSE | Δ vs pers | dir_corr | level_corr | 読み |
|---|---|---|---|---|---|
| **tvt_const**(exp089) | **16.30** | **+0.57（最良）** | 0.150 | 0.236 | flat-TVT velocity積分。≈persistence(exp089族) |
| tvt_motion | 24.59 | +8.86 | −0.118 | 0.081 | 線形dip外挿+残差。**最悪** |
| pos_const | 20.69 | +4.96 | **0.458** | 0.139 | 素のpos回帰 |
| pos_motion | 23.67 | +7.94 | **0.433** | 0.260 | ★pos+dip運動モデル+補正 |

`pos_motion − tvt_const = +7.37 ft`（**pos運動モデルは exp089 に大敗**）。

**ロバスト性確認（dip外挿capを縮める）**: `tvt_motion` の Δ vs pers = **+8.86(cap60) → +2.85(cap15)** と
cap→0 で tvt_const(16.30) に収束。**dip外挿は打ち消す方向にしか効かない＝運動モデルは neutral か害のみ・利得ゼロ**。

### 5.1 なぜ負けるか（機序2層・全 prior と整合）

1. **pos再パラメータ化＝既知Zの再導出を強いる害**（pos_const Δ+4.96）。
   pos=TVT+Z で **Z は評価ゾーンも既知**。pos を予測させると CNN は velocity を「既知Zの軌道」へ積分する仕事に
   capを割かれ、`vl2`(小補正)正則化と正面衝突 → TVT のフィット悪化。
   **pos modeの dir/level corr が高い(0.43–0.46)のは新信号でなく、既知Zが目標に入った人工物**
   （Zは自分自身と相関）。[[exp102-pos-regression-no-gain]]/[[exp101-gr-pos-is-tvt-relabeled]] の **CNN/velocity積分版での再現**。
2. **dip運動モデルはオーバーシュート**（tvt_motion Δ+8.86）。評価ゾーンTVTはほぼ平坦（wander中央~26ft, [[exp089]]）なのに
   **PS手前の傾きを数千ft線形外挿すると数十ftのドリフトを予測**＝悪いprior。`vl2` は「残差は小さい」と仮定するため、
   悪いベースラインを打ち消すのに必要な**大きな残差velocityを出せず**、tvt_const より悪いまま固定される。
   （cap sweep が裏付け: 外挿を許すほど悪化）。[[exp104-uk-failure-master-axis]]/[[exp087]]の「dipは弱く・線形外挿は overshoot」と整合。

### 5.2 結論

**🔴 NO-GO。pos追従も運動モデル外挿も exp089(flat-TVT velocity積分)を超えない。** exp089 の素直な ΔTVT パラメータ化が
**既に正しい**: pos/motion 再パラメータ化は (a) 既知Z と (b) overshootするdip を**ノイズとして注入するだけ**。
「posは線形・1step補正はわずか」は正しいが、**その線形構造の正体は既知Zであり、ΔTVT予測は既にそのZを暗黙に正しく扱っている**
（level は PS アンカー＝persistence が担当）。運動モデルが効くのは「悪い事前を引き戻す」時のみで、ここでは flat が既に良い事前。
[[exp098-hgb-motion-pf-gr-hurts-good-prior]]（良い事前に運動模型を足すと害）と同じ構造。

- **採否（CV鉄則）**: subset は方向確認のみだが、**全変種が persistence を +5〜+9ft 悪化**と差が大きく、結論は安定。
  773フル・Kaggle 投入の根拠なし（exp089 §6 の棄却基準に該当）。
- **再現**: `EXP/exp042/.venv/bin/python EXP/exp123/run_pos.py --n-wells 200 --epochs 18 --stride 4 --ablate --fig`
