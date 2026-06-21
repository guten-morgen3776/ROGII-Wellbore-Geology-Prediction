# exp102 — TVT ではなく POS(=TVT+Z)を回帰するとどう変わるか(ユーザ依頼)

## 施策(ユーザー依頼)

> exp075 では HGB が **ΔTVT** を回帰していた。だが **pos(=TVT+Z)の方が変化が滑らかで直線的**なので、
> **pos の変化(ΔPOS)や pos の傾きの変化を回帰**した方が良いのでは? ただし **Z は既に特徴に入っている**ので
> モデルが既に掴んでいて効果が無い可能性もある。POS を回帰するとどう変わるか検証してほしい。
> 特徴量も TVT 前提なので pos 用変換が要るかもしれない点に注意。

## 数式と設計

- `ΔTVT = TVT − last_known_tvt`(= exp075 の既存 target)
- `ΔZ   = Z − last_known_Z = dz_cum`(**eval 点で Z は完全既知=リーク無し**。だが**累積版は既存特徴に無い**)
- `ΔPOS = (TVT+Z) − (last_known_tvt+last_known_Z) = ΔTVT + ΔZ = target + dz_cum`
- POS モデル予測 `pred_pos` → `pred_tvt = pred_pos − dz_cum` で ΔTVT に戻し、以降は **exp075 と完全同一**
  (`apply_pp(md_since, pred_tvt, pf_ancc_delta; α1/τ85/wpf.09)` → exp041 と blend)。

honest 773 tw-fold OOF・単一 HGB・fold/PP/blend は exp071/exp075 と**厳密同一**。3 run:

| run | 特徴 | target | 意味 |
|---|---|---|---|
| **A0** | top50 | ΔTVT | exp075 combined_top50=10.4059 を**再現**(ハーネス健全性) |
| **A1** | top50+**dz_cum** | ΔTVT | 累積ΔZ を**特徴として**足すと TVT モデルは改善するか(=Z は既に掴めてるか) |
| **B1** | top50+dz_cum | **ΔPOS** | 素の POS 回帰(`pred_pos−dz_cum`) |

公平な対決 = **A1 vs B1**(同一特徴, target だけ違う)。A0→A1 が dz_cum の限界価値。

## 結果(honest 773 tw-fold OOF, `exp102_results.csv` / `fig_exp102_rmse.png`)

| run | 特徴 | target | apply_pp RMSE | best blend(×exp041) |
|---|---|---|---|---|
| A0 top50 | 50 | ΔTVT | **10.4059** | 8.2582 @ w0.85 |
| **A1 top50+dz_cum** | 51 | ΔTVT | **10.4059** | 8.2582 @ w0.85 |
| **B1 top50+dz_cum** | 51 | **ΔPOS** | **13.0847**(+2.68) | 8.3492 @ w1.00(=exp041単独) |

- **A0 = 10.4059**(|Δ vs exp075|=0.0000)= ハーネス忠実性を確認。以降の比較は信頼できる。
- ★**A1 == A0 を小数6桁まで完全一致**(10.40588438961247)。= **累積 dz_cum は HGB が一度も分岐に使わない死特徴**。
  既存の局所傾き(`slp_z` / `dzdmd` / `pf_z_delta`)が Z 情報を**既に張り切っている**ため、累積 ΔZ は冗長。
  → **ユーザの懸念「Z は既に掴めてる」は的中**(byte 一致=寄与ゼロ)。
- ★**B1(素の POS 回帰)= 13.0847 で +2.68ft 悪化**。blend でも w_best=1.00(=exp041 単独に退化)で**材料価値ゼロ**。

### 前提検証(`build_pos_data.py` / `fig_premise.png` / `premise_stats.csv`, eval zone 773井)

| 指標 | TVT | POS | 判定 |
|---|---|---|---|
| 非直線性=直線残差 std [ft] | 5.371 | **4.011** | POS が直線的(69.7%の井で改善) ✅ |
| ラフネス=2階差分 std [ft] | **0.008** | 0.010 | **TVT が滑らか**(99.4%の井で TVT 勝ち) ❌ |
| レンジ(median) | 26.4 | 157.5(≈Z 160.6) | POS は Z 由来で 6倍大 |

= ユーザ前提「pos は滑らかで直線的」は**半分だけ正しい**: POS は**大域的に直線的**(構造高度=ほぼ一定 dip)だが、
**局所的には TVT より粗い**(Z のステアリング揺れを背負う)。GBDT が細い分岐で追うのは局所ラフネスの方。
`dz_cum` std=107ft, `target_pos` std=106.5ft → **ΔPOS の分散の ~98% は既知の dz_cum**。

## 結論 = 🔴 POS 回帰は効かない(むしろ大幅悪化)。理由は構造的

1. **数式的に POS 回帰の天井は A1 = A0**。`ΔTVT = ΔPOS − 既知 dz_cum` なので、POS を回帰して dz_cum を引くのは、
   モデルが加法的な既知項を完全分離できる極限では **ΔTVT を回帰するのと同一**。dz_cum は両 arm で特徴として与えてあるので、
   **A1(ΔTVT 回帰+dz_cum 特徴)こそが "well-posed な POS 回帰"**。POS を **target にする**ことは情報を一切足さず、
   損失の幾何を変えるだけ=有害。
2. **B1 が +2.68ft 悪化する機序**: MSE が **107ft の既知 dz_cum 分散に支配**され、ブースタが「dz_cum を自分の特徴から再構成」
   する分岐に容量を浪費 → 本当に欲しい ~16ft の ΔTVT 残差の解像度が落ちる。多エージェント監査も独立に同方向を実証
   (シミュで +1.3ft 悪化、実測はさらに大きい +2.68ft。早停止が POS-RMSE=誤った目的を見ている分も重なる)。
   なお **スケール調整(l2 を ratio² 倍 等)では救えない**(HGB は target スケール不変=監査が l2 膨張で +9ft 悪化を実測)。
   既知分散を target から除く唯一の手が「dz_cum を引く」=結局 A1。
3. **dz_cum を特徴に足しても無**(A0==A1)。= 累積 ΔZ は既存の局所 Z 微分で完全カバー済。
   → ユーザの「Z は既に掴めてるので効果無いかも」が**そのまま正解**。
4. exp100/exp098 と整合: 同じ幾何特徴を**安定・バッチ**で使う exp075 が既に 10.41 の壁で、dip/微分/構造の
   **再表現(reframing)では超えられない**という系譜の追加実証。POS は target としても feature としても上乗せ無し。

→ **POS 回帰路線は不採用**。本命は HGB 系のまま(exp075 blend 8.258 / exp094 projection 8.18 / exp093 blend 8.26)。

## 補足(任意の追加対照 B2 は未実行)

監査の指摘「B1 は早停止を POS-RMSE で監視=目的関数が誤り」を是正した **B2(POS target+早停止を復元TVT空間で監視)**
を `exp102_run.py` に実装済(`recover=dz_cum`)だが、**ユーザ判断で実行は打ち切り**。結論は A0/A1/B1+監査の
実証で既に確定(損失支配のハンデは早停止だけの問題でなく本質的)なので、走らせても結論は変わらない見込み。
必要なら `EXP/exp008/.venv/bin/python EXP/exp102/exp102_run.py`(A0/A1/B1 はキャッシュ再利用、B2 のみ ~14分)。

## ファイル

- `build_pos_data.py` — exp075 parquet に CSV の Z を整列(id→row_index)、`dz_cum`/`target_pos` 生成 →
  `pos_data.npz`。前提検証(直線性/ラフネス)→ `fig_premise.png` / `premise_stats.csv`。
- `exp102_run.py` — A0/A1/B1(/B2)を honest tw-fold OOF で学習・比較(exp071/exp075 と同一プロトコル)→
  `exp102_results.csv` / `fig_exp102_rmse.png`。**A0==exp075 10.4059 を assert で健全性確認**。
- `oof_{A0,A1,B1}_*.npz` — 各 run の raw OOF キャッシュ。
- 関連: [[exp075]](../exp075/README.md)(ΔTVT 回帰の元施策) / [[exp095]](../exp095/README.md)(pos=TVT+Z の物理) /
  [[exp100]](../exp100/README.md)・[[exp101]](../exp101/README.md)(dip/pos 再表現で GR は上乗せ無し)。
