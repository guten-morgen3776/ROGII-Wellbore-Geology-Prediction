# 評価指標の数学的違いと考察 (exp001)

exp001 のローカルCVで出力される3つのスコアは、**同じ予測結果**を**どう集計するか**
だけが異なる。本ドキュメントでその数学的な違いと、そこから読み取れる示唆をまとめる。

| 指標 | 値(exp001, 全773well) | 重み | 何を見ているか |
|---|---|---|---|
| pooled RMSE | **15.91** | 1点が平等(長いwell重視) | **公式LB**。改善余地の総量 |
| per-well 平均 | 12.81 | 1wellが平等 | 全wellの平均的な質 |
| per-well 中央値 | 10.67 | 1wellが平等＋外れ値に頑健 | 典型的なwellの質 |

---

## 1. 記号の定義

- well を $w = 1, \dots, W$（exp001 では $W = 773$）。
- well $w$ の評価ゾーンの点数を $n_w$、総点数を $N = \sum_{w} n_w$（exp001 では $N = 3{,}783{,}989$）。
- well $w$ の点 $i$ における誤差を $e_{w,i} = \hat{y}_{w,i} - y_{w,i}$（予測 − 正解 TVT）。

---

## 2. pooled RMSE（公式指標）

全wellの全予測点を**一つの集合にまとめて**から二乗平均平方根をとる。

$$
\mathrm{RMSE}_{\text{pooled}}
= \sqrt{\frac{1}{N} \sum_{w=1}^{W} \sum_{i=1}^{n_w} e_{w,i}^{2}}
$$

- **1点1点が平等**。したがって点数の多い(=長い)well ほどスコアへの寄与が大きい。
- Kaggle 公式LBはこれ（"Prediction quality is measured as the RMSE of all dTVT values"）。

### well 単位のMSEを使った等価表現
well $w$ の MSE を $\mathrm{MSE}_w = \frac{1}{n_w}\sum_i e_{w,i}^2$ と置くと、

$$
\mathrm{RMSE}_{\text{pooled}}
= \sqrt{\frac{\sum_{w} n_w \, \mathrm{MSE}_w}{\sum_{w} n_w}}
= \sqrt{\frac{1}{N}\sum_{w} n_w \, \mathrm{RMSE}_w^{2}}
$$

→ **pooled は「点数 $n_w$ で重み付けした MSE の平均」の平方根**。長いwellの重みが大きいことが式から明確。

---

## 3. per-well 平均 RMSE

well ごとに RMSE を出し、それを**単純平均**する。

$$
\overline{\mathrm{RMSE}}
= \frac{1}{W} \sum_{w=1}^{W} \mathrm{RMSE}_w,
\qquad
\mathrm{RMSE}_w = \sqrt{\frac{1}{n_w} \sum_{i=1}^{n_w} e_{w,i}^{2}}
$$

- **1well1票**。10点の短いwellも1万点の長いwellも同じ重み。
- 公式指標ではないが、well間のばらつきを把握するのに有用。

---

## 4. per-well 中央値 RMSE

well ごとの RMSE を昇順に並べ、中央の値をとる。

$$
\mathrm{median}_{w} \big( \mathrm{RMSE}_w \big)
$$

- 「典型的なwell」のスコア。**少数の極端に悪いwell(外れ値)の影響を受けない**。
- 平均 > 中央値 なら、分布は右に裾を引く（悪いwellが一部存在する）ことを示す。

---

## 5. 3つの関係と不等式

### (a) pooled と per-well平均 の違い = 点数と質の相関
2つはどちらも「MSEの平均の平方根」だが、**重みが違う**:

- pooled … 点数 $n_w$ で重み付けした $\mathrm{MSE}_w$ の平均
- per-well平均(をMSEで見たもの) … $\mathrm{MSE}_w$ の単純平均

両者の大小は **$n_w$（well長）と $\mathrm{MSE}_w$（誤差）の相関**で決まる:

- 長いwellほど誤差が大きい（正の相関）→ **pooled > per-well平均**
- 無相関 → ほぼ一致
- 長いwellほど誤差が小さい（負の相関）→ pooled < per-well平均

> RMSEの平方根を外す前の比較が本質。Jensenの不等式により平方根は順序を保つので、
> MSEレベルの大小関係がそのまま RMSE の大小に反映される。

### (b) 平均 と 中央値 の違い = 分布の歪み
$\overline{\mathrm{RMSE}} > \mathrm{median}$ なら右に裾の長い分布（一部に悪いwell）。

---

## 6. exp001 の数値からの考察

```
pooled        = 15.91   ← 公式LB
per-well 平均  = 12.81
per-well 中央値 = 10.67
```

読み取れること:

1. **pooled (15.91) > per-well平均 (12.81)**
   → §5(a) より、**well長 $n_w$ と誤差 $\mathrm{MSE}_w$ に正の相関**がある。
   すなわち**長いwellほど横引きが外れている**。
   地質学的に自然: 評価ゾーンが長いほど後半で TVT が地層に沿って徐々にドリフトし、
   一定値の横引きからのズレが累積する。

2. **per-well平均 (12.81) > 中央値 (10.67)**
   → §5(b) より分布は右に裾を引く。**大半のwellは RMSE 10.67 以下でよく当たる**が、
   一部の難しい(おそらく長くドリフトの大きい)wellが平均を押し上げている。

3. **改善の優先順位**
   公式は pooled。スコアを最も効率よく伸ばすには
   **「長いwellの後半のドリフト」を捉える**のが効く（短いwellは横引きでほぼ正解済み）。
   pooled と中央値の差（≈ 15.91 − 10.67）が、おおよその伸びしろの目安。
   → これはまさに **Stage 1（GR相関によるドリフト補正）** が狙う領域
   （[README.md](README.md) の §7 参照）。

---

## 7. 実務上の使い分け

- **LBと突き合わせる主指標**: pooled RMSE（公式と同じ集計）。
- **施策が「平均的な質」を上げたか**: per-well 平均。
- **施策が「外れ値に頑健か / 典型wellに効くか」**: 中央値。
- 3つを併記すると、「全体が良くなったのか」「一部の悪いwellが改善したのか」
  「長いwell偏重の改善か」を切り分けられる。
