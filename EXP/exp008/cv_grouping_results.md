# CV grouping leak test — well 単位 vs 型井group 単位(2026-06-01)

> 問い: 公開NB/exp007 の `GroupKFold(groups=well)` は型井重複([docs/typewell_duplication.md](../../docs/typewell_duplication.md))に対してリークしていないか?
> 方法: exp008 のキャッシュ特徴量(`features.pkl`, 3.78M行×234列, 773井)で、**同一LightGBM**(num_leaves=255,
> lr=0.04, n_est=900)を grouping だけ変えて OOF を直接比較。delta が目的(絶対値は --fast 相当)。
> 実装: [`cv_grouping_compare.py`](cv_grouping_compare.py)。

## 結果

| CV方式 | pooled OOF RMSE | honest(nbr≥960, n=1.72M) |
|---|---|---|
| A: **well 単位**(現NB) | **10.4567** | 12.1373 |
| B: **型井group 単位**(フィールド分離) | **10.7470** | 12.2974 |
| **リーク (B−A)** | **+0.2903** | **+0.1601** |

- fold ごとの分散は大(well: 9.1〜11.4 / group: 8.7〜12.2)= 小標本フィールド分散(exp005と整合)。
- pooled 10.46 は NB full(LGB×3+CB×3+GPU)10.40 とほぼ一致 → ローカルharness忠実、delta信頼可。

## 解釈

1. **well単位GroupKFoldは型井を分離していない**: 各fold val型井グループの **88〜100%** が train fold にも存在(straddle)。
2. **だが実測リークは小さい(+0.29ft pooled / +0.16ft 周辺)**。理由:
   - 特徴の多くは**ローカル**(自井のGR↔自型井マッチ、自井のX/Y/Z)。
   - 型井は**共有入力**で、**test井の型井も train に存在**(公開test3井=バイト一致)→ 型井共有は test 条件を**再現**しているだけで、人工的な下駄ではない。
   - 型井グループは地理的に散在(同型井井間 中央値14,000ft)→ group-holdout しても**地理近傍は他グループから残る**ので cloud平面特徴がほぼ劣化しない。
3. **支配要因は型井リークではない**: CVの楽観性は主に **(a) 地理的周辺性**(exp005 自然nbr honest帯 12.4〜13.3)と **(b) 小標本LB分散**。型井group分離(過補正でない)でも +0.29 止まり。

## 含意 / 運用

- 現状の well単位 OOF は「既知フィールド内のやや周辺井」という**期待されるtest条件では概ね honest**。ただし **+0.3ft 程度の楽観**を含む。
- **+0.29 は cloud平面の利得(−0.37)とほぼ同オーダー** → モデル選択/後処理チューニングを well-OOF だけで詰めると、hidden test に新規型井/新規フィールドが混じる場合に判断を誤り得る。
- 推奨: well-OOF に加え、**型井group OOF(10.75)を保守側の物差しとして併記監視**(計算は本スクリプトで安価)。exp005 の自然nbr帯と相補的。

## 注意(スコープ)

本実験は **モデル学習段** のリークを測った。`features.pkl` の cloud平面/nbr特徴は**全773井で一度に計算**(=test時と同じ global 計算)で固定。同型井井が地理的に散在するため feature段リークは小さいと推定するが、厳密には fold ごと特徴再計算が必要(重いので未実施)。
