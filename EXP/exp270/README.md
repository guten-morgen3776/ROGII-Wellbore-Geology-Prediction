# exp270 — full249 を wody の `geo_kmeans_5fold` で再学習して 773 CV を測り直す

> ユーザ依頼(2026-07-23): チームメイト wody の CV 分割 [wody_wody/geo_kmeans_5fold.csv](../../wody_wody/geo_kmeans_5fold.csv)
> で full249 と exp207 raw WARP を再学習する。full249 側を **exp270**、WARP 側を [exp271](../exp271/README.md) に実装。
> 前段: [exp266](../exp266/README.md)(共有 typewell fold で full249 を測り直し=8.3426)。

## 0. 結論

| fold 分割 | pooled 773 CV | level | swing | 型井リーク | 出所 |
|---|---:|---:|---:|---:|---|
| `well` GroupKFold(groups=well) | 7.8842 | 5.8422 | 5.2942 | 98.1% | exp266 |
| **★geo_kmeans(wody)** | **7.9543** | **5.9373** | **5.2933** | **96.5%** | exp270 |
| `typewell` 共有 fold(0%リーク) | 8.3426 | 6.3309 | 5.4331 | 0.0% | exp266 |

1. ★**geo_kmeans 上の full249 CV = 7.9543**。これは旧 `well` fold(7.8842)と **ほぼ同じ**(Δ+0.070=fold実現ノイズ相当)で、
   リークを断った `typewell` fold(8.3426)よりは **−0.39 楽観**。
2. ★**なぜ well とほぼ同じか = geo_kmeans は型井リークを防がないから**。geo_kmeans は「井単位・地理層化」だが
   **型井グループ(=同一油田・同一 TVT datum)を fold をまたいで分散させる**(型井リーク実測 **96.5%**、`well` の 98.1% と同水準)。
   → valid 井の 96.5% は「同じ油田の井」を train 側に持つ = **フィールドの絶対レベルを見ながら測っている**。
   これは [docs/typewell_cv_share](../../docs/typewell_cv_share/README.md) がリークとして名指しした構造そのもの。
3. ★**楽観の正体は level(井別オフセット)**。RMSE²=level²+swing² 分解で、geo の level²=35.25 ≈ well 34.13 ≪ typewell 40.08。
   swing² は geo 28.02 ≈ well 28.03(ほぼ完全一致)。**geo と typewell の差 +0.39 は 88% が level**。
   = リークが渡しているのは主に「その井の絶対 TVT datum」で、形状(swing)はほとんど漏れていない(exp266 と同じ機序)。
4. fold 別: geo は 6.88〜8.98(range 2.1)で **突出 fold なし**。typewell だけ fold2=11.76 と突出(=同じ油田の井が train に1本も無い
   真の外挿)。geo の fold2 は 6.88 と易しい = fold2 の井も**油田仲間が train に残る**から。

★**この 7.95 を「typewell fold の 8.34 より良い/full249 が geo で強い」と読んではいけない**。
geo は型井リークを残す分割なので、**honest(リークフリー)な full249 の真値は依然 typewell fold の 8.34**。
geo_kmeans は地理的にはバランスが取れているが、**このコンペの主要リーク経路(型井=油田 datum)は塞がない**。

![exp270 結果](exp270_geo_refold_cv.png)

## 1. wody の geo_kmeans_5fold とは(別途解析済)

`wody_wody/geo_kmeans_5fold.csv` = 773 井を 5 fold に割る `well_id,fold` マップ(154/155/155/155/154)。
名前は "geo K-means" だが実測は **「各 fold が全域に分散する地理層化」**:

- 直接 KMeans(5) との ARI = 0.00 / 最近傍の同fold率 = 0.21(ランダム0.20)= 地理クラスタではない。
- fold間の地理重心分散は並べ替え検定の**下側2.5%点** = 純ランダムより有意に地理バランス済(=真の層化)。
- ★型井グループとの ARI = 0.00 = **型井(油田)は fold をまたいで分割される**(本 exp のリークの原因)。

図: [wody_wody/geo_kmeans_5fold_analysis.png](../../wody_wody/geo_kmeans_5fold_analysis.png)。

## 2. 方法(exp266 と fold 以外は完全同一)

- 入力 = [exp242 の Xy.parquet](../exp242/artifacts/full/Xy.parquet)(3,783,989行 × 249特徴)。**特徴は fold 非依存**なので再生成不要。
- 学習レシピ = exp266 = exp244 = 出荷 manifest の `lightgbm_params`:
  `lr0.02 / n_est8000 / leaves127 / mcs80 / ss0.8 freq1 / cs0.6 / α1.0 λ10.0 / max_bin256 / seed=42+fold / early_stopping=200`。
- target = drift(`TVT − last_tvt`)。drift 空間 pooled RMSE = 絶対TVT 空間 pooled RMSE(数値同一)。
- fold は [foldmap_geo.py](foldmap_geo.py) が wody CSV を直読み。型井リーク計測用に typewell_group を共有CSVから join。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp270/run_geo_refold.py --arms geo          # 本番(1410s ≈ 23.5分)
$VENV EXP/exp270/plot_results.py
```

## 3. 監査ゲート(学習前に通過を確認)

| ゲート | 期待値 | 実測 |
|---|---|---|
| fold が 773 井を分割 | 154/155/155/155/154 | **OK(未割当0)** |
| 行の fold 被覆 | 3,783,989 行すべて | **OK(未割当0行)** |
| flat persistence pooled | 15.9099 | **15.909853 完全一致**(集計=公式773 CV) |
| typewell_group が fold をまたぐ | — | **38群/54群が跨ぐ・リーク96.5%**(geo は跨ぐ設計 = ゲートしない) |

## 4. 結果

### 4.1 fold 別(全 5 fold, K=249)

| fold | RMSE | best_iter | n_val_rows | 時間 |
|---:|---:|---:|---:|---:|
| 0 | 8.7281 | 936 | 733,914 | 210s |
| 1 | 7.7346 | 617 | 739,998 | 167s |
| 2 | 6.8822 | 2642 | 774,283 | 471s |
| 3 | 8.9819 | 491 | 780,194 | 162s |
| 4 | 7.2412 | 2077 | 755,600 | 398s |
| **pooled** | **7.9543** | | 3,783,989 | 計1410s |

### 4.2 3分割の比較(★fold が違うので優劣ではなく「測定値の移動」)

| | pooled | Δ vs geo | level | swing | 型井リーク |
|---|---:|---:|---:|---:|---:|
| well(exp266) | 7.8842 | −0.070 | 5.8422 | 5.2942 | 98.1% |
| **geo(exp270)** | **7.9543** | — | 5.9373 | 5.2933 | 96.5% |
| typewell(exp266) | 8.3426 | +0.388 | 6.3309 | 5.4331 | 0.0% |

### 4.3 楽観の中身 — level²/swing² 直交分解

| | level² | swing² | 計 = RMSE² |
|---|---:|---:|---:|
| well | 34.13 | 28.03 | 62.16 |
| **geo** | **35.25** | **28.02** | **63.27** |
| typewell | 40.08 | 29.52 | 69.60 |

geo→typewell の増分 +6.33 のうち **level が +4.83(76%)**、swing +1.50(24%)。
geo の swing²(28.02)は well(28.03)と 4桁一致 = **geo は形状の外挿難易度を全く上げていない**(型井仲間が train に残るため)。

## 5. 含意(チーム CV 方針として)

- **geo_kmeans は full249 に対してリーク保護をほぼ与えない**。地理層化で fold 分散は typewell より小さく安定するが、
  数値(7.95)は旧 well fold(7.88)と実質同じで、**honest な 8.34 より 0.39 ft 楽観**。
- full249 の**真の外挿難易度を測るなら typewell 共有 fold(8.34)**。geo_kmeans は「地理はバランスするが油田 datum は漏らす」分割。
- ★新旧 CV の差を効果量として読まない([[warp-ab-variance-floor]] と同じ)。fold を変えると分割も乱数実現も同時に動く。

## 6. 留保

- seed は `42+fold`(fold の関数)なので、中身の違う fold に同じ seed が当たる = 分割差と乱数実現差が交絡(exp266 と同じ留保)。
- early stopping が val fold を見ている(出荷レシピのまま)。3分割すべて同条件なので比較は成立するが絶対値はわずかに楽観。
- 249特徴の surface/dense imputer 系は train 全井から作られる(fold 非依存)ため、この経路のリークは fold を変えても残る(exp262 では検出限界以下)。
