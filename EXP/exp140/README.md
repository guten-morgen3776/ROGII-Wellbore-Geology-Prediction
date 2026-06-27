# exp140 — 新公開 SCA-U2Net 重みのローカル正確CV (リークフリー honest CV)

## 施策
ユーザ提供の `pub_nb/unet-rogii.zip`(SCA-U2Net 1D-UNet, LB 9.130 NB の学習済み一式)を
exp140 に移植し、**train 773井フル**でローカルの正確な(リークフリー)CVを算出する。

- 提供物: `utils.py`(56次元特徴ビルダー+numba PF/beam/DTW/NCC/空間imputer)、`model.py`
  (SCA-U2Net = SAM/CAM注意つき U²-Net 回帰)、`dataset.py`、`train.py`、5fold重み
  `sca_u2net_fold{0-4}.pt`、`sca_u2net_norm_stats.pkl`(global mean/std, 56次元)。
- 構成: `src/`(提供4ファイルを**改変なし**で配置)、`artifacts/`(5重み+norm)、
  `build_features.py`(特徴再生成)、`cv_honest.py`(CV算出)。

## なぜ「fold復元」が要るか
deploy/test時は5foldを**全アンサンブル**(test井は全modelにとってOOF)。だが train井では
5つのうち**4つがその井を学習済み**。正確CVには「その井を除外した1つのmodel」で予測する必要がある。
著者のGroupKFold分割(seed/順序)は同梱されておらず、**素朴な `GroupKFold(5)` 再現は実際の分割と
一致しない**(exp137で実証: 素朴再現は 8.32 でリーク楽観)。そこで model 挙動から真の分割を復元する:

```
M[k,w]   = fold-k model の 井w 上の per-well TVT RMSE         (5 x 773)
excl[k,w]= M[k,w] - median_{j≠k} M[j,w]
復元除外fold(w) = argmax_k excl[k,w]      (除外modelは汎化ギャップで必ず最悪)
honest CV = 各井をその「復元除外model」で予測 → pooled RMSE
```

## exp137 との関係(キャッシュ非再利用の理由)
この zip は **exp137 が監査した重みとは別物(新規再学習版)**。検証で確認:
- 5fold重み + norm統計の **md5 が全て相違**(exp137 artifacts と DIFF)。
- 特徴ビルダーが**リファクタ**(`build_well_features(..., fi_imputer, di_imputer, seed_multiplier=8)`、
  定数名 `PF_ENS_PARTICLES` 等の差)。norm統計も数値相違(mean Δ0.21 / std Δ0.31)。
→ 特徴も重みも別物なので exp137 の `features_cache.pkl` は**再利用不可**。773井フルで再生成した
(`build_features.py`, n_jobs=8, 約2155秒)。eval点数 **3,783,989**(exp137 と一致)。

## 結果(773井 honest CV, pooled TVT RMSE)

| 指標 | 値 |
|---|---|
| **LEAK-FREE honest CV (no-SG)** | **10.18** |
| LEAK-FREE honest CV (+Savitzky-Golay) | 10.17 |
| naive 5-fold ENSEMBLE on train (**LEAKリーク**) | 5.76 |
| flat-persistence sanity | **15.9099**(target 15.9099 ✓) |
| 参考: exp075 単一HGB | 10.41 |
| 参考: exp041/093 blend(LB8.64) | 8.26 |

- **flat-persistence が公式773 CV(exp001=15.9099)と完全一致** → 集計ハーネスは公式と同一。
- **fold復元は明瞭**: 除外modelが最悪 = **100%**、margin>0.5ft = **96.5%**、median margin **2.18ft**。
  復元fold sizes = `[169, 89, 212, 149, 154]`(不均一 → GroupKFold非再現を裏づけ)。
- naive 5fold ensemble の 5.76 は**完全にリーク**(大半の井を 4/5 model が学習済み)。これを
  「CV」と誤認してはいけない。
- per-well 分布: median 6.94ft、mean 8.39ft(p90=13.9 / p95=17.8)。worst 5%(38井)が
  全SSEの **38.2%** を占める重テール構造([[exp135]] と同型: テールが pooled を支配)。
- worst井(86454a6f / 1b1eba53 / 91b301ce / efe96181 / fb03ae90 / 708caea9 / 91db7070 / f6d009f4)は
  exp137 の worst と**ほぼ同一** = irreducible なクロスウェル面ズレ/断層テール([[exp106]]/[[data-tvt-contains-fault-steps]])。

## 結論
- **この新版の真のリークフリーCV = 10.18ft**(報告LB 9.130 とのギャップは [[exp137]] と同構造)。
- exp137 旧版(10.76)より **−0.58ft 改善**し、**exp075 単一HGB(10.41)を僅かに上回る初の standalone**。
  ただし本命の **blend 8.26 / LB8.64 には依然 +1.9ft 届かない** → standalone 採用妙味は限定的のまま。
- 価値は (a) likpf(128seed)など部品の独立arm化、(b) この OOF(`oof_honest.csv` = leak-free)を
  exp041/093 blend の追加armに(直交性が出れば)。CV最適化での腕追加は [[exp124]] 型の非転移に注意。
- ★**Savitzky-Golay 後処理はほぼ無効**(10.18→10.17)。eval zoneが既に平坦で平滑余地が小さい。

## 再現
```
EXP/exp008/.venv/bin/python EXP/exp140/build_features.py   # 773井 56次元 → features_cache.pkl (~36分)
EXP/exp008/.venv/bin/python EXP/exp140/cv_honest.py        # 5x773推論 → honest CV (~数分, MPS)
```
出力: `honest_cv.png`, `oof_honest.csv`(leak-free OOF), `per_well_rmse.csv`,
`xfold_rmse.npy`(5x773行列), `recovered_fold.npy`(復元除外fold)。
