# exp280 — geo_v5na の411特徴に **AutoGluon(AutoML)** をかけて「特徴セットの天井」を測る

> ユーザ依頼(2026-07-24): 「geo_v5na の特徴量の状態で AutoGluon にかけたい。AutoML なので
> **この特徴量での限界を知る**のに有効」。実装は exp280。

## 0. 結論

**全て 773井 honest OOF・geo_kmeans fold(exp276 と同一)・drift 空間 pooled RMSE。**

| 構成 | 773 CV | public LB | LB−CV | 所要 |
|---|---:|---:|---:|---:|
| geo線形ブレンド(exp275) | 6.8073 | — | — | — |
| **LGBM geo_v5na**(同一411特徴, [exp276](../exp276/README.md)) | **6.7735** | **5.939** | −0.834 | — |
| AG bagging無し(tuning_data, stride4) | 6.7696 | — | — | 1.5h |
| AG 井グループbag(stride4 / stack0) | 6.6678 | — | — | 1.5h |
| **★AG 井グループbag(stride3 / stack1)** | **6.6496** | **5.945** | **−0.705** | 3.9h |

1. ★**CV は明確に改善した**: AutoGluon が同一411特徴の LGBM を **−0.124**、しかも **5/5 fold で符号が揃って**上回る
   (fold別 −0.005 / −0.099 / −0.108 / −0.261 / −0.112)。学習は stride=3(1/3行)のハンディ付き。
2. 🔴 ★**しかし LB にはほぼ転移しなかった**: LB 5.945 vs geo_v5na 5.939 = **+0.006(実質 tie、52井ノイズ ±0.09 内)**。
   **転移率 −4.8%(実質ゼロ)**。
3. ★**機序 = AutoGluon の利得は「モデルクラスの多様化」であって「新しい脱相関軸」ではない**。
   アーム(full249/WARP/SDF/HMM)・anchor(exp249)・特徴が geo_v5na と完全同一で、**差し替えたのは最終段の回帰器だけ**。
   [[blend-gains-come-from-decorrelation-not-arm-polish]] の「既存アーム磨きは転移しない(3.3%)」と同型で、今回は **0%**。
4. **LB−CV gap は −0.705** で geo_v5na の −0.834 より**小さい** = AG は CV 側だけを改善しており、public 寄せ(favorable draw の増幅)は増えていない。
5. ★**効いたのは「井グループ bagging」**(bagging無し 6.7696 → 有り 6.6678, −0.102)。stacking の追加寄与は −0.018 と逓減。
6. ★**NeuralNetTorch がアンサンブルの主力**(全fold で重み 0.21〜0.41, 平均 0.31)。単体は GBDT に劣る(内部OOF 6.4〜7.1)のに
   **GBDT と脱相関しているため**ブレンドで効く。= 411特徴に対して「木以外のモデルクラス」が拾える情報は残っている。

★**判定: 411特徴の天井は AutoML でも 6.65 付近で頭打ち、かつ LB 非転移。**
次の利得は最終段の強化でなく **特徴/アーム側**(新しい脱相関アーム, [exp260](../exp260/README.md) GRU 等)から取るべき。

![exp280 結果](exp280_summary.png)

## 1. リーク回避の設計(この実験の成否を分けた点)

TVT は井内でほぼ一定なので、**行ランダム分割すると同一井の行が train/val に跨り壊滅的にリーク**する。

- ★**AutoGluon 1.5.0 の `groups` は `TabularPredictor` の「コンストラクタ引数」**(`fit()` の引数ではない)。
  指定すると cv_splitter が **`LeaveOneGroupOut`** になる(`autogluon/common/utils/cv_splitter.py::_get_splitter_cls`)。
  → **`inner_fold` = 残り4つの geo fold id** を渡し、内側 bagging も井単位・地理クラスタ単位にした。
  (当初 `fit()` のシグネチャだけ見て「groups は存在しない」と誤判断 → 実装を読んで訂正した)
- `presets` は使わない。`best/high/good_quality` は `auto_stack=True` で**内部 k-fold が行ランダム**になりリークする。
- 実行時 assert: `k_fold=4` / `features=411` / `groups 列が特徴に非混入` / 内側 fold 間で井が跨っていない。
- 診断: 内部OOF(6.53〜6.89)は外側val と同帯で、楽観化していない。

その他の必須設定(無いと壊れる):
`ag.max_memory_usage_ratio=5.0`(macOS は available メモリ検出が過小で、無いと**全モデルが無言スキップ**)/
`use_bag_holdout=False`(">=1e6行で auto→True" になり groups と衝突)/ `dynamic_stacking=False` /
`IdentityFeatureGenerator()`(411列を落とさない)/ `excluded_model_types=[KNN,RF,XT,FASTAI,…]`。

## 2. 使い方

```bash
V=EXP/exp280/.venv/bin/python                      # py3.12(★Kaggle と同版)
$V EXP/exp280/dump_features.py                     # STEP1: exp276 build_matrix で411列を memmap 化
$V EXP/exp280/run_ag_groups.py --smoke             # 配線確認(1fold/GBMのみ)
$V EXP/exp280/run_ag_groups.py --stride 3 --stack-levels 1 --mem-ratio 5.0 --time-limit 7200
$V EXP/exp280/run_ag_groups.py --deploy --stride 3 --stack-levels 1 --mem-ratio 5.0  # 提出用(全773井)
python3 EXP/exp280/plot_summary.py
```

- `--stride k` は **AutoGluon の設定ではなく学習行の間引き**(井ごとに位相をずらした等間隔サンプリング)。
  行は井内で強相関なので情報損失は小さい。**評価は常に全行**。
- `run_autogluon.py` は groups を使わない tuning_data 版(bagging 無しの対照)。

## 3. 提出物

[deploy/](deploy/) 参照。ModelB の LGBM を AutoGluon に差し替えた提出NB(アタッチ4つ)。
★実装知見: **Kaggle は py3.12**(cp311 wheel だと `pyarrow<21 ... from versions: none` で pip 失敗した実害あり)/
AutoGluon 本体は cp312 + manylinux_2_28 wheel を添付してオフライン install / NeuralNetTorch は MPS でハングするので
engine 内で CPU 固定 / predictor は 2.2GB→93MB に軽量化。

## 4. 留保

- 6.6496 は「**凍結した AG 設定下の** honest RMSE」= **天井の下界**であって天井そのものではない
  (stride=3・time_limit・stack1 のハンディ)。ただし stride 4→3 + stack1 の追加投資(時間2.6倍)で得たのは
  **−0.018 のみ**で、fold別は 3改善/2悪化と符号が割れる = **投資対効果は明確に逓減**しており、
  探索を厚くしても大きくは動かない見込み。
- ★別 fold の値([exp279](../exp279/README.md) 6.5775 等)とは **fold が違うので比較不可**。geo fold 内の比較のみ有効。
- 単一 seed。AG 内部の seed ガチャは未評価。
