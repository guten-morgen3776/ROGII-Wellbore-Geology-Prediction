# exp042 — CNN-SDF アプローチのローカル移植 + 解説

## 施策

公開ノートブック [`pub_nb/cnn-sdf-example.ipynb`](../../pub_nb/cnn-sdf-example.ipynb)
(作者 hengck23, "rogii-cnn-mtp-demo")を**ローカルで動く .py に忠実移植**し、その仕組み
(処理パイプライン・GR の扱い・SDF)を**図 + 解説 md** にまとめたもの。新規スコア改善の実験ではなく、
**珍しいアプローチ(2D画像SDF回帰)の理解と再現**が目的。

## アプローチ要点

地質ステアリングを「1D TVT 回帰」ではなく **「型井GR×水平GR の 2D 相関パネルから SDF(符号付き距離
関数)場を CNN で画像回帰 → ゼロ等高線としてトラジェクトリを復元」** する。地質家の目視ログ相関を
深層学習化したもの。詳細は **[EXPLAINER.md](EXPLAINER.md)**。

## やったこと

1. arm64 py3.11 venv を構築(pyenv 3.13 は x86_64 で torch 不可 → `/opt/homebrew/bin/python3.11`)。
2. ノートブックの model(`GeoSteerNet`)/ data 前処理 / 推論 / 可視化 を .py 化。
   - パスを「ローカル repo / Kaggle」両対応に
   - SegFormer を `from_pretrained`(要DL)→ `SegformerConfig`(DL不要)へ(load_state_dict が上書きするので等価)
   - 可視化を plt.show → PNG 保存に
3. 学習済み `00007913.pth` を strict load(**transformers==4.49.0 で missing 0/unexpected 0**)、推論実行。
4. 解説図 fig1〜fig5 + 20井パネルを生成。

## 結果

- ローカル推論 OK。デモ評価(VALID 先頭20井)= **評価ゾーン トラジェクトリ RMSE ≈ 14 ft**
  (学習途中 checkpoint・20井サブセットの参考値。honest 773 CV ではない)。
- 桁感は **PF(773 CV ≈14.8ft, [exp011](../exp011/))と同等**、オフセット井クリギング/cloud-plane(≈12.3ft)には未達。
- 機序: GR + 既知軌跡のみ使用(空間 X,Y 未使用)= PF と同じ GR 相関ファミリー。
  GR エイリアス壁 + 空間信号未使用を共有。

## 結論・採否

- **単体での提出採用は見送り**(GR 相関ファミリーの天井 ≈ PF で、空間系スタック ≈9ft 台に未達)。
- 画像化の利得は「PF の前進コミット誤分岐を 2D 大域文脈で見直せる」点。X,Y 未使用とエイリアス壁は不変。
- 次に検証する価値があるとすれば、空間系(UK)・尤度系(PF)と誤差独立な **スタック多様性アーム**として
  honest 773 CV を測る(本 exp はその土台 = ローカル再現環境を提供)。

## ★ 重要: transformers バージョン固定

チェックポイントは transformers 4.x 命名で保存。5.x はキー全面リネームで strict load 失敗。
→ [`requirements.txt`](requirements.txt) で `transformers==4.49.0` 固定。

## ファイル

[`cnn_sdf_core.py`](cnn_sdf_core.py)(モデル+データ) / [`run_inference.py`](run_inference.py)(推論) /
[`make_figures.py`](make_figures.py)(図) / [`well_ids.py`](well_ids.py) / [`requirements.txt`](requirements.txt) /
[`EXPLAINER.md`](EXPLAINER.md)(解説本体) / [`out/`](out/)(図・パネル)

## 実行

```bash
cd EXP/exp042
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_inference.py --split valid --n 20   # 推論+パネル
.venv/bin/python make_figures.py b37fd114                # 解説図
```
