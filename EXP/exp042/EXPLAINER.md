# CNN-SDF アプローチ 解説資料 (exp042)

公開ノートブック [`pub_nb/cnn-sdf-example.ipynb`](../../pub_nb/cnn-sdf-example.ipynb)
(作者: hengck23)を題材に、**地質ステアリング予測を「2D画像のSDF回帰」として解く**という
このコンペでは珍しいアプローチの中身を、ローカル再現コード + 図で解説する。

> 図はすべて [`out/`](out/) に生成済み。生成元は [`make_figures.py`](make_figures.py)。
> 例として well `b37fd114`(評価ゾーンが長く全体像が見やすい)を使用。

---

## 0. 一言でいうと

通常このコンペは「水平坑井に沿って 1ft ごとの TVT(地質的縦位置)を 1D 回帰する」問題として
解かれる(persistence / PF / オフセット井クリギング 等)。このノートブックは発想を変えて、

> **型井GR(縦軸) × 水平坑井GR(横軸)の 2D 相関パネル画像**を入力に、
> **SDF(符号付き距離関数)場**を CNN で画像回帰し、その**ゼロ等高線**としてトラジェクトリを取り出す。

これは地質家が手作業でやる「型井ログと水平ログを並べて、波形が揃う構造曲線を目でトレースする」
作業を、そのまま深層学習に置き換えたものに相当する。

---

## 1. データ処理パイプライン: 1D ログ → 2D 画像(3ch)

![Fig1](out/fig1_pipeline.png)

**入力は 2 本の 1D ログ**:
- **型井 GR**(垂直参照井): 深度方向の GR 系列。`meta['t_step']` 刻みを **0.5 ft 刻みにリサンプル**
  ([`resample_typewell_by_step`](cnn_sdf_core.py))し、PS 時点の TVT に最も近い深度を中心に
  前後 `T_H=128 + T_F=128 = 256` 点を切り出す → **縦軸 T = 256**。
- **水平坑井 GR**: 測長(MD)方向の GR 系列。`savgol_filter(window=50)` で平滑化後、PS の前後で分けて
  各 `H_S = h_step/NN_SCALE = 48/4 = 12` 点ずつ平均ダウンサンプル
  ([`resample_horizontal_by_step`](cnn_sdf_core.py))。PS 手前 `H_H=64` 点 + PS 先 `H_F=704` 点 →
  **横軸 H = 768**。

この 2 本を **(T,H)=(256,768) の 2D グリッド**に展開して 3 チャンネル画像を作る([`GeoSteerNet.forward`](cnn_sdf_core.py)):

| ch | 中身 | 作り方 | 見え方 |
|----|------|--------|--------|
| 1 | 型井GR | `t_gr` を横方向に複製 `(T,1)→(T,H)` | **横縞**(各行 i = 一定) |
| 2 | 水平GR | `h_gr` を縦方向に複製 `(1,H)→(T,H)` | **縦縞**(各列 j = 一定) |
| 3 | history | 既知トラジェクトリ(PS 手前 `H_H` 列のみ)を曲線描画 | 左端の白い曲線 |

セル `(i,j)` は「**型井深度 i** と **水平位置 j** の組み合わせ」を意味する。ch1+ch2 を重ねると、
セルごとに「型井深度 i の GR」と「水平位置 j の GR」が並ぶ → これが**相関パネル**になる。

> Fig1 右下 ch3 で、左端(PS 手前)だけ白い曲線が入り PS(赤破線)以降は黒(未知)なのが分かる。
> モデルにはこの「既知の入りの軌跡」も手がかりとして渡される。

---

## 2. GR の扱い: 相関パネルとしての差分ヒートマップ

![Fig2](out/fig2_gr_heatmap.png)

このアプローチでの GR の使われ方が分かるのが **GR 差ヒートマップ**:

```
heatmap[i, j] = ( h_gr[j] − t_gr[i] ) / 40
```

- **白っぽい(≈0)セル** = 「水平位置 j の GR」と「型井深度 i の GR」が一致する → 水平坑井がその型井深度の
  層位にいる可能性が高い候補。
- **正解トラジェクトリ(緑)** は、おおむね GR が一致する帯(白い谷)を縫って通っている。

Fig2 右は 1 列の GR 差プロファイル。GR 差が 0 に近い型井深度が複数あり(縞の繰り返し)、
**どの谷が本物かは GR だけでは一意に決まらない**(=GR の非識別性 / エイリアス)。CNN はこの曖昧な
相関パネル全体を 2D で見渡し、周囲の文脈や history と合わせて尤もらしい曲線を選ぶことを学習する。

> 重要: このモデルは **GR(と既知軌跡 history)だけ**を入力にしている。
> X,Y 空間座標(オフセット井構造)は使っていない。つまり PF と同じ「GR相関ファミリー」。
> (`forward` 内の `dz/dy/dx` を足す経路はコメントアウトされている = デモでは未使用)

---

## 3. SDF(符号付き距離関数): 学習ターゲット

![Fig3](out/fig3_sdf_vs_gr.png)

入力(左: GR 相関ヒートマップ)に対し、**ターゲット**は SDF 場(右):

```
sdf[i, j] = ( h_tvt[j] − t_tvt[i] ) / 40 ,  clip(−3, +3)
```

- `sdf[i,j]` = 「水平位置 j の TVT」と「型井深度 i の TVT」が **TVT(縦の地質位置)で何 ft 離れているか**
  (40 で正規化、±120 ft 超は飽和)。
- **符号** = 水平が型井深度 i より上か下か。
- **ゼロ等高線**(右図の黒線)= `h_tvt[j] = t_tvt[i]` となる場所 = **求めたいトラジェクトリそのもの**。

なぜ細い曲線(2値セグメンテーション)でなく密な SDF を回帰するのか:
- 全画素に滑らかな勾配がある → 学習が安定(細い曲線はクラス不均衡で学習困難)
- 推論時に「ゼロを横切る場所」を拾えば曲線を**頑健に**復元できる

**CNN が学ぶのは「ノイジーな GR 相関(左)→ 滑らかな SDF(右)」という写像**。地質家の目視相関を
データ駆動で関数近似していることになる。

SDF の定義一般論(円の例など)と「なぜ画像化するのか / PF との違い」の議論は本資料末尾の付録も参照。

---

## 4. モデル: GeoSteerNet

[`cnn_sdf_core.py`](cnn_sdf_core.py) の `GeoSteerNet`:

```
入力画像 (B,3,256,768)
  └─ SegFormer (MiT-B0) backbone  →  4 段の多スケール特徴 [32,64,160,256]ch
        └─ 各段を 1x1 conv で 128ch に射影 → 連結 (512ch) → fuse (1x1 → 128ch)
             + fuse1( history を 1x1 conv ) を加算
        └─ head: (1x1 → BN → ReLU) → ×2 Upsample → (3x3 → BN → ReLU)
                 → ×2 Upsample → (3x3 → BN → ReLU) → 1x1 conv → 1ch
        └─ tanh × 3   (出力 SDF を ±3 にクリップ)
損失: マスク付き MSE  ( do_masked_mse_loss, 型井/水平のパディング部を除外 )
```

- **SegFormer はライセンス上、賞金対象では使えない**(ノートブック冒頭の注記)。あくまで手早いデモ用
  バックボーン。本番では別バックボーンに差し替える前提。
- `K=3`(num path)や dataset 名の "mtp"(multi-trajectory prediction)は、本来「複数トラジェクトリ
  仮説を出す」拡張の名残。このデモのヘッドは 1ch 出力なので未使用。

### バックボーン初期化についての移植上の注意

ノートブックは `SegformerModel.from_pretrained("nvidia/mit-b0", ...)`(ネット DL が必要)。
本移植は **`SegformerConfig(num_channels=3)` から構築(DL 不要・完全オフライン)**に変更している。
学習済み重みは `load_state_dict` でバックボーン込み全て上書きされるので、初期化方法は出力に影響しない
(チェックポイントに全バックボーンキーが含まれることを strict load=missing 0/unexpected 0 で確認済)。

---

## 5. 推論: SDF 場からトラジェクトリ復元

![Fig4](out/fig4_inference.png)

予測 SDF 場(左)から、各水平列 j で

```
y_pred[j] = argmin_i |sdf_pred[i, j]|   (有効な型井行のみ)
予測 TVT[j] = t_tvt[ y_pred[j] ]
```

として層位を復元する([`recover_trajectory_tvt`](run_inference.py))。白線が予測、緑が正解。
右図は TVT[ft] 空間での予測 vs 正解で、評価ゾーン(PS 以降, オレンジ網掛け)の RMSE を表示。

![Fig5](out/fig5_column_slice.png)

Fig5 は層位復元の原理を 1 列で見たもの。符号付き SDF は型井深度 i に沿って**正→負**に滑らかに変化し、
**ゼロを横切る位置**が層位。`|SDF|` で見れば **argmin** がその列の予測層位。
(この例では予測 i=173 / 正解 i=182 で、わずかにズレている = honest な誤差)

---

## 6. ローカルでの動かし方

```bash
cd EXP/exp042

# 1) arm64 venv 構築(★ pyenv の python3 は x86_64 で torch 不可。homebrew の arm64 を使う)
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # transformers==4.49.0 必須(後述)

# 2) 推論 + パネル可視化(VALID 先頭20井)
.venv/bin/python run_inference.py --split valid --n 20
#   → out/panel_valid_000.png, sdf_loss と評価ゾーン RMSE を表示

# 3) 解説図の生成
.venv/bin/python make_figures.py b37fd114
#   → out/fig1..fig5_*.png
```

### ★ transformers のバージョン固定が必須

チェックポイント `00007913.pth` は **transformers 4.x 時代の SegFormer の state_dict キー命名**
(`backbone.encoder.block...`, `attention.self.query/key/value...`)で保存されている。
transformers **5.x** はバックボーンを `backbone.stages...` / `q_proj...` に全面リネームしたため、
5.x では strict load が失敗する(missing/unexpected 各 192 キー)。

→ [`requirements.txt`](requirements.txt) で **`transformers==4.49.0`** に固定(missing 0/unexpected 0 で動作確認済)。
キー名の手動リマップは attention の q/k/v 統合差などで誤差混入リスクが高いため、バージョン固定を採用した。

---

## 7. 結果と所感(このコンペ文脈での位置づけ)

- 本移植でのデモ評価: VALID 先頭 20 井の**評価ゾーン トラジェクトリ RMSE ≈ 14 ft**
  (early checkpoint `00007913` = 学習途中)。**これは honest な 773 井 CV ではない**ので採否判断には使わない:
  - ① 20 井サブセット・学習途中の参考値(部分集合は楽観化しやすい — リポジトリの CV 鉄則 / exp012 の罠)
  - ② 水平GRを **~12ft ブロック平均した列**で測っており(コンペの 1ft 点ではない)、ブロック内分散が消えるため
    **真の per-1ft RMSE より楽観的**に出る
  - ③ history が PS 列(H_H)に正解を与えるため、採点はその列を除いた **col > H_H** で行っている
- 桁感は **PF(773 CV ≈ 14.8 ft)とほぼ同等**。オフセット井クリギング/cloud-plane(≈12.3 ft)には届かない。
- これは想定どおり: このモデルは **GR + 既知軌跡だけ**を使う「GR 相関ファミリー」で、
  ① GR→TVT のエイリアス壁(GR だけでは層位が一意に決まらない)、② 主役の **空間座標(X,Y)未使用**、
  という二つの制約を PF と共有しているため。
- **画像化の本質的な利得**は「PF が前進コミットで陥る誤分岐を、2D 大域文脈(未来の GR も含む)で
  見直せる」点にある。ただし上記①②は解消しないので、単体で空間系スタックを超える公算は低い。
- 価値があるとすれば、空間系(UK)・尤度系(PF)と誤差構造が独立な **スタックの多様性アーム**としての検証。

---

## 8. ファイル構成

| ファイル | 内容 |
|----------|------|
| [`cnn_sdf_core.py`](cnn_sdf_core.py) | モデル `GeoSteerNet` + データ前処理(ノートブック忠実移植)+ パス解決 + `load_net` |
| [`run_inference.py`](run_inference.py) | 推論ランナー: チェックポイント load → 推論 → パネル PNG + 評価ゾーン RMSE |
| [`make_figures.py`](make_figures.py) | 本資料の解説図 fig1〜fig5 の生成 |
| [`well_ids.py`](well_ids.py) | ノートブックの VALID_ID / TRAIN_ID |
| [`requirements.txt`](requirements.txt) | 依存(transformers==4.49.0 固定の理由付き) |
| [`out/`](out/) | 生成された図・パネル |

学習済みモデル・meta_df は [`pub_nb/cnn-sdf-example/`](../../pub_nb/cnn-sdf-example/)
(`00007913.pth`, `meta_df.typewell.csv`)を参照。

---

## 付録: なぜ画像化するのか / PF との違い(要約)

- **なぜ画像化**: ①未来の GR で過去を直せる(双方向・大域。PF は前進フィルタで誤分岐を後戻りできない)
  ②畳み込み=相互相関そのもの(「波形がどこで揃うか」の探索に最適な帰納バイアス)
  ③マッチング関数をデータから学習(PF の手調整ガウシアン尤度より柔軟) ④SDF=密な滑らかターゲット。
- **PF([EXP/exp011](../exp011/))との違い**: PF は逐次・前進・生成的(パーティクル=位置+レートを再帰更新、
  点ごとガウシアン GR 尤度、手調整パラメータ、不確実性が自然に出る)。CNN-SDF は大域・識別的
  (1 回の順伝播で全 SDF 場、学習済み特徴、不確実性は出ない=デモ単峰)。両者とも GR 相関で X,Y 未使用。
