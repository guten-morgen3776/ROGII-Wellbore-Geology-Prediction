# Wellbore Visualizer

ROGII - Wellbore Geology Prediction のデータを坑井ごとに対話的に眺めるための
Streamlit ビジュアライザ。公式可視化(`docs/assets/official_viz_*.jpg`)を
インタラクティブに再現しつつ、分析向けのタブを追加している。

## 起動

```bash
# リポジトリ直下から
streamlit run viz/viz_data/app.py
```

ブラウザが開いたら、サイドバーで **split**(train/test)と **坑井(well)** を選ぶ。
`input/` を自動参照する。初回は全坑井インデックスを構築して
`viz/.cache/*.parquet` にキャッシュする(train 773 本で数秒)。
データを差し替えた場合は `viz/.cache/` を削除すれば再生成される。

## タブ

| タブ | 内容 |
|---|---|
| 🪨 **断面図** | 坑井軌道(既知=緑 / 評価=橙)・座標・地層断面(6トップ + バンド塗り)・PS点を鉛直断面(沿軸水平距離 s × Z)に重ねる。公式可視化の左下に相当。3D 軌道も表示可。 |
| 📊 **TVT–GR マッチング** | 水平坑井 GR を TVT 軸へ投影し Typewell GR と照合。地層境界(Typewell の Geology 遷移)を破線表示。toe 付近 last 200ft のズームと、既知ゾーンの GR 一致散布図つき。 |
| 🗺️ **坑道マップ** | 全坑井の水平座標(X,Y)プロット。選択井=赤・近傍井=青・残り=灰の軌跡、重心を任意指標で色分け。最近傍 k 井の距離テーブル。どこにどの坑井が近いか一目で分かる。 |
| 📈 **ログ vs MD** | TVT / Z / GR / 傾斜(|dZ/dMD|)を MD 軸で。PS点の縦線と評価ゾーンの網掛け。 |
| 🤝 **近傍井比較** | 空間的に近い坑井の TVT 構造を沿軸水平距離 s 軸で重ねる。オフセット井の空間コヒーレンス(level/傾斜の類似)を確認する分析ビュー。 |
| 📐 **データセット統計** | well長 / 評価点数 / GR欠損率 / offset / 方位 / TVTレベルの分布と、全坑井サマリ表。 |

## 幾何の定義(`wellbore_data.py`)

- **方位 azimuth**: heel(始点)→ toe(終点)の水平変位の向き(北基準・東正, deg)。
- **沿軸水平距離 s**: (X,Y) を方位ベクトルへ射影した距離 [ft]。断面図の横軸。
  鉛直/ビルド区間では s≒0 のまま Z が落ちる(ホッケースティック形)。
- **地層トップ列**(ANCC..BUDA, 訓練のみ): 各 MD での地層境界の Z 深度。
- **地層境界(TVT軸)**: Typewell の `Geology` ラベルが切り替わる TVT。

## 構成

```
viz/
├── app.py            … Streamlit アプリ(タブ・図)
├── wellbore_data.py  … ロード・幾何計算・全坑井インデックス
├── README.md
└── .cache/           … インデックスの parquet キャッシュ(.gitignore 済)
```

## メモ

- **test 坑井**は地層トップ列と TVT 真値が無いため、断面図は軌道のみ・
  GR マッチングは既知ゾーンのみ・近傍井 TVT 比較は省略(train で確認)。
- 必要パッケージ: `streamlit`, `plotly`, `pandas`, `numpy`, `pyarrow`(キャッシュ)。
</content>
