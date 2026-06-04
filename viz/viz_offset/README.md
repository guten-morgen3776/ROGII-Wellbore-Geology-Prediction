# Offset-Spatial プロセス・ビジュアライザ

[`EXP/exp004`](../EXP/exp004/) の **オフセット井 空間構造による TVT 予測**

```
TVT = -Z + form_f(X,Y) + b_f
      └既知┘  └近傍オフセット井の地層トップに当てた距離重み付き1次平面┘  └PSで校正(既知ゾーン)┘
```

が、1 坑井について **どう組み立てられるか** を、近傍探索 → ピックアップ → 平面フィット →
ドリフト復元 → 地層統合 → 後処理の順に 1 ステップずつ眺めるための Streamlit アプリ。
「近傍の坑道からいくつか選んで構造ドリフトを復元する」手順を理解するための教材。

## 起動

```bash
# リポジトリ直下から
streamlit run viz/viz_offset/app.py
```

サイドバーで **対象坑井**(既定 `0a57a29c`)と **K / BLEND_L / DRIFT_CAP**(exp004 のハイパラ)を選ぶ。
初回のみ train 全 773 坑井から reference(地層トップ点群)を構築し `viz_offset/.cache/*.parquet`
にキャッシュする(数十秒)。データ差し替え時は `.cache/` を消せば再生成。

## ステップ(タブ)

| ステップ | 内容 |
|---|---|
| ① **全体像** | 緑(既知)から橙(評価ゾーン)を当てる問題設定と式。flat persistence が取り逃す「構造ドリフト」を狙うことを確認。 |
| ② **近傍探索** | 対象井 median (X,Y) に近い train 坑井を **K 本**選ぶ(自分は除外)。全坑井マップ + 距離テーブル。 |
| ③ **オフセット点群** | 近傍井の地層トップ点群(間引き)と距離重み `pw`。**1 本の点はほぼ一直線 → K≤2 で平面退化**を視覚化(K を 1,2 にして体験)。 |
| ④ **平面フィット form_f** | 近傍点群へ距離重み付き 1 次平面 `depth≈aX+bY+c` を WLS で当てる。3D で平面・点群・対象井で復元した面を表示。係数 a,b,c。 |
| ⑤ **軌跡へ復元** | ④の `(a,b,c)` を軌跡の (X,Y) で読み `base=−Z+form_f`→PS アンカー→`p`。**流れ図**(④→⑤の受け渡し)＋ 3 段分解: ①復元 TVT / ②**ドリフト内訳** `Δ(−Z)`(既知幾何) + `Δform_f=a·ΔX+b·ΔY`(**平面の寄与**) / ③和=予測 vs 真。巨大な −Z と form_f が打ち消し合い残差にドリフトが乗る、を具体値で。 |
| ⑥ **6地層統合 + b_f** | 6 地層ぶんの平面をまとめる 3 段:(1)**勾配ベクトル**図と軌跡方向勾配 `g∥`(矢印が重なる=平行層)/(2)**アンカー前 base_f→アンカー後 p_f の収束**で `b_f`(高さ `c` 消去)を可視化/(3)`wts∝1/(knerr+1)` 加重平均。非平行の対照例 `071d7b45`。 |
| ⑦ **後処理** | drift cap(±DRIFT_CAP)→ flat ブレンド `wgt=damp·exp(−dist/L)` → damp(既知フィット悪→flat寄り)の 3 段を分解。 |
| ⑧ **結果** | 最終予測 vs 真値 vs flat と評価ゾーン RMSE。空間予測が flat に勝っているかを誤差曲線で確認。 |

## 構成

```
viz_offset/
├── app.py            … Streamlit(①〜⑧の過程)
├── offset_engine.py  … exp004 を忠実再現し中間生成物(trace)を返すエンジン
├── README.md
└── .cache/           … reference(ref/cloud)の parquet キャッシュ(.gitignore 済)
```

## 忠実性

`offset_engine.predict_well_traced()` は [`exp004_offset_spatial.predict_well`](../EXP/exp004/exp004_offset_spatial.py)
と **ロジック・定数(K=3, L=40000, STEP=25, DRIFT_CAP=100, MIN_NB_PTS=10)を一致** させてある。
最終予測が一致することは次で検証できる(`max|diff|=0`):

```bash
python viz_offset/offset_engine.py 0a57a29c   # 末尾に exp004 との照合結果を表示
```

## メモ

- 対象は **train 坑井のみ**(TVT 真値と地層トップ列が必要)。reference も train から作る(リーク制御)。
- 既定坑井 `0a57a29c` は K=3 で近傍=`4caa7289, 6ede926a, e45a2a62`、評価ゾーン RMSE は
  空間 ≈ 4.88 vs flat ≈ 6.95(−30%)。6 地層がほぼ平行で予測が一致する好例。
- 必要パッケージ: `streamlit`, `plotly`, `pandas`, `numpy`, `pyarrow`(キャッシュ)。
```
