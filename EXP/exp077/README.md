# exp077 — 最小CNN-SDF 特徴量試行錯誤ハーネス(概算RMSE 高速算出)

## 施策

CNN-SDF の **入力チャネル(=特徴量)を足し引きして概算 honest-ish CV RMSE を数分で得る**
最小ハーネス。小モデル(小型UNet ~59K params)+ 井サブセット + 少epoch で回し、
「この特徴量は効くのか?」の **方向性** を素早く見るためのもの。

[exp042](../exp042/)/[exp043](../exp043/) で確立した「CNN-SDF の最小骨格」だけを残した実装:

- 入力: 2D GRパネル(型井GRを横展開 × 水平GRを縦展開) + history
- ターゲット: `SDF[i,j] = (h_tvt[j] - t_tvt[i]) / 40`, clip(±3) に **masked-MSE**
- デコード: 各 future 列で `argmin_i |SDF[i,j]|`(既定は PS点アンカー付き **貪欲Viterbi**)
- 評価: 評価ゾーン(`TVT_input=NaN`)の **per-1ft RMSE** をプール集計

## ★ 使い方

```bash
PY=EXP/exp042/.venv/bin/python      # torch 2.12 + MPS

# 最小(exp042 デモ相当, 3ch)
$PY EXP/exp077/quick_rmse.py --n-wells 150 --epochs 6 --features t_gr h_gr history

# 特徴量を足して比較(明示GR差 + dGR + 幾何Z)
$PY EXP/exp077/quick_rmse.py --n-wells 150 --epochs 6 \
    --features t_gr h_gr history gr_diff t_dgr h_dgr h_z --fig

$PY EXP/exp077/quick_rmse.py --list-features   # 使えるチャネル一覧
$PY EXP/exp077/quick_rmse.py --smoke           # 配管確認(極小)
```

**特徴量の足し方** = [quick_rmse.py](quick_rmse.py) の `FEATURE_REGISTRY` に
`name -> (ctx)->（T,H)配列` を1行足すだけ。スケールは `build_panel` 側で各チャネルごとに
valid領域で標準化するので、生の物理量をそのまま返してよい。現状で使えるチャネル:

`t_gr` `h_gr` `history` / `gr_diff` / `t_dgr` `h_dgr` / `t_gr_s` `h_gr_s` /
`h_z` `h_dz` `h_md`(井内幾何) / `coord_t` `coord_h`(CoordConv)

各 run は `feature_sweep_log.jsonl` に1行追記される(features / val_rmse / pers_rmse / delta)。

## 結果(動作検証 / 概算)

| features | n_wells | epochs | model RMSE | pers RMSE | Δ(model−pers) |
|---|---|---|---|---|---|
| t_gr, h_gr, history(最小3ch) | 150 | 6 | 15.64 | 15.13 | **+0.52** |
| +gr_diff, t_dgr, h_dgr, h_z(7ch) | 150 | 6 | 15.52 | 15.13 | **+0.40** |

- 150井×6epoch = **約21秒**(MPS)。特徴量イテレーションに十分な速さ。
- **persistence アンカー = 15.13**(サブセットでも~15付近に乗る → 集計ハーネスは健全。
  773フルなら 15.9099)。同一 held-out で併測するので **Δ で相対比較**できる。
- 小CNN-SDF は SDF-loss 1.09→0.74 と学習し、val は persistence床(Δ+0.4〜0.5)に張り付く。
  図([fig_val_preds.png](fig_val_preds.png))でも **傾向は部分的に追う(persistenceと違う挙動)が床は越えない**。
  → [exp043](../exp043/)(honest 15.04)/[exp046](../exp046/)/[exp063](../exp063/) の結論を最小構成で再現。

## ★ 注意(CV鉄則, CLAUDE.md / exp012 の実害)

- **サブセットRMSE は楽観化する。** 本ハーネスは **方向性の素早い確認専用**で、
  **採否・優劣の最終判断は必ず 773フル(Kaggle)で**行うこと。
- そのため絶対値でなく **同一 held-out の persistence に対する Δ** を相対指標として見る。
  persistence pooled が ~15 から乖離したら集計バグを疑う(773フルなら 15.9099 と一致するはず)。
- leak-free: 学習/検証の分割は `EDA/typewell_groups.csv`(54群)の **型井群単位 Group 分割**。
  group csv 不在時は well 単位 split に fallback(WARN・さらに楽観化)。

## 設計メモ(なぜこの最小骨格か)

[exp042〜065](../../docs/all_exps.md) の検証で「~15を出すCNNの load-bearing は
①収束まで学習 ②2D GR相関パネル ③SDFターゲット ④連続性デコード」、
バックボーン/3ch↔21ch/損失精緻化/aug は **decorative(held-out で~15不変)** と判明済。
本ハーネスはその load-bearing だけを小モデルで実装し、③④を固定して
**①②の「特徴量」だけを差し替えて効果を測る**ことに特化している。

## GR差ヒートマップ ↔ SDF場 の関係図([fig_heatmap_sdf.png](fig_heatmap_sdf.png))

[`make_heatmap_sdf_fig.py`](make_heatmap_sdf_fig.py) は [fig_argmin.png](fig_argmin.png) と
**同一6坑井**(held-out)について、CNN-SDF の核を3パネルで可視化する:

- **[1] GR差ヒートマップ** `(h_gr[j]-t_gr[i])/40`(モデル入力の素) … 1列に**複数の白い谷=GRエイリアス**。
  どの谷が本物かGRだけでは決まらない。
- **[2] ターゲットSDF** `(h_tvt[j]-t_tvt[i])/40`(理想) … 符号付きで**1列にゼロ交差1本**=真軌道(緑線)。
  「ノイジーで多峰な[1] → 単一交差の滑らかな[2]」という写像こそ CNN が学ぶ関係。
- **[3] 予測SDF**(学習済小モデル) … held-out では場が滲み・飽和し、**argmin(橙破線)が彷徨う**
  = [fig_argmin.png](fig_argmin.png) が 38ft になる理由を場のレベルで説明。

→ 「GR(=[1])は谷が多すぎて held-out で一意化できない/[2]への写像が転移しない」= aliasing壁の可視化。

## ファイル

[`quick_rmse.py`](quick_rmse.py)(本体: 読込/特徴量レジストリ/小モデル/概算CV/図) /
[`make_heatmap_sdf_fig.py`](make_heatmap_sdf_fig.py)(ヒートマップ↔SDF関係図) /
`feature_sweep_log.jsonl`(特徴量比較ログ・追記) /
`fig_val_preds.png`(held-out 予測図) / `fig_anchored.png`・`fig_argmin.png`(decode比較) /
`fig_heatmap_sdf.png`(GR差ヒートマップ↔SDF場)
