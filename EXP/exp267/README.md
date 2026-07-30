# exp267 — WARP(exp207 raw)を「チーム共有 typewell fold」で再学習して 773 CV を測り直す

> ユーザ依頼(2026-07-22): CV の group key を [docs/typewell_cv_share/typewell_group_5fold.csv](../../docs/typewell_cv_share/typewell_group_5fold.csv)
> に統一するとチーム方針が決まった。WARP 側を exp267 として実装し 773 CV を計測する。
> full249 側は [exp266](../exp266/README.md)。

## 0. 結論

> # 🔴 本 exp の主要結論は REFUTED(2026-07-22 中に自己反証)
>
> 当初「WARP のクリーン CV = 12.5014、型井リークで +1.19 楽観、ブレンド価値も −1.60→−0.99 に低下」と
> 結論したが、**これは fold2 の学習事故を構造的性質と誤読したもの**だった。以下は反証の実測:
>
> | fold2 の条件 | bestRAW |
> |---|---:|
> | seed_root=49(正準)・EMA基準の早期停止で ep52 打切り ← **本走** | **19.3656** |
> | seed_root=49・100ep 完走 | 18.7831 |
> | seed_root=1049・100ep 完走 | **14.9626** |
> | seed_root=3049・100ep 完走 | 15.8445 |
> | seed_root=4049・100ep 完走 | 14.3907 |
>
> 正準 seed は 100ep 回しても **train loss 自体が他 seed に届かず**(50.8 vs 43.8)、
> 終盤20ep平均は 20.16 = **persistence 床(20.075)より悪い**。悪い最適化 basin に落ちている。
> = 既知の「30fold 中13%が +3〜+7ft 散発破綻」([[warp-ab-variance-floor]])を引いただけ。
>
> **正しい測定は [exp268](../exp268/README.md)**(fold2 非崩壊 seed・早期停止なし・100ep×5fold)で行う。
> 本 README の §5.3 / §5.4 の結論は無効。診断の記録としてのみ残す。

### 参考(事故を含んだままの本走の値。採用しないこと)

| | pooled RMSE | level | swing | PF誤差相関 | PF×WARP blend Δ |
|---|---:|---:|---:|---:|---:|
| 本走 raw(fold2 事故込み) | 12.5014 | 10.2183 | 7.2022 | 0.4441 | −0.9886 |
| 本走 ema(同上) | 12.7536 | — | — | 0.4469 | −0.9066 |
| 参照: exp207 raw(旧 recovered_fold) | 11.3089 | 9.1739 | 6.6129 | 0.3778 | −1.5956 |
| 参照: exp207 ema(旧) | 11.4567 | — | — | 0.4024 | −1.4503 |

### 🟢 本 exp で確定した、有効な知見

1. **早期停止の設計欠陥**: 判定は **EMA val**、報告・採用は **raw val** で不一致。
   fold2 は全 seed で ep50 付近まで persistence 床を彷徨い、そこから初めてブレイクする
   **遅い収束**を示す。EMA が先に頭打ちになるため、**難しい fold ほど優先的に打ち切られる逆選択**が起きる。
   → ユーザ指示で以後は `--patience 999 --epochs 100`(早期停止を無効化)。
2. **WARP は初期値ガチャの影響が大きい**。fold2 の 100ep 完走 4 seed で 14.39〜18.78(sd 1.98)。
   単一 seed の pooled は 11.30〜12.33 の範囲でぶれる。
3. 🟢 監査ゲートは全通過: flat persistence pooled = **15.9099**(完全一致)、型井リーク 0.0%、
   **再現ゲート**(旧 fold ep01 で exp207 と4桁一致)も本走前に通してある。
   → **ハーネス自体は正しい**。壊れていたのは学習の引きだけ。
4. **特徴キャッシュは fold 非依存**で再利用可(§2)。fold 差し替えのコストはゼロ。

![exp267 fold2 診断](exp267_fold2_diagnosis.png)

![exp267 結果(事故込み・参考)](exp267_refold_cv_csv.png)

## 1. 背景 — WARP の fold はどこから来ていたか

WARP 系(exp204/207/229, exp260 GRU)は **我々が設計した分割ではない**。
[exp137](../exp137/recover_honest.py) / [exp140](../exp140/cv_honest.py) で
**公開 U2Net NB の出荷重み5本の挙動から逆推定した分割**(`EXP/exp140/recovered_fold.npy`)を
そのまま引き継いでいる。fold サイズが **169/89/212/149/154** と極端に非均等なのがその証拠で、
typewell 由来でも均等分割でもない。型井リークは 96.7〜100%(平均 98.1%)。

## 2. 方法 — exp207 の忠実コピー + fold 差し替えのみ

[train_warp_refold.py](train_warp_refold.py) は [exp207/train_ema.py](../exp207/train_ema.py) の
**忠実なコピー**で、違いは (1) fold 割当 (2) 出力先が exp267 (3) 監査/再現ゲートの追加 だけ。
モデル・損失・最適化・正規化・checkpoint 選択は 1 文字も変えていない
([[warp-training-is-chaotic-1e-7-grows-to-percent]] — `kv` を2回呼ぶだけで loss が 4% 動く)。

### 特徴キャッシュは fold 非依存(再生成不要・leak-free)

[build_gr_features.py](../exp204/build_gr_features.py) の `build_one(wid)` は fold を引数にも取らず
参照もせず、入力は当該井の `{wid}__horizontal_well.csv` と `{wid}__typewell.csv` のみ。
fold は build 後に `r["fold"] = fold_by_wid[w]` で貼るだけ。
→ **`gr_features_cache.pkl` を再利用して fold キーだけ上書きすればよい**。

正規化 `compute_norm(tr)` は fold ごとに train 側だけで再計算されるので、fold を替えれば自動追従し
val の統計は入らない。

### 生成条件の特定

`oof_raw.npz`(11.3089)を生んだのは docstring の `--epochs 40` ではなく
**`--all-folds --epochs 100 --decay 0.999`**([train_ema100.log](../exp207/train_ema100.log), 8884s)。
exp267 も同一条件。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp267/train_warp_refold.py --repro-gate                              # 再現ゲート(~3分)
$VENV EXP/exp267/train_warp_refold.py --fold-source csv --all-folds --epochs 100 --decay 0.999
$VENV EXP/exp267/plot_results.py --tag csv
```

## 3. ★再現ゲート(本走の前に必ず通す) — PASS

旧 fold・fold0・ep01 だけ回して exp207 の実測値と一致するかを確認する。
学習系が 1e-7 でもズレていれば数%動くので、ここが合わない限り先へ進んではいけない。

| 量 | exp207 実測 | exp267 実測 | 判定 |
|---|---:|---:|:--|
| ep01 loss | 147.696 | **147.6959** | OK |
| val_ema | 14.2711 | **14.2711** | OK |
| val_raw | 14.8914 | **14.8914** | OK |
| flat | 14.2705 | **14.2705** | OK |

→ **exp207 と同一の学習系であることを確認済**。

## 4. 監査ゲート

| ゲート | 期待値 | 実測(csv) |
|---|---|---|
| fold が 773 井を分割 | 155/155/155/154/154 | **OK(未割当0)** |
| typewell_group が fold をまたぐ | 0群 | **0群 / リーク 0.0%** |
| flat persistence pooled | 15.9099 | ⏳(本走末尾で照合) |

## 5. 結果

### 5.1 fold 別

| fold | val井 | flat(床) | bestRAW | bestEMA | Δflat(raw) |
|---:|---:|---:|---:|---:|---:|
| 0 | 155 | 14.2156 | 9.4953 | 9.6090 | −4.72 |
| 1 | 155 | 15.9699 | 10.5491 | 10.7336 | −5.42 |
| **2** | **155** | **20.0752** | **19.3656** | 19.7209 | **−0.71** |
| 3 | 154 | 14.3216 | 9.9042 | 10.2029 | −4.42 |
| 4 | 154 | 14.3630 | 10.7131 | 10.9913 | −3.65 |

### 5.2 pooled

| | pooled | level | swing |
|---|---:|---:|---:|
| exp267 raw(新 fold) | **12.5014** | 10.2183 | 7.2022 |
| exp207 raw(旧 fold) | 11.3089 | 9.1739 | 6.6129 |

flat persistence pooled = **15.9099**(期待値と完全一致)= 集計は公式 773 CV と同一。

### 5.3 🔴 REFUTED — 「fold2 の崩壊は WARP 固有」は誤り

> 以下は事故込みの数値に基づく当初の分析。**fold2 を非崩壊 seed で回すと 14.96 になり、
> skill も 0.25 前後に戻るため、この節の結論は成立しない。**記録として残す。


同じ新 fold で回した full249([exp266](../exp266/README.md))と、fold 難易度で正規化した
`skill = 1 − RMSE/flat` で並べる。

| fold | flat | WARP | WARP skill | full249 | full249 skill |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.216 | 9.495 | 0.332 | 6.585 | 0.537 |
| 1 | 15.970 | 10.549 | 0.339 | 7.923 | 0.504 |
| **2** | **20.075** | **19.366** | **0.035** | 11.761 | 0.414 |
| 3 | 14.322 | 9.904 | 0.308 | 7.877 | 0.450 |
| 4 | 14.363 | 10.713 | 0.254 | 6.667 | 0.536 |
| **fold2 除く平均** | | | **0.308** | | **0.507** |

- **full249 は 0.507 → 0.414 と緩やかに劣化**するだけ。**WARP は 0.308 → 0.035 と崩壊**し、
  実質 persistence と同じになる。同じ fold・同じ難易度なので「fold2 が単に難しい」では説明できない。
- **fold2 の 155 井を除くと exp267 raw の pooled は 10.1884** まで戻る(全体 12.5014)。
  つまり +1.19 の楽観は 5 fold に薄く広がっているのではなく、**fold2 に集中**している。
- 旧 fold でも fold2 は最低 skill(0.22)だったが崩壊ではなかった。新 fold の fold2 は
  **「同じ物理型井・同じ油田の井が train に1本も無い」井だけを集めた fold**。
  WARP は近傍井を参照しない純GR+幾何モデルだが、**型井トークンを入力に取る**ため、
  同じ物理型井が答え付きで学習側にあれば「この型井形状ならこう」という対応を学習できる。
  それが完全に断たれると効かない、という機序と整合する。

### 5.4 🔴 REFUTED — ブレンド価値の低下

> WARP の OOF に fold2 の事故が含まれたまま計算したもの。**無効**。
> 正しい比較は [exp268](../exp268/README.md) の blend_compare で行う。


| | PF誤差相関 | PF×WARP blend RMSE | Δ vs PF単体 |
|---|---:|---:|---:|
| 旧 fold | 0.3778 | 9.1293 | **−1.5956** |
| **新 fold** | **0.4441** | 9.7362 | **−0.9886** |

PF(exp201)は**学習を持たないアルゴリズムで fold 非依存**なので、この2行は
**同じ PF・同じ773井を相手にした公平な比較**になっている。
→ WARP がブレンドに持ち込む上積みは **−1.60 ではなく −0.99**。
誤差相関も上がった(0.378→0.444)。**WARP の脱相関性の一部はリークの産物**だった。
[[blend-gains-come-from-decorrelation-not-arm-polish]] の観点で、
exp249/exp265 の重み(WARP 0.20/0.05)は取り直しが要る。

### 5.5 crash からの復旧

2026-07-22 実行中に PC が落ちた。fold0 は学習完了して重みは保存されていたが OOF は失われたため、
[recover_fold.py](recover_fold.py) で **再学習せず推論だけで復元**した
(`predict_well` は eval モードの決定的推論、`norm` は train 側から決定的に再計算可能)。
復元値は `bestEMA=9.6090 / bestRAW=9.4953` がログと4桁一致することを assert で検証済。
以後は fold ごとに `_ckpt_fold{F}_{tag}.npz` を保存し、再実行時は自動スキップする。

## 6. 留保

- **既存の重み/OOF を上書きしていない**。`HERE` が exp267 を指すコピーなので、
  `warp_{ema,raw}_fold*.pt` / `oof_*.npz` はすべて exp267 配下に出る
  (exp207 から `train_fold` を import すると module-global `HERE` の都合でデプロイ済み重みを壊す。
  exp214 はそれを `train_ema.HERE = HERE` で回避していた)。
- **seed は fold 番号の関数**(`49 + fold*1000`)。fold の中身が変わっても seed 値は 49/1049/… のままなので、
  「同じ seed で別データ」= 分割差と乱数実現差が交絡する。
- **raw checkpoint の探索範囲が EMA の early stopping に従属**している(patience は EMA val でのみ増える)。
  これは exp207 と同一仕様なので A/B は成立するが、raw 単体の最適化ではない。
- best-over-epochs 選択が入っている([[best-over-epochs-is-selection-bias-on-noisy-curves]])。
  これも exp207 と同一なので比較可能性は保たれるが、絶対値は楽観側。
