# exp271 — WARP(exp207 raw)を wody の `geo_kmeans_5fold` で再学習して 773 CV を測り直す

> ユーザ依頼(2026-07-23): チームメイト wody の CV 分割 [wody_wody/geo_kmeans_5fold.csv](../../wody_wody/geo_kmeans_5fold.csv)
> で full249([exp270](../exp270/README.md))と exp207 raw WARP を再学習する。WARP 側が本 exp271。
> seed 戦略はユーザ確認で **単一 seed**(「不穏な兆候があったら知らせて」)→ canonical **49** を採用。
> 前段: [exp207](../exp207/README.md)(legacy fold, raw 11.3089)/ [exp268](../exp268/README.md)(共有 typewell fold, raw 11.6469)。

## 0. 結論

| fold 分割 | WARP raw 773 CV | PF誤差相関 | PF×WARP blend Δ | seed | 型井リーク | 出所 |
|---|---:|---:|---:|---:|---:|---|
| `legacy` recovered_fold | 11.3089 | 0.378 | −1.60 | 49 | 98.1% | exp207 |
| **★geo_kmeans(wody)** | **11.0542** | **0.404** | **−1.600** | **49** | 96.5% | exp271 |
| `typewell` 共有 fold(0%リーク) | 11.6469 | 0.392 | −1.441 | 1049 | 0.0% | exp268 |

1. ★**geo_kmeans 上の WARP raw CV = 11.0542**(全5fold **🟢健全・崩壊なし**、seed49・100ep・早期停止なし、118.7分)。
   同じ seed49 の legacy fold(11.3089)と **同じ「高リーク帯」**(Δ−0.25 は WARP の fold分散フロア sd1.57 内=ノイズ)。
   リークを断った typewell fold(11.6469)より **−0.59 楽観**。= full249([exp270](../exp270/README.md))と同じ構図。
2. 🟢 ★**exp268 で崩壊した fold2 が geo では崩壊しない**(むしろ最良の 10.06)。exp268 は typewell fold2 が
   「同じ油田の井が train に1本も無い真の外挿」で seed49 が悪い basin に落ちた(18.78)。geo の fold2 は
   **油田仲間が train に残る**(型井リーク96.5%)ので難しくなく、seed49 のまま綺麗にブレイクした(ep28頃)。
   → **geo は seed 選択の罠を回避できる**が、それは「難しい外挿 fold を作らないから」= リークの裏返し。
3. 🟢 ★**脱相関(blend 価値)は分割で不変**。PF×WARP blend Δ = geo **−1.600** = legacy −1.60(typewell −1.441)、
   PF誤差相関も 0.378/0.404/0.392 とほぼ同水準。**WARP をブレンドに入れる価値は fold を変えても変わらない**
   ([[exp268]] の「WARP 重みは refold でほぼ動かない(−0.007)」と整合)。
4. 🟢 再現ゲート PASS(legacy/fold0/ep01 で loss 147.6959=exp207 の 147.696、val_ema/val_raw/flat 全4桁一致)
   = exp271 の WARP は **exp207 と 1 文字も違わない学習系**。集計 flat=15.9099 完全一致。

★**11.05 を「typewell より良い/geo で WARP が強い」と読んではいけない**。geo は型井リークを残す分割で、WARP の
raw 誤差の 66% は井別 level offset([[exp228]])= リークが埋める部分。**honest(リークフリー)な WARP raw の真値は
依然 typewell fold の 11.65**。geo は地理層化だが**このコンペ主要リーク経路(型井=油田 datum)を塞がない**。

![exp271 結果](exp271_geo_refold_cv.png)

## 1. 設定(exp268 と fold・seed 以外は不変)

| 項目 | 値 | 理由 |
|---|---|---|
| fold | wody geo_kmeans(`wody_wody/geo_kmeans_5fold.csv`)| ユーザ依頼 |
| seed_root | **49**(canonical exp207)| ユーザ「単一 seed」。1049 は exp268 が typewell-fold2 用に選んだ値で geo に根拠が無いため 49 |
| epochs / patience | **100 / 999**(早期停止なし)| exp268 で確立(早期停止は難 fold を優先的に殺す逆選択) |
| batch/lmax/lr/decay/typewell | 8 / 2560 / 1e-3 / 0.999 / ON | exp204/207/267/268 と不変 |

モデル・損失・最適化・正規化・checkpoint 選択は exp207 と同一。**違いは fold と(exp207 比で)早期停止の無効化だけ**。
特徴キャッシュ([exp204/gr_features_cache.pkl](../exp204/gr_features_cache.pkl))は自井データのみ参照で fold 非依存=leak-free 再利用。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp271/train_warp_geo.py --repro-gate     # exp207 と同一系か1ep検証(PASS)
$VENV EXP/exp271/train_warp_geo.py --all-folds      # 本番(7122s ≈ 118.7分)
$VENV EXP/exp271/plot_results.py
```

## 2. 崩壊監視(ユーザ指示「不穏な兆候があったら知らせて」)

[train_warp_geo.py](train_warp_geo.py) の `health_check()` が各 fold 完了時に判定:
- best_raw > 0.90×flat(床にほぼ張り付き) / tail20平均 ≥ flat(収束後も persistence より悪い)のいずれかで警告。

**結果 = 全5fold 健全(警告0件)**:

| fold | flat(床) | best_raw | Δflat | best ep | 終盤20ep平均 | sd | 判定 |
|---:|---:|---:|---:|---:|---:|---:|:--|
| 0 | 17.1988 | 11.2209 | −5.98 | 93 | 11.430 | 0.16 | 🟢 |
| 1 | 14.7434 | 11.1535 | −3.59 | 71 | 11.532 | 0.20 | 🟢 |
| 2 | 14.4430 | 10.0586 | −4.38 | 78 | 10.580 | 0.26 | 🟢 |
| 3 | 17.6440 | 11.5517 | −6.09 | 94 | 11.854 | 0.24 | 🟢 |
| 4 | 15.2393 | 11.2411 | −4.00 | 82 | 11.635 | 0.24 | 🟢 |

全 fold が persistence 床を Δ−3.6〜−6.1 で明確に下回る。exp268 typewell fold2(床20.08 に対し seed49 で 18.78=+崩壊、
seed1049 でも 14.96)のような床張り付きは無い。

## 3. pooled(773 honest OOF)

| variant | standalone CV | PF誤差相関 | PF×WARP blend(w_pf, RMSE, Δ) |
|---|---:|---:|---|
| **raw** | **11.0542** | 0.4044 | w0.55 → 9.1251(Δ **−1.5997**)|
| ema | 11.2173 | 0.4051 | w0.55 → 9.1954(Δ −1.5294)|

flat persistence pooled = **15.9099**(完全一致=集計は公式773 CV と同一)。raw が ema を僅かに上回るのは
exp207 と同傾向(ノイジー val の min 選択で raw が楽観側、EMA の実利は checkpoint 再現性)。

## 4. 含意(チーム CV 方針として)

- **geo_kmeans は WARP に対してもリーク保護をほぼ与えない**。同 seed49 の legacy fold と同帯(11.05≈11.31)で、
  honest な typewell fold(11.65)より 0.59 楽観。full249(exp270)の +0.39 と同じ「型井 datum リーク」機序。
- 🟢 **ただし WARP アームの blend 価値(脱相関 Δ−1.60)は fold 不変**なので、どの CV で測っても
  「WARP を PF に足す」判断は揺らがない。**採否判断に使う CV としては geo でも typewell でも結論同じ**。
- ★**geo は seed ガチャの罠を消す**副次効果がある(難しい外挿 fold を作らない)。単一 seed で回すなら geo は
  exp268 のような fold2 事故を踏みにくい。ただしそれは honest 難易度を下げているのと表裏一体。

## 5. 留保

- **seed の交絡**: geo(seed49)vs typewell(seed1049)は seed が違う(exp268 が typewell-fold2 崩壊回避で 1049 を選んだため)。
  seed 一致の clean 比較は geo(49)vs legacy(49)で、両者 11.05 vs 11.31(共に高リーク帯)。leak-free の typewell 11.65 は別 seed。
- **単一 seed のガチャは残る**([[warp-ab-variance-floor]] sd1.57 / fold ごとの当たり外れ)。原理解は multi-seed 平均だが本 exp はユーザ指示で単一 seed。
- best-over-epochs の選択バイアス([[best-over-epochs-is-selection-bias-on-noisy-curves]])は raw 側に残る(早期停止を外した分探索範囲が広い)。全 fold の val 曲線を `hist_fold*_geo.json` に保存済。
