# exp284 — CNN-SDF v3.51 + `ensemble_submit.ipynb` の 773 CV 実測と利得の切り分け

**日付**: 2026-07-28
**対象**: [wody_wody/kaggle_infer_v3.51](../../wody_wody/kaggle_infer_v3.51/) と [wody_wody/ensemble_submit.ipynb](../../wody_wody/ensemble_submit.ipynb)
**目的**: 本人主張の「ローカル OOF pooled ≈ 7.448 ft」を我々のハーネスで再現し、
そこに乗っている 3 つの変更 —— **(A) far-FP loss / (B) 2版アンサンブル / (C) dual decode** ——
のどれが効いているかを要因計画で切り分ける。さらにそれが **team blend の利得に変わるか**まで測る。

---

## 0. 結論(先に)

| 問い | 答え |
|---|---|
| 7.448 は再現するか | **YES**。`avg_fused` = **7.4508 ft**(差 +0.003 は本人側 npz の float16 丸め) |
| exp264(v3.1 argmin, 実測 LB 6.3)からの総改善 | **8.0830 → 7.4508 = −0.632 ft**(井bootstrap P=1.000) |
| **(A) far-FP loss(v3.1→v3.51)の寄与** | 🔴 **ゼロ**。−0.058(argmin)/ **+0.078**(vit_best)/ **+0.179**(vit_e264)と**符号が復号で反転**、全て CI が 0 をまたぐ |
| **(B) 2版アンサンブルの寄与** | 🟢 **−0.42 〜 −0.52**(P=1.000)。**総改善の 82%** |
| **(C) dual decode の寄与** | 🟡 v3.1 単独では −0.159 だが、**アンサンブル下では −0.057 に縮む**(冗長) |
| アンサンブル利得の正体 | **純粋な脱相関**。ρ(v3.1,v3.51 誤差)=0.746、理論値 σ√((1+ρ)/2)=7.5244 vs 実測 7.5081 = **誤差 0.016 ft で一致** |
| **単体 −0.63 は blend 利得に乗るか** | 🟡 **23% だけ**。4arm 6.8110 → **6.6568**(**−0.154**)。ρ_level は 0.516→0.546 と**わずかに悪化**(縮みの副作用) |
| v3.51 単独への差し替え価値 | 🔴 **6.8110 → 6.8111 = ±0.000**(井bootstrap **P(改善)=0.477** = コイン投げ)。far-FP loss は blend でも非レバー |
| 推奨 | **`avg_argmin_sg`(2版平均 + argmin + savgol)= 6.6568**。CV最良の `avg_fused`(6.6582)と**統計的に tie**(P=0.453, CI±0.015)で、**viterbi を含まない分 public LB リスクが小さい** |
| ⚠️ コスト | 2版アンサンブルは **推論が 2 倍**(fold平均5モデル → 10モデル)。Kaggle 9h 枠への影響を要確認 |

---

## 1. STEP 0 — ★リーク・ゲート(これが通らなければ全部無意味)

`ensemble_submit.ipynb` は **v3.1 と v3.51 の OOF マップを井ごとに平均**する。
両版の fold 割当が食い違えば、ある井について片方の版はその井を train で見ている = **リーク**。

- v3.1 : `CV_SPLIT_STRATEGY="geo_kmeans"` → 実行時に KMeans(seed=5)+StratifiedGroupKFold
- v3.51: `CV_SPLIT_STRATEGY="fixed_csv"` → [geo_kmeans_5fold.csv](../../wody_wody/geo_kmeans_5fold.csv) を読むだけ

[check_folds.py](check_folds.py) で 3 者を突合:

| 比較 | 結果 |
|---|---|
| v3.1 geo_kmeans 再計算 vs 本人ノート fingerprint | **一致**(fold サイズ 154/155/155/155/154、typewell group 144/152×4、geo cluster 5) |
| fixed_csv vs geo_kmeans 再計算 | **773/773 一致(mismatch 0)** |
| fixed_csv vs exp264/folds.json | **773/773 一致** |

→ **GATE PASS**。2版アンサンブルは honest。7.448 という測定自体は有効。

> 補足: v3.51 の `CV_SPLIT_CSV` の既定解決先 `code/data/splits/geo_kmeans_5fold.csv` は
> **バンドルに同梱されていない**。port では env `ROGII_SPLIT_CSV` で差せるようにした(PATCH 3)。

---

## 2. STEP 1 — 15 セルの要因計画(版 3 × 復号 5)

[run_matrix.py](run_matrix.py)。**同一の井ループから**全セルを出すので、セル間の差は復号/版だけに帰属する。

### port は v3.51 コード 1 本、重みだけ差し替え

v3.1 と v3.51 の差分は (a) config の `SEG_FAR_FP_*`/`CV_SPLIT_*`、(b) `dataset.py` の CV 分割関数、
(c) `model.py` の `do_masked_seg_loss`(**学習時のみ**)の 3 つで、**推論 forward 経路は byte 同一**。
アーキ関連 config(`USE_*`/`DROPOUT_*`/`CORRELATION_*`/`H_*`/`T_*`)も完全一致 → state_dict 互換。
実行時に `strict=True` で missing/unexpected 0 を assert している。

### ★内蔵の陰性対照

| セル | exp284 実測 | exp264 記録 | Δ |
|---|---|---|---|
| `v31_argmin` | **8.0830** | 8.0830 | **+0.0000** |
| `v31_vit_e264` | **8.1946** | 8.1946 | **+0.0000** |

→ 単一 port 仮定は正しく、exp284 の数値は exp264 と**同一スケール上で直接比較できる**。

### 結果: 773井 honest OOF pooled RMSE (ft)

| 復号 \ 版 | v3.1 | v3.51 | **2版平均** |
|---|---|---|---|
| `argmin`（exp264正準 / 実測LB 6.3） | **8.0830** | 8.0256 | 7.5081 |
| `argmin_sg`（+savgol 101,3） | 8.0679 | 8.0151 | **7.4904** |
| `vit_e264`（w=1, pen=.10 / 実測LB 6.943） | 8.1946 | 8.3732 | 8.0000 |
| `vit_best`（w=0, pen=.05） | 7.9086 | 7.9865 | 7.4851 |
| `fused`（.5·vit_best + .5·argmin_sg） | 7.9245 | 7.8678 | **7.4508** ← 出荷レシピ |

![decomposition](exp284_decomposition.png)

---

## 3. STEP 2 — 何が効いているか

井 out-of-bag bootstrap(n=10,000、Δ<0 が改善)。

### (A) far-FP loss ＝ 🔴 非レバー

| 復号 | v3.1 → v3.51 | Δ | 95%CI | P(改善) |
|---|---|---|---|---|
| argmin | 8.0830→8.0256 | −0.058 | [−0.430,+0.309] | 0.611 |
| argmin_sg | 8.0679→8.0151 | −0.053 | [−0.427,+0.318] | 0.603 |
| vit_best | 7.9086→**7.9865** | **+0.078** | [−0.397,+0.611] | 0.392 |
| vit_e264 | 8.1946→**8.3732** | **+0.179** | [−0.214,+0.567] | 0.182 |

**符号が復号で反転し、全 CI が 0 をまたぐ**。far-FP は seg の遠方 FP を叩く loss なので、
**seg を cost に使う `vit_e264`(seg_w=1)で最も悪化している**のが示唆的
—— ghost を消したことで seg が Viterbi の情報源として痩せた可能性。いずれにせよ **v3.51 は「より良いモデル」ではない**。

### (B) 2版アンサンブル ＝ 🟢 本体(総改善の 82%)

| 復号 | 単独最良 → avg | Δ | 95%CI | P(改善) |
|---|---|---|---|---|
| argmin | 8.0256→7.5081 | **−0.517** | [−0.747,−0.282] | **1.000** |
| argmin_sg | 8.0151→7.4904 | **−0.525** | [−0.768,−0.282] | **1.000** |
| vit_best | 7.9086→7.4851 | −0.424 | [−0.647,−0.219] | **1.000** |
| fused | 7.8678→7.4508 | −0.417 | [−0.692,−0.144] | 0.998 |

### (C) 復号 ＝ 🟡 小さく、しかもアンサンブルと冗長

| 効果 | v3.1 | 2版平均 |
|---|---|---|
| `savgol` を足すだけ | −0.015 (P=0.92) | −0.018 (P=0.98) |
| `vit_best` vs `argmin` | **−0.174** (P=0.999) | −0.023 (P=0.71) |
| `vit_best` vs `vit_e264` | −0.286 (P=0.993) | −0.515 (P=1.000) |
| `fused` vs `vit_best` | +0.016 (P=0.29) | −0.034 (P=0.92) |
| **`fused` vs `argmin`(=dual decode 全体)** | **−0.159** | **−0.057** |

★ 復号 3 種の誤差相関(点単位)は **vit_best↔argmin_sg = 0.980 / vit_best↔argmin = 0.981**。
**復号の違いは別アームではなく、同じアームの平滑化の差**にすぎない。
「dual decode」の実体は *argmin のパスを平滑化する* ことで、
`vit_best`(平滑化を Viterbi の遷移ペナルティで入れる)と `argmin_sg`(後段 savgol で入れる)は**互換の 2 実装**。
だから両者を混ぜる `fused` の追加利得は −0.034 しかない。

### アンサンブル利得は「脱相関」で完全に説明できる

等分散なら `RMSE_avg = σ·√((1+ρ)/2)`。

| 復号 | ρ(点) | 理論予測 | 実測 avg | 差 |
|---|---|---|---|---|
| argmin | 0.7455 | 7.5244 | 7.5081 | −0.016 |
| argmin_sg | 0.7478 | 7.5175 | 7.4904 | −0.027 |
| vit_best | 0.7777 | 7.4929 | 7.4851 | −0.008 |
| fused | 0.7796 | 7.4483 | 7.4508 | +0.003 |
| **vit_e264** | 0.7088 | 7.6572 | **8.0000** | **+0.343** ⚠ |

argmin 系は理論値と **0.03ft 以内で一致** = 利得は純粋に「2 draw の平均」。
唯一 `vit_e264` だけ理論から大きく外れる —— **マップを平均してから経路復号する非線形性**が効くケースで、
seg を強く使う復号ほどアンサンブルと相性が悪い。

![level/swing + decorrelation](exp284_level_swing_decorr.png)

### level / swing

| セル | total | level | swing | level寄与 |
|---|---|---|---|---|
| v31_argmin | 8.0830 | 5.9009 | 5.5240 | 53.3% |
| avg_argmin | 7.5081 | 5.5572 | 5.0487 | 54.8% |
| avg_fused | 7.4508 | 5.5476 | 4.9738 | 55.4% |

利得は level(−0.35)と swing(−0.55)の**両方**から出ており、片方の相殺で見かけ上動かない
という [[exp282]] 型の罠は起きていない。ただし **level が依然 55%** を占める構図は不変。

---

## 4. STEP 3 — blend 価値(で、採用するのか)

[blend_value.py](blend_value.py)。ゲート: G1 flat persistence 15.9099 ✅ / G2 drift 整列 0.0009ft ✅ /
G3 exp259 3arm 再現 SLSQP 7.5171・grid 7.5177(記録 7.5173、差 −0.0002)✅。

### exp249 3arm(full249+warp_ms+hmm = 7.5171)に足す

| 追加アーム | standalone | blend | gain | w |
|---|---|---|---|---|
| `exp264_argmin`（現行 = exp265 の SDF アーム） | 8.0830 | 6.8110 | −0.706 | 0.433 |
| `e284_v351_argmin`（far-FP のみ） | 8.0256 | **6.8111** | −0.706 | 0.434 |
| `e284_avg_argmin` | 7.5081 | 6.6670 | −0.850 | 0.513 |
| **`e284_avg_argmin_sg`** | 7.4904 | **6.6568** | **−0.860** | 0.515 |
| `e284_avg_vit_best` | 7.4851 | 6.6818 | −0.835 | 0.518 |
| `e284_avg_fused`（出荷レシピ） | **7.4508** | 6.6582 | −0.859 | 0.523 |

**差し替え効果(4arm 同士の入れ替え)** — [swap_boot.py](swap_boot.py)、井 out-of-bag bootstrap n=400、**重みは各リサンプルで再最適化**

| 差し替え | 6.8110 → | Δ | 95%CI | P(改善) |
|---|---|---|---|---|
| `exp264_argmin` → **`e284_avg_argmin_sg`** | **6.6568** | **−0.154** | [−0.259,−0.053] | **1.000** |
| `exp264_argmin` → `e284_v351_argmin`（far-FP のみ） | 6.8111 | +0.000 | [−0.159,+0.159] | **0.477** 🔴 |
| `e284_avg_argmin_sg` → `e284_avg_fused` | 6.6582 | +0.001 | [−0.014,+0.016] | 0.453 |

- **far-FP loss の差し替えは P=0.477 = 完全なコイン投げ**。CI も ±0.16 で対称。**blend でも非レバー確定**。
- **`fused` と `argmin_sg` は tie**。CI が ±0.015 と非常に狭い(同一マップの復号違いなので paired 誤差が小さい)ので、
  これは「差が測れない」ではなく「**本当に差が無い**」。→ §5 の選択が **CV コストゼロ**であることの根拠。

### ★単体 −0.63 のうち blend に乗るのは −0.15(23%)だけ

ρ_level が **0.516 → 0.546**(vs full249)と**わずかに上がっている**のが理由。
2版平均は **同族 2 draw を縮めた**ものなので共通成分が残り、既存アームとの相関がむしろ増す
([[exp278-hard-well-correlation-is-shared-shrinkage]] と同じ機序)。
[[material-arm-choose-by-correlation-not-standalone]] の教訓どおり、**単体スコアの改善幅で blend 利得を見積もってはいけない**。

### 両方入れる価値はない

`3arm + exp264_argmin + e284_avg_argmin_sg` の 5arm = **6.6563**(w(exp264)=0.026)。
`e284_avg_argmin_sg` 単独の 6.6568 に対し **−0.0005** で、実質ゼロ。**差し替えであって併用ではない**。

![blend](exp284_blend.png)

---

## 5. どれを出すか — `fused` ではなく `argmin_sg` を推す

CV 上は `avg_fused`(blend 6.6582)と `avg_argmin_sg`(6.6568)は**統計的に tie**
(Δ=+0.0014、CI[−0.014,+0.016]、P=0.453)。決め手は **public LB のリスク非対称性**:

[[exp264]] の実測 LB anchor は **argmin 6.3 / viterbi 6.943**。CV 差は +0.111 しかなかったのに
**LB 差は +0.643 = 約 6 倍に増幅**した。つまり **viterbi 系復号は public 52井で CV より大きく罰される**。
`avg_fused` は予測の 50% が `vit_best`(Viterbi)由来なので、この増幅を半分だけ被る。
`avg_argmin_sg` は argmin + 線形平滑のみで **Viterbi をまったく含まない**。

→ **CV でタダなら、LB リスクの小さい方を取る**。提出順は
① `avg_argmin_sg`(保守)→ ② `avg_fused`(CV最良)。

---

## 6. 留保・コスト

1. 🔴 **best-epoch on val の楽観は未解消**。[[exp264]] §7 と同じ留保がそのまま残る。両版とも `*_best.pth`。
   2版アンサンブルは**この楽観も 2 回分平均する**ので、楽観が消えるわけではない。
2. ⚠️ **推論コストが 2 倍**。test は fold 平均なので 5 モデル → **10 モデル**。
   ローカル計測 0.23s/井(2版・MPS)。Kaggle GPU での実測と 9h 枠への影響は要確認。
3. ⚠️ **`train.py` に `if fold == 3: continue` が残置**([train.py:619](../../wody_wody/kaggle_infer_v3.51/code/src/train.py#L619))。
   同梱の 5 fold 重みは揃っているが(sha256 全一致・fold3 は別ランで学習された痕跡)、
   **このまま再学習すると fold3 が飛ぶ**。本人に指摘すべき。
4. 🟡 **far-FP loss は捨てるべきではない、が「改善」として数えてはいけない**。
   主効果ゼロでも **v3.1 と脱相関した 2 本目を作る**という役には立っている。
   ただし同じ役は**別 seed の再学習でも果たせる**はずで、その方が安い可能性が高い。
5. 未測定: **public LB**。本 exp は 773 CV のみ。

---

## 7. 成果物

```
EXP/exp284/
├── port/                       … kaggle_infer_v3.51/code の複製 + パッチ3箇所のみ(src は無改変)
├── check_folds.py              … STEP0 リーク・ゲート
├── run_matrix.py               … STEP1 773井 × 15セル OOF(MPS, 3.1分)
├── analyze.py                  … STEP2 分解 + bootstrap + 図(`--figs-only` で図だけ再描画)
├── blend_value.py / swap_boot.py … STEP3/4 blend 価値と差し替えの有意性
└── artifacts/
    ├── oof_per_well.csv         … ★解析の実体(井 × 15セルの se/level/rmse)
    ├── decomposition.json / contrasts.csv / blend_value.json / swap_boot.json
    ├── fold_gate.json / folds.json / errcorr_level.csv / run_meta.json
    ├── arm284_recommended.npz   … ★canonical 行順の drift 空間 OOF(avg_argmin_sg / avg_fused)= 他 exp から使える形
    ├── oof_preds.npz            … (gitignore) 15セル生予測 57MB / `run_matrix.py` で 3分で再生成
    └── arm284_canonical.npz     … (gitignore) 5セル drift 50MB / `blend_value.py` が自動再構築
```

## 8. 次手(コスト順)

| # | 施策 | 期待 | 根拠 |
|---|---|---|---|
| 1 | **exp265 の SDF アームを `e284_avg_argmin_sg` に差し替え** | 4arm 6.8110 → 6.6568 | §4 |
| 2 | **本人に「3 本目の bundle(seed 違いで可)」を依頼** | ρ=0.75 なら 3版平均で更に **−0.17** 期待(√((1+2ρ)/3)/√((1+ρ)/2)=0.978) | §3 の脱相関則 |
| 3 | far-FP loss の追検証は **不要**(打ち切り) | 主効果 0・blend 0 | §3(A)/§4 |
| 4 | 最終 epoch(または終盤平均)ckpt の OOF を依頼 | 楽観の定量 | §6.1 |

**判定**: 🟢 **差し替え採用(`avg_argmin_sg`)**。ただし価値の実体は
「far-FP loss という改良」ではなく **「独立に学習された 2 本目を平均した脱相関」**であり、
**単体 −0.63 のうち blend に届くのは −0.15**。
[[blend-gains-come-from-decorrelation-not-arm-polish]] がまた当たった形。
