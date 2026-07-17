# exp250 — e221 から「生の UK族特徴」を抜いて再学習(e221_noUK)

## 🟢🟢 ★実測 LB = **7.048**(2026-07-17)= **機序が決定的に実証された**

| | 特徴数 | CV | LB | **gap(LB−CV)** |
|---|---:|---:|---:|---:|
| full249 raw | 249 | 7.8770 | 7.093 | −0.784 🟢 |
| [[exp248]] e221(生UK族**あり**) | 263 | **7.3374** | **7.727** | **+0.390** 🔴 |
| **exp250 e221_noUK(生UK族**なし**)** | 259 | 7.7123 | **7.048** | **−0.664** 🟢 |

★**生UK族4列を抜いただけで LB −0.679 / gap −1.054 回復**。**full249(7.093)もわずかに上回った(−0.045)**。
事前ブラケット(gap −0.78 なら 6.93 / −0.40 なら 7.31)の**範囲内**に着地 = **仮説が定量的に的中**。

> ユーザ依頼: [[exp248]] が **実測 public LB 7.727**(full249 raw 7.093 より **+0.634 悪化**)= 大幅非転移。
> 機序は「**生の `uk_d` / `exp195_d` を GBDT に渡し、narrow だった UK族の public 罰を全井に拡散させた**」と判明。
> → **生の UK/exp195 を抜いて再度学習**する。

## 何を抜いたか(4列だけ)

| 抜いた | 理由 |
|---|---|
| `uk_d` | exp117 augment-UK 生予測。CV 10.6217 → LB 11.523 = **gap +0.90**(public 不利族) |
| `exp195_d` | k16 生予測。CV 9.7766 → LB 10.793 = **gap +1.02**(public 不利族) |
| `uk_level` / `exp195_level` | 上記の per-well level(同じ理由) |

**残したもの(10列 = 259特徴)**: `f221_d` / `f221_anchor_d` / `sel_dc_d` / `cseg_d` / `winner211_d` /
`combined_d` / `stiff_d` / `f221_gate` / `f221_level` / `anchor_level`

★**`f221_d` / `winner211_d` は残す**。両者も UK族を含むが **gate 越しの 8%(62井)でしか使わない**ため、
アーム全体では public **有利**(exp221 gap −1.20 / exp211 gap −1.31)。

★**決定的な論点**: `f221 = (1−g)·anchor + g·k16` なので **g>0 の 8% では k16 は f221/anchor/gate から復元可能**。
生の `exp195_d` が新たに与えていたのは **g=0 の残り 92%(= exp221 が「使わない」と判断した井)での UK族予測**
= narrow だった public 罰の**封印を外す本体**。だから抜くべきは「生の2列」だけで、gate 越しの f221/winner211 ではない。

他は exp248 と**完全に同一**(同じ `EXP/exp248/artifacts/level_feats.parquet` / 同じ full249 出荷レシピ /
同じ GroupKFold(5) / seed 42+fold)= **clean A/B**(変えたのは「生 UK族を抜いた」ことだけ)。

## 結果 — CV は +0.375 悪化(想定どおり)

| | 特徴数 | honest CV | level | swing | public LB | gap(LB−CV) |
|---|---:|---:|---:|---:|---:|---:|
| full249 raw | 249 | 7.8770 | 5.834 | 5.293 | **7.093** | **−0.784** 🟢 |
| [[exp248]] e221 | 263 | **7.3374** | 5.434 | 4.931 | **7.727** | **+0.390** 🔴 |
| **exp250 e221_noUK** | **259** | **7.7123** | 5.660 | 5.239 | **未測** | — |

per-fold: 6.9801 / 7.9293 / 7.3825 / 8.2870 / 7.9145

### ★CV 利得の内訳 = 生 UK族が7割を稼いでいた

e221 の full249 比 CV 利得 **−0.540** の出どころ:

| 出どころ | Δ CV | 比率 |
|---|---:|---:|
| **生の UK族**(`uk_d`/`exp195_d`/levels) | **−0.375** | **69%** ← ★public 毒 |
| PF族(f221/anchor/sel_dc/cseg/winner211/combined/stiff/gate) | −0.165 | 31% |

★**e221 の CV 利得の約7割は、まさに public を殺した生 UK族が稼いでいた** = 「転移しない CV 利得」の教科書例。
UK族は**空間補間で近傍井の情報を持ち込む**ため train 773 井の OOF では強力に効くが、
その情報が public 52 井では罰になる([[exp175]] 軸2 spatial-shift / [[exp161]]「peer が健全井を overshoot で壊す」)。

level/swing で見ると、生 UK族は **level(−0.226)と swing(−0.308)の両方**に効いていた
(exp195 は path-integral 幾何なので形状情報も持つ)。PF族のみの利得は level 主導(level −0.174 / swing −0.054)。

## ★LB 実測(7.048)— 事前ブラケットが的中

本実験は **CV を上げる施策ではなかった**(+0.375 悪化を承知で捨てた)。狙いは **gap の回復**。事前予想と実測:

| 仮定した gap | 予想 LB | 実測 |
|---|---:|---|
| full249 並み −0.78 を保持 | ≈6.93 | |
| **← 実測はこの間に着地: gap −0.664 → LB 7.048** | | ✅ |
| [[exp185]] UK抜き GBDT 並み −0.40 | ≈7.31 | |
| e221 並み +0.39(= PF族も毒だった場合) | ≈8.10 | ❌ 否定された |

## 結論(LB 実測後 = 確定)

1. 🟢🟢 **機序が決定的に実証された**: **生UK族4列を抜いただけで LB 7.727 → 7.048(−0.679)、
   gap +0.390 → −0.664(−1.054 回復)**。[[exp248]] の「生の UK族を GBDT 特徴に入れると
   **narrow だった public 罰が全井に拡散する**」という診断が **clean A/B で確定**([[exp185]]「UK抜きGBDT gap −0.40」と整合)。
2. ★**gate 越し 8% の `f221_d`/`winner211_d` は無害**。UK族を含んでいても残して gap は favorable(−0.664)。
   = **毒は「生の全井 UK族」であって「UK族そのもの」ではない**。露出量(exposure)が gap を決めるという読みが正しかった。
3. ★**e221 の CV 利得 −0.540 の 69%(−0.375)は public 毒である生UK族が稼いでいた**
   = 「転移しないCV利得」の教科書例。UK族は空間補間で近傍井情報を持ち込むため 773 OOF では強力だが public 52 では罰。
4. **PF族のみの正味は CV −0.165 → LB −0.045(転移率 27%)**。小さいが **符号は正で、full249 の上位互換**。
5. ⚠ **standalone では [[exp249]](full249+WARP+HMM = LB 6.558)に遠く及ばない**。

## 次手(推奨)= exp249 blend の full249 を exp250 に差し替え

exp250 は **CV(7.712 < 7.877)/ LB(7.048 < 7.093)とも full249 より厳密に強い上位互換**。
→ [[exp249]](full249 + WARP + HMM = **LB 6.558 = team 最良**)の **full249 を exp250 に差し替え**れば
[[exp209]](exp178 の HGB を exp202 に差替 → LB 7.773)/[[exp222]](改善アーム差替 → LB 7.074)型の
**純粋 upside** の芽がある。⚠ ただし利得は小さい公算(full249 比 LB −0.045)で、
blend 内では WARP/HMM との相関次第でさらに薄まりうる。**level 補正の上塗りより脱相関アーム追加の方が筋**という
[[exp249]] の読み(「脱相関アーム追加は転移する / level補正の上塗りは転移しない」)は不変。

## 提出 NB — [submission_exp250_e221_nouk_nb.ipynb](submission_exp250_e221_nouk_nb.ipynb)

[[exp248]] の builder([build_submission_nb.py](../exp248/build_submission_nb.py))を **verbatim 再利用**し、変更は3点:
① `pf_arms` を **narrow 版**に / ② 特徴 14→**10列** / ③ CONFIG の models パス → exp250。

### ★narrow 化 = exp248 からの実行時間短縮(9h 逼迫の解消)

生 uk/exp195 を特徴から外したので、**uk/k16 は gate 発火井(g>0, 8%)でしか要らない**:

```text
f221      = (1−g)·anchor + g·k16   → g=0 なら f221 = anchor      (k16 不要)
winner211 = (1−g)·sel_dc + g·uk    → g=0 なら winner211 = sel_dc  (uk 不要)
```

学習時([[exp248]] `build_level_feats.py` も全井 k16/uk から同式で生成)と **数学的に厳密一致**したまま、
exp248 の「UK/k16 を全井計算」(= 9h 逼迫の主因)を **exp221 と同じ narrow コストへ戻せる**。

### ★検証済(smoke)— [smoke_arms.py](smoke_arms.py)

ローカル `input/test`(= train 先頭3井)で NB の cell0-5 を exec し、`pf_arms` を
**学習に使った `EXP/exp248/artifacts/level_feats.parquet` と直接照合**。
3井のうち **1井で gate が発火(g=1.0)したので narrow の両経路を検証できた**:

| well | gate | 結果 |
|---|---:|---|
| 000d7d20 | 0.0 | 全10列 **一致**(max\|Δ\| 5e-7 = float32 丸め)✅ |
| 00bbac68 | 0.0 | 全10列 **一致**(max\|Δ\| 1e-6)✅ |
| 00e12e8b | **1.0** | `winner211_d`(uk 経由)**一致 1.2e-7** ✅ / **`f221_d` のみ Δ3.4668** ⚠ |

1. ★**narrow 化は数学的に厳密**: g=0 の2井は **uk/k16 を一度も呼ばずに学習時と一致**
   = 「g=0 なら救済項が恒等的に消える」が実測で裏付いた(exp248 の全井計算は本当に不要)。
2. ★**`f221_d` の Δ3.4668 は既知の設計どおりの差**: [[exp248]] smoke で測った exp195 の
   `maxabs=3.466785` と **完全に同一の数値**。g=1.0 では `f221 = k16` なので k16 の差がそのまま出ただけ。
   差の正体は **学習=exp195 の honest nested-LOO κ / NB=train 全773井の global field**([[exp248]] と同型)。
   **実際の隠し井は field 外なので LOO と同義**=これが正しい test 側の対応物。
3. ★**`winner211_d`(uk 経由)が発火井で一致**したことで **uk 側の配線も正しい**と確認できた。

### 🗂️ アタッチ

| データセット | パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須(自動)|
| yiyu full249 assets | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | 必須(source.py + feature_columns.json。**booster 不要**)|
| ★exp250 models | `/kaggle/input/rogii-exp250-e221-nouk-lgb5fold` | 必須(`EXP/exp250/models/` を上げる)|

### 実行時間

full249 特徴 build ≈**4.3h**(200井想定, [[exp248]] の Kaggle 実測 3井 387s = phys 311s より)
+ PF アーム ≈**3-4h**(exp221 同等 = narrow なので exp248 の UK 全井分が消える)。**9h 内の見込み**。
⚠ full249 側は削れない(`PNS=48/PNP=400` を変えると特徴が変わり学習済みモデルと不整合)。

### ビルド時ガード(exp248 の実害を受けて)

- `check_imports`(ast で「使うのに import されていない module」を全セル検査)= [[exp248]] の
  `json` 漏れで Kaggle 実行が 387s 地点で落ちた実害の再発防止。
- `/kaggle/input` のハードコードが CONFIG セルのみか検査(CLAUDE.md 準拠)。
- **生UK族4列が特徴として構築されていないか**検査(DataFrame のキー形 `'uk_d':` で判定。
  単純な部分文字列一致は assemble 内の実行時ガード行に誤ヒットする)。

## 生成物

| ファイル | 内容 |
|---|---|
| `run.py` | 生UK族4列を抜いて 259特徴で 5fold 再学習 + モデル保存 |
| `build_submission_nb.py` | ★提出NB生成(exp248 builder 再利用 + narrow pf_arms + 10列)|
| `submission_exp250_e221_nouk_nb.ipynb` | ★提出NB |
| `smoke_arms.py` | ★narrow pf_arms を学習時 level_feats と照合 → `artifacts/smoke_arms.csv` |
| `models/fold{1..5}.txt` + `feature_columns.json`(259) + `manifest.json` | 提出用モデル |
| `artifacts/cv.csv` / `artifacts/oof_e221_nouk.npz` | CV サマリ / OOF |
