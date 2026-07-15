# exp234: exp233(公開NB v2 幾何アーム)を exp226(★team 最良)へ組み込む — A(CB特徴) vs B(独立アーム)

## 施策（ユーザ依頼）

[exp233](../exp233/README.md) の M3（公開NB v2、honest CV 9.3580 / public LB 10.359）を本線採用するにあたり、
[exp226](../exp226/README.md)（★team 最良 public LB **6.897**/7.115/7.160）への組み込み方 2 案を実装し、
**773 honest CV で比較 + 各アームのブレンド比率を再最適化**する。

- **OPTION A**: CB（hgb アーム, [exp218](../exp218/README.md)）の幾何特徴 `exp195_d` を **M3 に置き換えて再学習**
- **OPTION B**: M3 を **7本目の独立アーム**としてブレンドに追加（比率再最適化）
- **OPTION A+B**: 両方

★比較は **M3 だけでなく M2**（exp233 の honest 最良 9.3354）でも行った。exp233 で「LB は M3 が良いが CV は M2、
どちらも 3井 draw の noise 内」と結論していたため、下流でどちらが効くかは実測でしか決まらない。

## 実装

| ファイル | 役割 | 実行時間 |
|---|---|---|
| [build_m3_oof.py](build_m3_oof.py) | exp233 の M1/M2/M3 の **honest per-point 予測**(nested-LOO κ, leak-free)を exp034 canonical 点順(3,783,989点)で dump + 素の幾何特徴(D̂/ドナー距離/θ_loc回転/gate) | 20秒 |
| [cb234.py](cb234.py) | **OPTION A**: exp218 の CB 学習パス(`exp218_run.train_oof`)を import して**特徴だけ差し替え**て再学習(9構成) | 約35分 |
| [blend234.py](blend234.py) | **OPTION B / A+B**: exp226 の 6アーム機構に geo を7本目として追加、α sweep + full 再最適 + **nested group-5fold 転移ガード** + bootstrap + 推定 public LB | 約30分 |
| [finalize234.py](finalize234.py) | 最終候補の est LB / bootstrap / 重みベクトル | 約10分 |

**leak-free 性**: exp233 の予測はドナー場・ANCC 面ともに対象井を除外し、κ も nested-LOO。
= 既存の `exp195_d` と**完全に同じ作法**なので CB 特徴として apples-to-apples。
検算: `m3_d` の pooled RMSE = **9.3580**（exp233 実測と厳密一致）、`exp195_d` = 9.7767、点順は canonical と一致。

---

## 結果 ①: OPTION A（CB の幾何特徴）— ★「差し替え」は誤り、「併用」が正解

773 honest tw-fold OOF pooled RMSE（apply_pp 後）。baseline = exp218 deployed CB（`aug_top50`, `exp195_d` 含む）。

| CB 構成 | 列数 | pp | vs baseline | P(改善) |
|---|---|---|---|---|
| **`m23add`（exp195_d + m2_d + m3_d）** | 52 | **8.1132** | 🟢 **−0.142** | **0.957** |
| `m2add`（exp195_d + m2_d） | 51 | 8.1370 | 🟢 −0.118 | 0.928 |
| `m2addgeo`（m2add + 素の幾何特徴4列） | 55 | 8.1376 | 🟢 −0.117 | 0.918 |
| `m3add`（exp195_d + m3_d） | 51 | 8.1922 | 🟢 −0.063 | 0.820 |
| `m2swap`（exp195_d **→** m2_d） | 50 | 8.2351 | 🟡 −0.020 | 0.591 |
| **baseline `aug_top50`（exp218）** | 50 | **8.2548** | — | — |
| `m3addgeo` | 55 | 8.2559 | ⚪ +0.001 | 0.506 |
| **`m3swap`（exp195_d → m3_d = ★ユーザ提案の形）** | 50 | 8.3049 | 🔴 **+0.050** | 0.260 |
| `m3geo`（m3swap + 素の幾何特徴） | 54 | 8.3323 | 🔴 +0.078 | 0.187 |

### 🔴 ユーザ提案の「exp195 → M3 に置き換え」は **逆効果**（+0.050）

**機序**（[exp233 の ablation](../exp233/README.md) と整合）: M3 の予測は **κ 収縮（√pos 減衰）と committee が焼き込まれた"完成品"**。
standalone なら 9.358 と強いが、GBDT にとっては **生のドリフト信号（`exp195_d`）が持っていた振幅情報が削られた劣化版**になる。
CB は位置特徴（`md_since` 等）を既に持っており、収縮は**自分で学べる**。だから「収縮済みの予測」で
「生の予測」を置き換えると、CB が自前で最適な収縮をかける材料を失って悪化する。

### 🟢 正しい形は「併用」。しかも **M2 > M3**

`exp195_d`（生）と `m3_d`/`m2_d`（収縮済み）の**両方**を渡すと、CB は 2 つの差分（＝収縮量そのもの）を特徴として使える。
M2 の方が効くのは、M3 の dual field（生+平滑の2場を κ で混ぜる）がさらに情報を潰しているため
（exp233 で M3 は honest CV でも M2 に勝てていない）。**両方入れた `m23add` が最良**。

### ⚪ 素の幾何特徴（D̂ / ドナー距離 / θ_loc 回転 / gate）は無価値

exp233 README で提案した「予測値でなく素の特徴を渡せ」案は **否定**（`m2addgeo` は `m2add` と wash、
`m3geo` は悪化）。CB が使えるのは**完成した予測列**だけ。

---

## 結果 ②: OPTION B（独立アーム追加）と A+B

判断軸 = honest 773 CV +proj（exp094 projection deg4/raw_w0.30、exp222/exp226 と同一）。
baseline は exp226 実測を**厳密再現**（safe 7.4325 / balanced 7.4179 / private 7.3798）。

**アーム単体 CV と残差相関**（geo = exp233 M3）:

| arm | pf | hgb | cnn | warp | pers | hmm | **geo(M3)** |
|---|---|---|---|---|---|---|---|
| honest CV | 9.358 | 8.255 | 9.259 | 11.309 | 15.910 | 11.044 | **9.358** |
| ρ_resid vs geo | 0.459 | **0.776** | 0.570 | 0.504 | 0.556 | 0.250 | — |

geo は **hgb と ρ=0.776 と強く相関**（当然: CB は `exp195_d` を最重要特徴として持つ）。それでも
床（0.88, [[exp203]]）を下回り、**冗長ではない**。

| 組み込み方 | safe | balanced | private |
|---|---|---|---|
| **exp226 baseline** | 7.4325 | 7.4179 | 7.3798 |
| A: CB を `m23add` に（**重み据置**） | 7.3578 (−0.075) | 7.3582 (−0.060) | 7.3128 (−0.067) |
| B: +M3 arm（α=0.18〜0.22） | 7.3262 (−0.106) | 7.2423 (−0.176) | 7.2790 (−0.101) |
| B: +M2 arm（α=0.18〜0.22） | 7.2989 (−0.134) | 7.2073 (−0.211) | 7.2518 (−0.128) |
| **A+B: `m23add` CB + M3 arm** | **7.2555 (−0.177)** | **★7.1774 (−0.241)** | **7.2132 (−0.167)** |

**A+B が最良**で、A と B の利得はほぼ加法的（−0.07 + −0.11〜0.18 ≒ −0.18〜0.24）。
= CB 特徴として使う経路と、独立アームとして混ぜる経路は**別々に効く**（前者は CB 内部の補正、後者はブレンド段の脱相関）。

---

## 結果 ③: 転移ガード（nested group-5fold OOS, raw CV）★最重要

重みを fold 内で再フィット → holdout 評価。[[exp222]]/[[exp210]] の「re-tune は anti-transfer」を毎回検算する。

| 戦略 | OOS raw CV | vs exp226_safe 固定 |
|---|---|---|
| exp226_safe 固定（重み触らない） | 7.5025 | — |
| **full 再最適（geo 抜き）** | **7.6794** | 🔴 **+0.177（悪化）** |
| full 再最適（geo=M3 込み） | 7.5092 | ⚪ +0.007 |
| full 再最適（geo=M2 込み） | 7.4420 | 🟢 −0.060 |
| **制約付き α（safe, geo=M3）** | **7.3755** | 🟢 **−0.127** |
| **制約付き α（safe, geo=M2）** | **7.3421** | 🟢 **−0.160** |
| A: CB `m23add` 差替（重み据置） | 7.4301 | 🟢 −0.072 |

★**full 再最適は OOS で悪化する（anti-transfer が再現）**。in-sample では 7.2042 まで下がるが、
これは **hgb の重みを 0.416 → 0.28 前後まで削る**ような過適合で、fold を跨ぐと壊れる。
**採用形は「制約付き α（1DOF）＋ CB 重み据置」のみ**。これは exp226 が HMM を α=0.16 で足したのと同じ流儀。

**bootstrap（井単位, raw CV, vs exp226 safe 固定）**:

| 候補 | Δ | 95%CI | P(改善) |
|---|---|---|---|
| A: CB `m23add`（重み据置） | −0.0723 | [−0.129, −0.020] | **0.995** |
| B: +M2 arm（制約付き α） | −0.1609 | [−0.316, −0.010] | 0.982 |
| B: +M3 arm（制約付き α） | −0.1318 | [−0.258, −0.001] | 0.978 |

---

## 結果 ④: 推定 public LB（exp175 の public 井復元）— ★2軸が再び効く

| 候補 | CV+proj（=private 期待） | est public LB |
|---|---|---|
| exp226 balanced | 7.4179 | 6.8999（実測 **6.897**） |
| exp226 safe | 7.4325 | 6.9159（実測 7.115） |
| B: +M3 arm balanced | 7.2423 | **6.9936（+0.09 悪化）** |
| B: +M2 arm balanced | 7.2073 | 6.9832（+0.08 悪化） |
| A: CB `m23add` safe | 7.3578 | **6.8962（−0.02 改善）** |

★**Option B は CV（private 期待）を下げるが、推定 public LB は上げる**。
= [[exp175]] 軸2（幾何/UK 族は public-unfavorable）の再現。geo アームは public 罰 +1.0 を持つ
（exp233: CV 9.358 → LB 10.359）ので、public に厚く効かせると public が痛む。
一方 **Option A（CB 特徴）は CV も est LB も改善**する（CB 内部で消化され、アームとしての public 罰を持ち込まない）。

---

## 結論と推奨

### どちらが良いか

**A と B は排他ではなく、両方やるのが最良**（A+B）。ただし**性格が違う**:

- **OPTION A（CB 特徴に併用）= 無条件で得**。CV −0.075、est LB も −0.02 改善、bootstrap P=0.995、
  重みを一切触らないので転移リスクゼロ。**ただし形は「差し替え」ではなく「併用（`m23add`）」**。
- **OPTION B（独立アーム）= private 狙いなら大きく得（−0.10〜−0.21）が、public は痛む見込み（+0.08〜0.09）**。
  制約付き α なら OOS 転移も確認済み（−0.13〜−0.16）。

### 提出構成の推奨（2枠）

| 枠 | 構成 | CV+proj | est LB |
|---|---|---|---|
| **private 本命** | A+B: CB=`m23add` + M3(or M2) arm α≈0.16-0.18, **private 重み** | **7.2132** | ~7.05 |
| **public 枠** | A のみ: CB=`m23add`, **balanced 重み据置** | 7.3582 | **~6.89** |

判断軸は honest CV = private 期待（[[exp175]]）。public LB は 52井 draw のノイズが ±1.5ft あるため、
public 特化枠を1つ残しつつ、private 本命は CV 最良を採る、という exp226 の運用を踏襲する。

**★M2 か M3 か**: 下流では**一貫して M2 ≧ M3**（CB 特徴でも B アームでも）。exp233 の honest CV 順位
（M2 9.3354 < M3 9.3580）が下流でも保存されており、**LB で M3 が良かったのは 3井 draw のノイズ**という
exp233 の読みが裏づけられた。ただし `m23add`（両方入れる）が CB では最良なので、**M2/M3 は捨てずに両方使う**のが最適。

## 提出NB（A+B: CB=`m23add` + M3 アーム）★作成済

[build_submission_nb.py](build_submission_nb.py) が exp226 の 6アームNBから **4点だけ**変更して生成:

1. **Part 2a に exp233 セル**（自己完結）: train の `m2_d`/`m3_d` を **nested-LOO κ + 自坑井除外の honest 値**で
   その場計算（= `exp195_d` と同じ作法）、test は全773井の場＋全train κ。**追加アタッチ不要**（~1-2分）。
2. **CB 特徴を AUG50 → AUG52**（`m2_d`/`m3_d` を併用追加、train/test 両方に注入）
3. **geo アーム capture**（`tvt_geo = last + m3_d`）
4. **blend を 7アーム化**（`W_GEO` 追加）

| NB | 重み(pf/cb/cnn/warp/hmm/**geo**/pers) | α_geo | honest CV+proj | est public LB |
|---|---|---|---|---|
| [submission_exp234_safe_nb.ipynb](submission_exp234_safe_nb.ipynb) | .1515/.3410/.1515/.1137/.1312/**.18**/−.0689 | 0.18 | **7.2555** | ~7.05 |
| [submission_exp234_balanced_nb.ipynb](submission_exp234_balanced_nb.ipynb) | .2162/.2948/.0786/.1966/.1248/**.22**/−.1310 | 0.22 | **★7.1774** | ~6.99 |
| [submission_exp234_private_nb.ipynb](submission_exp234_private_nb.ipynb) | .1217/.3651/.1623/.1623/.1344/**.16**/−.1058 | 0.16 | **7.2132** | ~7.05 |

**検証（ローカル実行）**:
- 生成NBの exp233 セルを単体実行 → train honest CV **m2_d 9.3354 / m3_d 9.3580 / persistence 15.9099**（exp233 と厳密一致）、
  κ(M3) も一致。**test 予測は exp233 単体NBと `max|Δ| = 1.8e-12 ft` で一致**（等価性確認）。
- 生成NBの CB パッチを静的検査: `Xtr = train_df[AUG52]` / `Xte = test[AUG52]` / train 点順 assert /
  test 行への `m2_d`,`m3_d` 注入 / `W_GEO` / geo capture — 全て OK、旧 `AUG50` 参照の残存なし。
- 重み和 Σ = 1.0000（pers 込み）を assert。

### ★「A のみ」版（geo アーム重み = 0、public 枠）も作成

geo アームは幾何族の **public 罰（+1.0）**を持ち込むため、**A+B は CV を下げるが est public LB は悪化**する
（balanced: 6.90 → 6.99）。そこで **B を外し、幾何は CB の特徴としてのみ使う**版も用意した。
**重みは exp226 と完全に同一**（変更は CB の中身だけ）＝ 転移リスクは実質ゼロ。

| NB | 重み | honest CV+proj | vs exp226 | est public LB |
|---|---|---|---|---|
| [submission_exp234a_safe_nb.ipynb](submission_exp234a_safe_nb.ipynb) | **exp226 safe と同一** | 7.3578 | −0.075 | 6.8962 |
| [submission_exp234a_balanced_nb.ipynb](submission_exp234a_balanced_nb.ipynb) | **exp226 balanced と同一** | 7.3582 | −0.060 | **★6.8839（全候補で最良）** |
| [submission_exp234a_private_nb.ipynb](submission_exp234a_private_nb.ipynb) | **exp226 private と同一** | 7.3128 | −0.067 | 6.9117 |

（参考: exp226 の est LB = safe 6.9159 / balanced 6.8999 / private 6.9235、実測 LB = 7.115 / **6.897** / 7.160）

検証: 生成NBの重みが exp226 と bit 一致（geo=0.000）、CB は AUG52（52列）を確認済み。

**アタッチは exp226 と同一**（コンペデータ / `exp202_train_aug50.parquet` / U2Net 重み / WARP bundle）。
exp233 は **COMP_DIR だけで自己完結**。Accelerator GPU(T4)、推定 4-6h（PF 律速）。6本とも同じ要件。

### 提出の使い分け

| 狙い | NB | 根拠 |
|---|---|---|
| **private 本命** | `exp234_balanced`（A+B, CV **7.1774**） | judge = honest CV = private 期待 |
| **public 枠** | `exp234a_balanced`（A のみ, est LB **6.884**） | geo の public 罰を持ち込まない。exp226 実測 6.897 の更新を狙う |
| 折衷 | `exp234_private`（A+B, CV 7.2132 / est LB 7.05） | — |

---

## ★LB 実測（2026-07-14, 4本提出）— 2軸の予測が的中

| 候補 | honest CV+proj | est LB | **public LB 実測** | vs exp226 同 variant | LB−CV |
|---|---|---|---|---|---|
| exp226 safe（baseline） | 7.4325 | 6.9159 | 7.115 | — | −0.317 |
| **exp226 balanced（baseline, ★team 最良）** | 7.4179 | 6.8999 | **6.897** | — | −0.521 |
| **exp234a_safe**（A のみ） | 7.3578 | 6.8962 | **7.006** | 🟢 **−0.109** | −0.352 |
| exp234a_balanced（A のみ） | 7.3582 | 6.8839 | 7.037 | 🔴 +0.140 | −0.321 |
| exp234_safe（A+B, α=0.18） | 7.2555 | 7.049 | 7.212 | 🔴 +0.097 | −0.043 |
| **exp234_balanced**（A+B, α=0.22, CV 最良） | **7.1774** | 6.994 | 7.120 | 🔴 +0.223 | −0.057 |

### 🟢 予測①（geo アームは public を痛める）= **的中**

| | A のみ | → A+B（geo 追加） | 実測差 | est 予測 |
|---|---|---|---|---|
| safe | 7.006 | 7.212 | **+0.206** | +0.153 |
| balanced | 7.037 | 7.120 | **+0.083** | +0.110 |

**両 variant とも符号・桁が一致**。geo アーム（幾何族）は public 罰（exp233: CV 9.358 → LB 10.359 = +1.0）を
ブレンドに持ち込むため、public では確実に損をする。[[exp175]] 軸2 の**3度目の実証**（exp195 / exp197 に続く）。
一方 **honest CV（= private 期待）は −0.18〜−0.24 改善**しており、**private では得**という 2軸の分離がそのまま出た。

### ⚪ 予測②（A は public でも得）= **判定不能（draw ノイズに埋没）**

A（CB 特徴併用）の public への効きは **safe −0.109 / balanced +0.140、平均 +0.015 = wash**。
CB 単体の CV 改善は −0.142（P=0.957）と確かだが、ブレンド段では −0.06〜−0.075 に薄まり、
**public 52井の draw ノイズ（±0.15）に埋もれる**。est LB は両方 −0.02 改善を予測したが当たらなかった。
※ exp226 balanced の 6.897 自体が favorable draw（LB−CV = −0.521 = 全候補で最大）で、
exp230（PF を GPU 版に替えただけ）でも 6.971 に振れている。**6.897 は再現しにくい当たり値**。

### 結論と最終選定への含意

- **public LB は誰も 6.897 を破れなかった**（最良は exp234a_safe の 7.006）。
- **private 本命は honest CV で選ぶ**（鉄則）→ **`exp234_balanced`（CV 7.1774）が現時点の最良**。
  exp226 balanced（7.4179）から **−0.241**、bootstrap でも P(改善)≈0.99、nested OOS も転移確認済み。
- **public 枠**は exp226 balanced（6.897）を維持するのが合理的（当たり draw を捨てる理由はない）。
  新規に public を狙うなら A のみ（geo なし）だが、実測は wash。
- ★**geo アームは「public を捨てて private を取る」カード**であることが実測で確定した。
  最終 2枠は「private = exp234_balanced（A+B）」「public = exp226 balanced（据置）」の組み合わせが筋。

## 次手

1. 3本を提出 → LB 実測。**予測**: honest CV は −0.18〜−0.24 改善しているが、public LB は
   geo の public 罰で伸び悩む（est では +0.09 悪化）。**この予測が当たるかどうかが 2軸モデルの検証になる**。
2. もし public が悪化したら、public 枠は「A のみ（geo α=0, CB=m23add）」に切替（est LB 6.884 = exp226 6.90 より良い）。
3. private 最終選定は honest CV（= private 期待）で: **balanced 7.1774 < private 7.2132 < safe 7.2555**。

## ファイル

- [build_m3_oof.py](build_m3_oof.py) / [oof_m3.npz](oof_m3.npz) … M1/M2/M3 honest per-point 予測 + 幾何特徴
- [cb234.py](cb234.py) / [cb234.log](cb234.log) / [exp234_cb_results.csv](exp234_cb_results.csv) … OPTION A
- [blend234.py](blend234.py) / [blend234.log](blend234.log) / [exp234_blend_results.csv](exp234_blend_results.csv) … OPTION B / A+B
- [finalize234.py](finalize234.py) / [exp234_final_candidates.csv](exp234_final_candidates.csv) … 最終候補
- [exp234_blend.png](exp234_blend.png) / [exp234_final.png](exp234_final.png) … 図
