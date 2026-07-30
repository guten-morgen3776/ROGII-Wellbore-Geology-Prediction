# exp265 — full249 + WARP + HMM + **CNN-SDF(exp264)** の 4-arm 線形ブレンド提出NB

**日付**: 2026-07-22
**依頼**: 「CVで重みを sweep して full249 / WARP / HMM / SDF の線形ブレンドアンサンブルの提出用コードを作成」
**成果物**: [submission_exp265_4arm_sdf.ipynb](submission_exp265_4arm_sdf.ipynb)(生成元 [build_submission_nb.py](build_submission_nb.py))

---

## 0. 結論

| 項目 | 値 |
|---|---|
| **採用重み** | `full249(canonical 249feat) 0.40 / WARP(**exp207 raw**) 0.05 / HMM(exp224) 0.15 / **SDF(exp264 argmin) 0.40**` |
| **773 honest CV** | **6.7947**(CV 最適 0.387/0.063/0.130/0.420 = 6.7888 を 0.05 刻みに丸め) |
| 比較: 現行 exp249 構成 | 0.60/0.20/0.20/0.00 = **7.4831**(実測 public LB 6.558) → **−0.688** |
| SDF を足す利得の頑健性 | 井 out-of-bag bootstrap で **P(改善)=0.9975**(平均 −0.682, 最悪側5% −0.354)、λ/level ノイズ両ハンディでも黒字([exp264](../exp264/README.md) §6) |
| ローカル検証 | [verify_local.py](verify_local.py) **ALL PASSED**(test 3井で提出コードを実走) |
| ★★**実測 public LB** | **6.004**(2026-07-22 提出)= **team 最良更新**(exp262 6.385 → −0.381)。CV −0.688 に対し LB −0.554 = **転移率 80%** → §8 |
| 参考 | SDF 単体の実測 LB = argmin **6.3** / viterbi 6.943(本人共有)。→ **blend 6.004 は単体最強アームすら上回った** |

---

## 1. 重みの決め方([sweep_weights.py](sweep_weights.py))

### 1.1 「デプロイされる版」で合わせる

アームには複数の変種があり、**OOF とデプロイ版がズレると重みが嘘になる**。
まず全変種を並べて 4arm CV を総当たりした:

**※ WARP 候補は4つとも raw チェックポイント**(ema は候補にすら入れていない。exp207 raw CV 11.3089/LB 9.422 vs
ema 11.4567/9.658、film_e6 も raw が上、デプロイ実績も全て raw)。`_ms3seed` / `_film` は **seed 数とアーキの違い**であって raw/ema の別ではない。

| full249 | WARP | 3arm(SDF抜き) | **4arm** | SDF の利得 |
|---|---|---|---|---|
| f249_gpuK259 | warp_film2seed_raw | 7.2686 | **6.7095** | −0.559 |
| f249_gpuK259 | warp_e207_raw | 7.3148 | 6.7146 | −0.600 |
| f249_nouk(259feat) | warp_film2seed_raw | 7.3107 | 6.7226 | −0.588 |
| f249_nouk(259feat) | warp_e207_raw | 7.3600 | 6.7280 | −0.632 |
| **★f249_canon(249feat)** | **warp_e207_raw** | **7.4697** | **6.7888** | **−0.681** |
| f249_canon(249feat) | warp_ms3seed_raw | 7.5171 | 6.8110 | −0.706 |

★**採用は ★印の f249_canon(249feat) + warp_e207_raw**(CV 最良の組合せではない)。理由:

1. **clean A/B にする**。今回測りたいのは「**SDF を足すと LB がどう動くか**」の1点。
   full249 を 259feat 版に替えると変更が2つになり、転移率が読めなくなる。
2. exp249/exp255/exp258 の**実績ある提出パスをそのまま使える**(アセットも既存)。
3. f249_gpuK259 の CV 優位(−0.04)は [[exp254]] で **LB に転移しない RNG 実現差**と実証済み。
   CV だけ見て選ぶと [[feedback-subset-comparison-needs-independent-axis]] の罠。
4. WARP を multiseed に替えるのは [[exp262]] が **LB で負ける**(e207 6.385 vs e229 6.640)と実測済み。

### 1.2 重み探索

- per-well **Gram 行列**に落として SLSQP(多点スタート)と **全列挙 grid(step 0.005, 1,373,701点)**を突合
  → `|Δ| = 0.00003`([[simplex-grid-must-be-cross-checked-with-slsqp]] のゲート通過)
- flat persistence = **15.9099** 一致(ハーネス検算)

| 重み | CV |
|---|---|
| 最適 0.387 / 0.063 / 0.130 / 0.420 | 6.7888 |
| **採用 0.40 / 0.05 / 0.15 / 0.40** | **6.7947** (+0.006) |
| 保守 0.40 / 0.10 / 0.20 / 0.30 | 6.8694 |
| 最保守 0.50 / 0.10 / 0.20 / 0.20 | 6.9951 |
| 参考 exp249 0.60 / 0.20 / 0.20 / 0.00 | 7.4831 |

### 1.3 安定性

井 out-of-bag bootstrap(400回、各回で重み再最適化)。**すべて採用構成での実測値**:

| arm | 重み mean ± sd | 5–95% | 感度(最適から ±0.05 での悪化) |
|---|---|---|---|
| f249_canon(249feat) | 0.388 ± 0.047 | [0.318, 0.462] | +0.0116 |
| warp_e207_raw | 0.063 ± 0.023 | [0.023, 0.098] | +0.0253 |
| hmm(exp224) | 0.130 ± 0.039 | [0.074, 0.195] | +0.0220 |
| **sdf(exp264,argmin)** | **0.419 ± 0.046** | [0.344, 0.494] | +0.0127 |

- SDF を足す利得: **P(改善) = 0.9975**、平均 **−0.682**、利得の最悪側5% でも **−0.354**
- どのアームも ±0.05 のズレで悪化は **+0.012〜0.025 ft** → 0.05 刻みへの丸めは安全
- WARP を完全に抜くと 6.7386(+0.029)。**0.05 の枠は薄利**だが黒字なので残した
  (WARP は exp207 **raw** 単一 seed。multiseed に替えるのは [[exp262]] が LB で否定済み)

![重みスイープ](exp265_weight_sweep.png)

---

## 2. 提出NB の構成(7セル)

| # | セル | 中身 |
|---|---|---|
| 0 | markdown | 背景・重み表・**アタッチ表**・保守版の重み一覧 |
| 1 | code | 🗂️ **パス設定 & 重み**(ここだけ直せば済む。存在チェック付き) |
| 2 | code | アーム1 full249(LGB 5fold)+ アーム2 WARP(bundle 5fold, CPU 強制) |
| 3 | code | ★**アーム4 CNN-SDF**(新規) |
| 4 | code | HMM 実装 inline(exp224 の GPU 融合カーネル) |
| 5 | code | アーム3 HMM ドライバ |
| 6 | code | **4-arm convex blend → submission.csv** |

土台は [exp249/build_submission_nb.py](../exp249/build_submission_nb.py)。変更は
①config に `SDF_ASSET/SDF_CODE/SDF_WEIGHT/W_SDF/SDF_DECODE` 追加(重み assert も4項に)
②SDF セル追加 ③blend を4項に、の3点のみ。

### 新規に必要なアタッチ

| データセット | Kaggle パス | 中身 |
|---|---|---|
| **(新規)** rogii-cnn-sdf-v31 | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | `wody_wody/kaggle_infer_v3.1/` をそのままの階層で(約330MB) |

既存3つ(コンペデータ / full249yiyu / rogii-warp-arm-v001)は exp249 と同じ。

---

## 3. ★CNN-SDF アームを載せる際の3つの罠(監査で確定)

| # | 罠 | 対処 |
|---|---|---|
| 🔴1 | **anchor が 0ft になる**。ローカル CV 用の [run_oof.py](../exp264/run_oof.py) は `sample["orig_tvt"][h_ps]`(=真値 TVT 列)から anchor を取るが、**test には TVT 列が無く 0 埋めされる** | `float(df_w["TVT_input"].dropna().iloc[-1])` から取る(同梱 `infer.py` と同じ流儀)。**train 40井で両者の差 max 0.000469 ft** を実測して等価性を確認済み |
| 2 | fold 平均の位置。CV は単一 fold、デプロイは 5fold | **SDF/seg の場で平均してから復号**(復号後の TVT を平均するのは別物) |
| 3 | 復号の既定 | 同梱 `infer.py` の既定は viterbi(CV 8.195)。**argmin(8.083)を明示指定** |

さらに、行の対応付けは **WARP の位置マスク方式ではなく HMM の id-map 方式**(`f"{wid}_{idx}"`)を採用した。
位置マスクは行が並べ替わっても黙って通るため。欠損は persistence(drift=0)にフォールバックし、
**欠損率 25% 超で assert**。

---

## 4. ローカル検証([verify_local.py](verify_local.py))

```
[V1] NB 静的検査 OK  cells=7 accel=GPU order=[1, 2, 3, 5, 6]
[V2] anchor 等価性(train 40井): max|TVT_input版 − orig_tvt版| = 0.000469 ft
[V3] test 3 井で提出コードを実走:
   000d7d20: eval= 3836  anchor= 11747.37  PS直後の跳び= +0.05ft  drift[min,max]=[-10.9,+3.1]
   00bbac68: eval= 6014  anchor= 12223.54  PS直後の跳び= -0.01ft  drift[min,max]=[-24.6,+16.4]
   00e12e8b: eval= 4301  anchor= 11604.82  PS直後の跳び= +0.01ft  drift[min,max]=[-14.9,+10.1]
[V3] OK  id 数=14151  形式例=['000d7d20_1442', '000d7d20_1443']
[V4] train 25井で 5fold 平均 RMSE = 3.369 ft
[V5] blend 式 OK  Σw=1.00
ALL CHECKS PASSED
```

- **PS 直後の跳び < 0.05 ft** = anchor が正しく効いている(罠1 が起きていれば数千 ft 跳ぶ)
- id 数 14,151 は本人ノートの test 出力行数と一致
- Kaggle 側でしか確認できないもの(full249 の特徴生成 / WARP bundle / HMM の numba.cuda)は
  exp249 で実績があるため未実施

---

## 5. 🔴 提出前に理解しておくこと

1. **CV 利得はテール集中型**。上位50井(6.5%)が SSE 削減の 87.5% を占め、213井(27.6%)は逆に悪化する。
   52井の public LB では実現値がばらつく(重み固定の模擬で P(改善)=0.913、最悪5%で +0.16)。
   → [[feedback-thin-tail-is-variance-not-zero-expectation]]:**期待値は強く正だが、実現値は測るまで分からない**。
2. CNN-SDF の重みは **best-epoch on val 選択済み**なので CV 8.083 に未定量の楽観がある。
   ただし [exp264](../exp264/README.md) §6.4/6.6 のハンディキャップ掃引では、単体が 13.8ft(λ)/9.07ft(level ノイズ)
   まで劣化しても blend 利得は残る。
3. **本命(private 選定)に入れる前に必ず LB を1本測る**。転移率が分かれば
   [[exp236-public-lb-is-predictable-fixed-52-wells]] のアンカー法で以降は予測できる。
4. 保守的に始めるなら config セルの重みを §1.2 の表から選ぶだけでよい。

---

## 6. 再現手順

```bash
# 重みスイープ(全変種の総当たり + bootstrap + 感度、5分)
python3 EXP/exp265/sweep_weights.py

# 提出NB 生成(自己検査つき)
python3 EXP/exp265/build_submission_nb.py

# ローカル検証(test 3井で提出コードを実走、1分)
python3 EXP/exp265/verify_local.py
```

Kaggle 側:
1. `wody_wody/kaggle_infer_v3.1/` をデータセット `rogii-cnn-sdf-v31` としてアップロード
2. `submission_exp265_4arm_sdf.ipynb` をアップロードし、4つのデータセットをアタッチ
3. Accelerator = **GPU (T4)**、Internet = off で Run All
4. cell1 の存在チェックが全部 `OK` になっていることを確認してから実行を進める


---

## 7. ★追記(2026-07-22): SDF 単体の実測 LB が判明

本人から共有:

| 復号 | 773 CV | **public LB** | LB − CV |
|---|---|---|---|
| **argmin** | 8.0830 | **6.3** | **≈ −1.78** |
| viterbi | 8.1946 | **6.943** | −1.25 |

**この NB への含意**:

1. **`SDF_DECODE = "argmin"` の判断は正しかった**。CV 差は −0.111 だったが、**LB 差は −0.643**。
   同梱 `infer.py` の既定(viterbi)のまま出していたら 0.6 級を取りこぼしていた。
2. **w_SDF = 0.40 は CV だけで決めた値で、LB 基準では低すぎる可能性が高い**。
   SDF の LB−CV gap(−1.78)は full249(−0.78)より **1.0 ft 大きい**ので、
   public では SDF により大きな重みを置いた方が有利になる理屈。
   ただし private も同じとは限らない([[exp175-public-test-two-axis-reconstruction]]:
   blend 本命は両軸中立=773 CV で決めるべき、という原則)。
3. → **2本出して比べるのが筋**:
   - **A: CV 最適**(このNB既定) `0.40 / 0.05 / 0.15 / 0.40` … CV 6.7947
   - **B: LB 寄せ** `W_SDF` を 0.55〜0.65 に上げた版(config セル1行)
   B が LB で勝っても、private 選定は A(=CV 基準)を残す、という使い分けを推奨。


---

## 8. ★★実測結果(2026-07-22 提出)

| | 773 honest CV | **public LB** | LB − CV |
|---|---|---|---|
| exp249 3-arm (0.60/0.20/0.20) | 7.4831 | 6.558 | −0.925 |
| **exp265 4-arm (0.40/0.05/0.15/0.40)** | **6.7947** | **6.004** | **−0.791** |
| 差 | **−0.688** | **−0.554** | |

**🟢🟢🟢 team public LB 最良更新: exp262 6.385 → 6.004(−0.381)**

### 読み取り

1. **転移率 80%**(CV −0.688 → LB −0.554)。[[exp257]] の一般則
   「**新しい脱相関軸の追加は転移する(91%)/ 既存アームの磨きは転移しない(3.3%)**」を再確認する事例。
   CNN-SDF は表現も出力も既存アームと異なる**新しい軸**だったので、転移する側に入った。
2. **単体最強アームすら上回った**。SDF 単体 LB 6.3 → blend 6.004(−0.296)。
   「LB で強いアームが1本あるならそれ単体で出せばよい」ではなく、**ブレンドがまだ上を行く**。
3. **★事前に警戒した thin-tail リスクは顕在化しなかった**。
   CV 利得の 87.5% が上位50井(6.5%)由来で、52井模擬では P(改善)=0.913・最悪側5%で +0.16 だった
   ([exp264](../exp264/README.md) §6.5)。実測は素直に改善側に出た。
   → [[feedback-thin-tail-is-variance-not-zero-expectation]] のとおり
   **「期待値は正・実現値はばらつく」を、賭けて確かめた側の結果**。
4. アーム変種を CV 最良(f249_gpuK259 + film2seed, CV 6.7095)ではなく
   **デプロイ実体一致(f249_canon + warp_e207_raw, CV 6.7888)**にした判断は、
   結果として **clean な転移率の測定**を可能にした(変更点が「SDF 追加」1つだけだったため)。

### 次手

| 優先 | 案 | 根拠 |
|---|---|---|
| ★1 | **w_SDF を 0.55〜0.65 に上げた LB 寄せ版**を1本 A/B | SDF の LB−CV gap(−1.78)は full249(−0.78)より 1.0ft 大きい。public では SDF 偏重が有利な理屈 |
| ★2 | full249 を **exp250 nouk(259feat, LB 7.048)** に差し替え | 今回はあえて canonical(LB 7.093)のままにした。単体で −0.045 の上積み余地 |
| 3 | WARP 枠(w=0.05)を落として 3-arm 化 | CV では +0.029 の損だが、アセット1つ・実行時間を減らせる |

★ **private 選定は 773 CV 基準(=この 0.40 版)を残す**のが原則([[exp175]]: blend 本命は両軸中立)。
LB 寄せ版は public 最適化用の別枠として扱う。
