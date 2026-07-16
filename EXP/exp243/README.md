# exp243 — exp234a / exp234 に full249(yiyu) を追加し、最適ブレンド比率を模索

> ユーザ依頼: arm 構成は **exp234a**(A のみ = m23add CB, geo なし)/ **exp234**(A+B = m23add CB + geo M3 arm)の
> 「状態」に固定し、そこへ [exp242](../exp242/README.md) で移植した **full249(yiyu)** を新アームとして組み込んで
> **最適ブレンド比率を模索**する。full249 の public LB ≈ **7.0-7.1**(ユーザ提供)。

## 前提(判断軸・方法は exp234 を踏襲)

- **判断軸 = honest 773 CV + exp094 projection(deg4/raw_w0.30)** = exp222/exp226/exp234 と同一。
- **比率探索の本命 = 制約付き β(1DOF)**: 既存構成を `(1−β)` 倍 + `full249=β`。exp234 が geo を α で足したのと
  同じ流儀。full 再最適(全アーム自由)は [[exp234]]/[[exp222]]/[[exp210]] で **anti-transfer** と判明済なので
  **nested group-5fold OOS 転移ガード**付きの参考測定に留める。
- **est public LB = exp236 アンカーモデル**(`model_rmse(w, mpub, ρ) + dproj + 0.424 bias`, LOO ±0.09 検証済)。
  `mpub` に full249=**7.05** を追加(感度 7.0/7.05/7.1 も測定)。

## アーム構成(8 本)

`[pf, hgb(=m23add CB), cnn, warp, pers, hmm, geo(=M3), full249]`
- base 6 = `optimize226.assemble6()`(pf/hgb/cnn/warp/pers/hmm)、hgb を exp234 の `m23add` CB per-point に置換。
- geo = exp234 `oof_m3.npz['m3_d']`(M3, honest 9.358)。
- **full249 = exp242 `oof_full249.npz['oof']`**(honest 7.877, canonical 点順一致を assert)。

**2 つの base 状態**(exp234_final_candidates.csv の deployed 重みを厳密使用):
- **exp234a**(geo=0): W226 重み据置。CV+proj safe/bal/priv = 7.3578/7.3582/7.3128。
- **exp234**(geo=M3, 制約付き α): α=0.14/0.20/0.14。CV+proj = 7.2872/7.2184/7.2448。

## full249 の性質(exp242 + 本 exp)

- standalone honest CV **7.877**(= 我々の最良単体 cb 8.255 より強い)。
- 残差相関 ρ(full249 vs 各アーム): pf0.76 / hgb0.78 / cnn0.79 / **warp0.51 / hmm0.49 / geo0.62 / pers0.56** →
  既存アームと**脱相関**(特に warp/hmm)。
- **public 有利度 = LB 7.05 − CV 7.877 = −0.83** → private/public **両方**に効く(geo は +1.00 で public 不利だった
  のと対照的)。

## 実行

```bash
EXP/exp008/.venv/bin/python EXP/exp243/blend243.py   # β sweep + full再最適 + OOS + bootstrap + est LB
```

## 結果

base 再現は 6 点すべて CSV と **Δ0.0000 完全一致**(重みベクトル正しい)。full249 standalone CV = **7.877**、
残差 ρ: warp0.51 / hmm0.49 / geo0.62 / pers0.56 / pf0.76 / hgb0.78 / cnn0.79 = 既存アームと脱相関。

### 制約付き β sweep(full249 追加 = ユーザ依頼の「最適比率」)

| base | variant | base CV | **+full249 β** | **CV+proj** | Δ | est LB | boot P |
|---|---|---:|---:|---:|---:|---:|---:|
| exp234a | safe | 7.3578 | 0.28 | 7.2644 | −0.093 | 7.000 | 0.995 |
| exp234a | **balanced** | 7.3582 | 0.32 | 7.2025 | **−0.156** | **6.785** | 0.999 |
| exp234a | private | 7.3128 | 0.28 | 7.2060 | −0.107 | 6.928 | 0.995 |
| exp234 | safe | 7.2872 | 0.24 | 7.2154 | −0.072 | 7.117 | 0.980 |
| exp234 | **balanced** | 7.2184 | 0.26 | **7.1268** | −0.092 | 6.959 | 0.985 |
| exp234 | private | 7.2448 | 0.26 | 7.1630 | −0.082 | 7.044 | 0.980 |

full249 は **β≈0.24-0.32 と大きな重み**を取りにいく(強アーム)。bootstrap P(改善)=**0.98-0.999** で有意。

### full 再最適(全アーム自由, 参考)= ★OOS 転移する

| base | CV+proj | full249 w | **OOS(再最適 vs safe固定)** |
|---|---:|---:|---|
| exp234a + full249 | 7.1510 | 0.442 | 7.3097 vs 7.4301 = **−0.120 🟢transfers** |
| **exp234 + full249** | **7.1044** | 0.445 | 7.2655 vs 7.3379 = **−0.072 🟢transfers** |

★**full 再最適が anti-transfer にならない**([[exp234]] の geo では anti-transfer だった)。full249 が強く独立な
ため、再最適が full249 に w≈0.44 を置いても fold を跨いで generalize する。best CV+proj = **7.1044**。

### est public LB(full249 anchor 感度 7.0/7.05/7.1)

full249 weight が 0.26-0.32 なので anchor ±0.05 に対し est LB は ±0.015 とロバスト。
最良 est LB = **exp234a balanced + full249 β0.32 → 6.785**(@7.05, 幾何 geo を含まない分 public 罰が無い)。

### 最良候補の重みベクトル

```
# private 本命(CV最良, 制約付き=転移安全)  exp234 + full249 balanced β0.26  CV 7.1268 / estLB 6.959
  pf0.164 hgb0.224 cnn0.060 warp0.149 pers-0.099 hmm0.095 geo0.148 full249 0.26
# private 上振れ(full再最適, OOS転移確認)   exp234 + full249 full-reopt      CV 7.1044 / estLB 6.871
  hgb0.223 warp0.106 pers-0.120 hmm0.191 geo0.155 full249 0.445
# public 狙い(est LB最良, geo無し)          exp234a + full249 balanced β0.32 CV 7.2025 / estLB 6.785
  pf0.188 hgb0.257 cnn0.069 warp0.171 pers-0.114 hmm0.109 full249 0.32
```

## 結論

1. ★**full249 は private・public 両方を改善する純粋な upside**。exp234 に対し honest CV+proj を
   **−0.07〜−0.16**、full 再最適なら **7.1044**(team 最良 honest CV 更新、exp234 A+B ~7.18 から −0.08)。
   est LB も改善(最良 6.785、exp226 balanced 6.897 / exp236 6.775 と競合)。**geo と違い public を痛めない**
   (public 有利度 −0.83)。bootstrap P=0.98-0.999。
2. **推奨 2 枠**(exp226/exp234 の運用踏襲, 判断軸=honest CV=private 期待):
   - **private 本命** = `exp234 + full249 balanced β0.26`(**CV 7.1268**, 制約付き=転移安全)。
     上振れ枠として full 再最適(**7.1044**, OOS 転移確認済)も候補。
   - **public 枠** = `exp234a + full249 balanced β0.32`(**est LB 6.785**, geo 無しで public 罰なし)。
3. ★**full 再最適が転移する**のは exp234(geo)からの質的変化。full249 の強さ+独立性ゆえ。ただし本命は
   ユーザ依頼どおり「exp234 状態 + 最適比率」= 制約付き β。full 再最適は検証された上振れとして併記。
4. ⚠**留意**: full249 の honest CV 7.877 は特徴軽微リーク(yiyu §6.6)でやや楽観の恐れ → CV 利得は割り引く。
   一方 **est LB は実測アンカー(7.0-7.1)ベースなので信頼度が高い**。→ public 側の改善の方が確度が高い。
5. **次手**: 提出 NB 化(exp234 の build_submission_nb 型で、full249 の推論を Kaggle に載せる)。
   ⚠full249 の特徴生成は Kaggle で ~389s/3井、773井フルは重い → 推論時間の検証が必要([[exp242]])。

## 提出 NB(6本)

[build_submission_nb.py](build_submission_nb.py) が exp234 の6/7アームNB(HMM/exp233/CB/geo/PF/CNN/WARP)を
**verbatim 再利用**し、**Part 6: full249 セル**(test 特徴 build→5fold 平均 drift)+ **8アーム blend** を追加。
変更は ①CONFIG に `FULL249_DIR` 追加 ②full249 セル ③blend8(W_FULL249) の3点のみ。

full249 の test 推論は [test_full249_infer.py](test_full249_infer.py) で**ローカル検証済**(input/test 3井,
特徴 build is_train=False 完走, **5fold 平均 vs train OOF drift corr 0.9666 / MAD 2.2ft**, 全 finite)。

| NB | 構成 | β | CV+proj | est LB | 位置づけ |
|---|---|---:|---:|---:|---|
| `submission_exp243_balanced_nb.ipynb` | exp234+full249 | 0.26 | **7.1268** | 6.959 | ★private 本命 |
| `submission_exp243_safe_nb.ipynb` | exp234+full249 | 0.24 | 7.2154 | 7.117 | private safe |
| `submission_exp243_private_nb.ipynb` | exp234+full249 | 0.26 | 7.1630 | 7.044 | private 積極 |
| `submission_exp243a_balanced_nb.ipynb` | exp234a+full249(geo=0) | 0.32 | 7.2025 | **6.785** | ★public 枠 |
| `submission_exp243a_safe_nb.ipynb` | exp234a+full249 | 0.28 | 7.2644 | 7.000 | public safe |
| `submission_exp243a_private_nb.ipynb` | exp234a+full249 | 0.28 | 7.2060 | 6.928 | public 積極 |

### ★アタッチ必須データセット(exp234 の4点 + full249 の1点)

| データ | Kaggle パス(CONFIG セル)| 備考 |
|---|---|---|
| コンペデータ | `COMP_DIR` | 全アーム |
| exp202_train_aug50.parquet | `TRAIN_PARQUET`(~594MB)| CB arm |
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR` | CNN arm |
| exp207 WARP bundle | `WARP_DEPLOY_DIR` | WARP arm |
| **★full249(yiyu)** | `FULL249_DIR` | **要新規アップロード**: `yiyu_/full249/` を Kaggle データセット化(`public_xgb_train19_source.py` + `models/fold1..5.txt` + `feature_columns.json`)|

- Accelerator **GPU(T4)必須** / Internet Off 可 / 出力 `submission.csv`。パスは冒頭 CONFIG セル1つに集約。
- ⚠**コスト**: exp234(~4-6h)+ full249 特徴 build(test, phys/lik-PF が律速, CPU)。3井で 77s(大半 numba compile)、
  実 test 規模次第で **~15-30分** 増。9h 逼迫時は full249 セルを外せば exp234 に戻る(full249_df 失敗時も
  自動で row_mean フォールバック=NB は落ちない)。

## 生成物

| ファイル | 内容 |
|---|---|
| `blend243.py` | full249 追加 + β sweep + full再最適 + OOS + bootstrap + est LB |
| `build_submission_nb.py` | 提出NB 6本の生成器(exp234 セル再利用 + full249 + 8アーム blend) |
| `test_full249_infer.py` | full249 test 推論のローカル検証(3井 corr 0.9666) |
| `submission_exp243{,a}_{safe,balanced,private}_nb.ipynb` | 提出NB 6本 |
| `exp243_results.csv` | 全候補の CV+proj / est LB / bootstrap / 重み |
| `exp243_blend.png` | β sweep 曲線 + 効果比較 |
