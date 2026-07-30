# exp281 — yiyu STRIDE-U(非PF)の geo_kmeans 5fold pooled CV **再現**

> ユーザ依頼(2026-07-25): 展開・解説した再現パッケージ
> `yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724.tar.gz` について、
> **geo_kmeans 5fold pooled CV の再現**をローカルで実行する。
> 追加依頼(同日): 「9.7522 じゃないの?」→ 看板値 9.752183 側も追う(STEP2)。

## ★ 全体像 — パッケージが謳う数値は2つあり、再現可能性が違う

| 数値 | 中身 | 生データだけで作れるか | 本 exp の結果 |
|---:|---|:--|---|
| **12.014705** | U-beam **単体**(ビーム探索アーム) | ✅ できる | 🟢 **再現 PASS**(12.014681, Δ−2.4e-5)= §0-2 |
| **9.752183** | `physical + U-beam` の**2アーム合成** | ❌ 参照 physical OOF 非同梱 | ⚠ **10.276915(+0.525 届かず)**= §5 |

★**9.752183 は「ファイルが無いから再現できない」のではなく、構造的に再現できない**。
参照 physical ヘッドは**旧 13.721006 STRIDE 合成経路の上で**学習されたもので、その legacy 資産も非同梱。
パッケージ同梱の `run_fresh_nested_physical_on_u.sh` は physical ヘッドを **U-beam の上で**学習するため、
**U-beam と共線(残差相関 0.865)になり2アーム構成が成立しない**(参照は 0.336)。実測で機序まで確認した(§5)。

## 0. 結論(STEP1 = U-beam 単体の再現)

| 指標 | 実測(exp281) | 期待値(パッケージ) | Δ | 判定 |
|---|---:|---:|---:|:--|
| **pooled RMSE** | **12.014681** | **12.014705** | **−2.40e-5** | 🟢 PASS(tol 5e-5) |
| level | 9.382324 | 9.382360 | −3.62e-5 | 🟢 |
| swing | 7.504969 | 7.504962 | +6.87e-6 | 🟢 |
| selected key | `post` | `post` | — | 🟢 |
| rows / wells | 3,783,989 / 773 | 3,783,989 / 773 | — | 🟢 |
| fold map SHA256 | `ac4351ce…d64da` | 同左 | — | 🟢 |
| dU射影 pooled(deg4, raw0.3) | **11.848779** | 11.848810 | −3.1e-5 | 🟢 |

1. ★**再現は成功**。公式検証器 [`cv/verify_reproduction.py`](../../yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/cv/verify_reproduction.py) が
   `"pass": true` を返した(残差 −2.4e-5 は tolerance 5e-5 の半分以下)。**fold 別 5値も報告値と ±7.5e-5 以内で一致**。
2. ★**fold map は [wody_wody/geo_kmeans_5fold.csv](../../wody_wody/geo_kmeans_5fold.csv) とバイト一致**(SHA256 が同一)。
   よって [exp270](../exp270/README.md)/[exp271](../exp271/README.md)/[exp275](../exp275/README.md) と**直接比較可能**な数値である。
3. ★**U-beam 単体 12.015 は我々の最弱アーム(WARP 11.054 / HMM 11.044)にも届かない**。dU射影後の 11.849 でようやく同帯。
   → **単体では採用理由ゼロ**。価値があるとすれば脱相関のみ([[material-arm-choose-by-correlation-not-standalone]])。
4. 【参考・追加測定】残差相関は **U-beam×WARP = 0.270** が全ペア中最小、U-beam×full249 = 0.463。
   exp275 の geo-aligned 丸め重み土台(6.8073)に第5アームとして凸で足すと **最良 6.7739(w=0.08, Δ−0.033)**。
   ただし**この w は pooled truth 上で選んだ = 楽観側の上限**であり、採否判断には exp275 の SLSQP 5アーム sweep が必要。
5. 実行コストは **773井 60.5 秒**(M5, 8スレッド, numba)。極めて安い。

![exp281 結果](exp281_u_beam_repro.png)

## 1. 再現手順(そのまま再実行できる)

環境はパッケージの `requirements-lock.txt` を**厳密に**満たす専用 venv を新規作成した。

```bash
python3.12 -m venv EXP/exp281/.venv
EXP/exp281/.venv/bin/python -m pip install -r \
  yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/requirements-lock.txt
# → py3.12.8 / numpy 2.2.6 / pandas 2.2.3 / numba 0.61.2 / joblib 1.5.3(参照は py3.12.13、他は完全一致)

# U-beam 本体(773井フル)
bash yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/scripts/run_u_beam.sh \
     $PWD/input 8 $PWD/EXP/exp281/artifacts/beam_u_v5      # → 60.5s

# 公式検証器
EXP/exp281/.venv/bin/python \
  yiyu_/.../cv/verify_reproduction.py \
  --fold-map yiyu_/.../OOF/geo_kmeans_5fold.csv \
  --u-beam EXP/exp281/artifacts/beam_u_v5/run_*/oof_best.npz   # → "pass": true

# fold別・dU射影・相関・第5アームprobe
EXP/exp008/.venv/bin/python EXP/exp281/analyze_repro.py       # → repro_summary.json
EXP/exp008/.venv/bin/python EXP/exp281/plot_results.py
```

- データは `input/train/`(773井 × `__horizontal_well.csv` + `__typewell.csv`)をそのまま使用。
- ★**argparse のデフォルトは意図的に旧互換であり、ロック構成と一致しない**(README_REPRO が警告)。
  `h-grid` 320-960 vs 70-500 / `rate-sigma` 0.012 vs 0.04 / `avg-cauchy` True vs `--no-avg-cauchy` /
  `adapt-k` 8.0・`zero-pull` 0.4 vs 共に 0。**必ず `scripts/run_u_beam.sh` 経由**で実行すること。
- 生成物: `artifacts/beam_u_v5/run_*/oof_best.npz`(pack: wells/truth/pred/key)、
  `artifacts/u_beam_canonical.npz`(canonical 行順の well/truth/pred/proj/fold、`.gitignore` 対象)。

## 2. 結果

### 2.1 geo_kmeans 5fold 別 RMSE

| fold | n_rows | n_wells | raw | dU射影 | handoff 報告値(射影) | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 733,914 | 154 | 12.887560 | 12.747983 | 12.748031 | −4.8e-5 |
| 1 | 739,998 | 155 | 11.185373 | 10.973605 | 10.973680 | −7.5e-5 |
| 2 | 774,283 | 155 | 12.135335 | 11.977111 | 11.977086 | +2.5e-5 |
| 3 | 780,194 | 155 | 11.949652 | 11.804584 | 11.804617 | −3.3e-5 |
| 4 | 755,600 | 154 | 11.861943 | 11.679817 | 11.679847 | −3.0e-5 |
| **pooled** | **3,783,989** | **773** | **12.014681** | **11.848779** | 11.848810 | −3.1e-5 |

- handoff の「fold 0 が突出して難しい(12.75)」も再現。
- **dU 射影の利得 = −0.1659 ft**。井ごとに `pred+dz`(=U空間)へ写して robust 4次多項式 fit、`0.3·raw + 0.7·fit` で戻すだけ。

### 2.2 井別テール(raw)

| mean | median | Q90 | Q95 |
|---:|---:|---:|---:|
| 8.2817 | 5.3016 | 19.0794 | 26.1594 |

中央値 5.30 は悪くないが Q95 = 26.16 と**テールが極めて重い**(handoff の caveat 4「U-beam alone has a weak Q95 tail」を実測で追認)。

### 2.3 同一 geo_kmeans fold 上でのアーム比較

| アーム | pooled RMSE | 出典 |
|---|---:|---|
| **exp275 4アーム blend(.35/.05/.15/.45)** | **6.8073** | [exp275](../exp275/README.md) |
| full249 | 7.9543 | [exp270](../exp270/README.md) |
| CNN-SDF(argmin) | 8.0830 | [exp264](../exp264/README.md) |
| HMM | 11.0444 | [exp223](../exp223/README.md) |
| WARP(raw) | 11.0542 | [exp271](../exp271/README.md) |
| **U-beam + dU射影** | 11.8488 | 本 exp |
| **U-beam(raw)** | **12.0147** | 本 exp |

★**土台検算として、既存4アームの standalone(7.9543 / 11.0542 / 11.0444 / 8.0830)と exp275 丸め重みの
6.807297 を本スクリプトが独立に再現**した。= 行順・drift 空間・fold 割当を取り違えていないことの確証。

### 2.4 【参考】脱相関と第5アーム probe

残差 Pearson 相関(全アーム geo fold):

| | full249 | WARP | HMM | SDF | **U-beam** |
|---|---:|---:|---:|---:|---:|
| full249 | 1.000 | 0.518 | 0.490 | 0.502 | **0.463** |
| WARP | | 1.000 | 0.284 | 0.442 | **0.270** |
| HMM | | | 1.000 | 0.309 | **0.306** |
| SDF | | | | 1.000 | **0.359** |

exp275 土台(6.8073)に `(1−w)·base + w·U` で足す:

| w | 0.02 | 0.05 | **0.08** | 0.10 | 0.15 | 0.20 |
|---|---:|---:|---:|---:|---:|---:|
| U raw | 6.7893 | **6.7746** | 6.7749 | 6.7834 | 6.8334 | 6.9238 |
| U + 射影 | 6.7894 | 6.7745 | **6.7739** | 6.7816 | 6.8285 | 6.9143 |

⚠**この −0.033 は上限**。(a) w を pooled truth 上で走査して選んでいる、(b) 既存4アームの重みを再最適化していない、
(c) [[simplex-grid-must-be-cross-checked-with-slsqp]] の突合を通していない。**採否は 5アーム SLSQP + 井単位 bootstrap が必要**。

## 3. 再現に関する注意(コードを読んで確認した事実)

1. ★**U-beam は学習パラメタを持たない**。各井のデコードは「自井の MD/X/Y/Z/GR + pre-PS の `TVT_input` + 自井の typewell」
   だけで閉じており、他井を一切参照しない。**したがって fold 分割に依存せず、pooled RMSE は fold 定義と無関係**に決まる。
   fold map は(i) 行順・行数のプロトコル指紋、(ii) fold 別内訳の報告、にのみ使われる。
   → **この意味で U-beam アームは fold-free / leak-free**であり、我々のどの CV 分割にもそのまま載せられる。
2. ⚠ ただし `run()` は `{map, post, blend_a0.05…0.35}` の **7候補から pooled RMSE 最小を全 773 井の正解で選ぶ**
   ([stride_backbone_beam_v4.py:730-736](../../yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/cv/stride_backbone_beam_v4.py#L730-L736))。
   今回 `post`(12.0147)が 2位 `blend_a0.05`(12.0205)に 0.0058 差で勝った。スカラー1個の 7 択なので実害は小さいが、
   **アームとして使うなら `key="post"` を事前固定**すべき。
3. ⚠ dU 射影の `(degree=4, raw_weight=0.3)` も全データ sweep で選ばれた固定値
   ([analyze_physical_u_oof.py:105](../../yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/cv/analyze_physical_u_oof.py#L105) にハードコード)。
   −0.166 ft のうち一部は選択バイアス。fold-crossfit 版は `du_projection_oof.py` に同梱されているので突合可能。
4. Δ ≈ 2e-5 の残差は py3.12.8 vs 参照 3.12.13 / BLAS の累積順の差と考えられ、バグではない
   (numpy/pandas/numba/joblib はロックと完全一致)。
5. 9.752183 については §5(STEP2)で別途追った。

## 5. STEP2 — fresh nested physical ヘッド + U-beam(看板値 9.752183 への挑戦)

`run_fresh_nested_physical_on_u.sh` を `input/` と本 exp の U-beam 出力に対して実行(**約35分**)。
outer fold f ごとに、地層面 `ANCC/ASTNU/ASTNL/EGFDU/EGFDL/BUDA`(train のみで test スキーマに無い)を
**fold f を全ての fit から除いた**近傍96井×2次加重ridge で空間再構成 → その面特徴 + 幾何/GR/typewell/candidate_U
計79列で LightGBM(47 leaves)が **U-beam 経路への残差**を学習 → 5 fold 組み立て → outer-fold honest な
2アーム重み → dU射影。

```bash
PATH="$PWD/EXP/exp281/.venv/bin:$PATH" bash yiyu_/.../scripts/run_fresh_nested_physical_on_u.sh \
  $PWD/input <U_BEAM_NPZ> $PWD/EXP/exp281/artifacts/fresh_nested
EXP/exp008/.venv/bin/python EXP/exp281/analyze_fresh_nested.py
```

### 5.1 結果 — 10.276915(参照に **+0.525 届かず**)

| 段階 | pooled RMSE | level | swing | Q95(井) |
|---|---:|---:|---:|---:|
| U-beam 単体 | 12.014681 | 9.3823 | 7.5050 | 26.16 |
| + physical ヘッド単体 | 10.447664 | 8.0625 | 6.6446 | 21.37 |
| 2アーム raw | 10.400388 | 8.0575 | 6.5761 | 20.63 |
| **2アーム + dU射影** | **10.276915** | 8.0603 | 6.3755 | 20.18 |
| *参照(handoff)* | *9.752183* | *7.6051* | *6.1047* | *18.68* |

fold別(射影後): 11.2312 / 9.0452 / 10.2497 / 10.9312 / 9.7587(参照 11.0637 / 9.1970 / 9.0990 / 10.2098 / 9.0597)。
physical ヘッド単体は fold ごとに U-beam を **−1.1〜−1.9 ft** 押し上げており、ヘッド自体は正常に機能している。

### 5.2 ★機序 — 差の正体は「2アームが2アームになっていない」

| | 本 exp(fresh) | 参照(handoff) |
|---|---:|---:|
| **physical × U-beam 残差相関** | **0.8646** | **0.3356** |
| physical の重み(fold間) | 0.765 – 0.813 | 0.511 – 0.563 |
| U-beam の重み(fold間) | **0.098 – 0.130** | 0.486 – 0.530 |

★**我々の physical ヘッドは U-beam の残差を学習する**(`target = truth − u_beam`、
[stride_physical_lgb_geo5.py:384](../../yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/cv/stride_physical_lgb_geo5.py#L384))ので、
**構造的に U-beam と共線**になる(0.865)。結果、合成は実質1アームで、U-beam の重みは 0.10 程度しか付かない。
一方**参照の physical ヘッドは旧 13.721006 STRIDE 合成経路の上で学習された別経路**なので、U-beam と 0.336 しか
相関せず、**ほぼ 50/50 の真の2アーム**として機能した。9.752183 の 0.5 ft ぶんは**この脱相関そのもの**である。

→ ★**9.752183 はこのパッケージ単体からは構造的に再現不能**。再現するには参照 OOF
`physical_lgb_v8_nested_l47/oof_direct.npy`(3,783,989行)を yiyu 氏から受領するしかない。
README_REPRO の「The historical physical head was trained on the earlier `13.721006` HMM/DP/beam composite,
whose complete legacy output assets are also not included.」がまさにこれを指している。

### 5.3 ★我々にとっての含意 — physical ヘッドは載せない方がよい

| アーム | pooled RMSE | ×full249 | ×WARP | ×HMM | ×SDF | 第5アーム probe(exp275 土台 6.8073) |
|---|---:|---:|---:|---:|---:|---|
| **U-beam(生)** | 12.015 | **0.463** | **0.270** | 0.306 | 0.359 | **6.7739**(w=0.08)= **Δ−0.033** |
| STRIDE 2アーム | 10.277 | 0.618 | 0.485 | 0.332 | 0.501 | **6.8073**(w=0.00)= **Δ±0** 単調悪化 |

★**physical ヘッドを載せると単体スコアは −1.74 ft 良くなるのに、我々への価値はゼロになる**。
理由は明快で、physical ヘッドは **LGBM × 幾何/GR/地層面特徴 = full249 と同じファミリー**であり、
足した瞬間に full249 との相関が 0.463 → 0.618 に上がるから。
= [[blend-gains-come-from-decorrelation-not-arm-polish]] の教科書的な実例(**アーム磨きが blend 価値を殺した**)。

→ **yiyu 由来で我々が欲しいのは 9.75 の完成品ではなく、生の U-beam(12.015)の方**。

![exp281 STEP2](exp281_fresh_nested.png)

## 6. 次にやるなら

優先順:

1. **dU 射影を我々のアーム/ブレンドに適用**(学習不要・60行)。[exp279](../exp279/README.md) の winsor + 奇3次 de-shrink
   (6.5775)とは別軸(あちらはスケール、こちらは井ごとの経路平滑性事前)なので重ねられる可能性がある。
   ※ただし exp279 チャンピオンは既に多項式較正を含むため、**衝突しないかを honest 5fold で確認**すること。
2. **U-beam を第5アームとして exp275 の SLSQP sweep に正式投入**(上の −0.033 の真値化)。OOF は既に
   `artifacts/u_beam_canonical.npz` に canonical 行順で保存済なので、追加コストはほぼゼロ。
3. **我々の HMM/CRF([exp223](../exp223/README.md)/[exp237](../exp237/README.md))の状態を TVT → U = TVT+Z に替える**。
   yiyu 側ではこれが最大の単一改善(13.721 → 12.015 = −1.71 ft)だった。[[exp116-tvt-egfdl-z-identity]] の直接応用。
4. **9.752183 をどうしても再現するなら** yiyu 氏に `physical_lgb_v8_nested_l47/oof_direct.npy`
   (3,783,989行, canonical geo5 行順)を依頼する。fold map はバイト一致なので位置合わせ不要で即検証できる。
   ただし §5.3 の通り**その完成品は我々の blend には無価値**(full249 と corr 0.618)なので、
   依頼の目的は「再現の完遂」であって「アームの獲得」ではない。獲得目的なら生の U-beam で足りている。

## 7. やらないと決めたこと

- ★**physical ヘッド(fresh も参照も)を我々のブレンドに入れない**。単体 −1.74 ft と引き換えに
  full249 との相関が 0.463→0.618 に上がり、第5アーム利得が −0.033 → ±0 に消える(§5.3)。
- **physical ヘッドのハイパラ探索**(rounds/leaves/面 neighbors 等)もしない。上と同じ理由で、
  単体スコアを磨いても我々の blend 価値は上がらない([[blend-gains-come-from-decorrelation-not-arm-polish]])。
  なお physical ヘッドは early stopping の valid が held fold そのもの
  ([stride_physical_lgb_geo5.py:391-414](../../yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/cv/stride_physical_lgb_geo5.py#L391-L414))
  = 木の本数だけ held fold の正解で選ばれており、10.4477 は僅かに楽観側。採らないので追及しない。
