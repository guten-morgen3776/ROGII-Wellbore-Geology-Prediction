# exp289 — ModelB(geo_v5na 411列)に FG2-NUPF-A2 由来の「17次元 path ブロック」を足す

> ユーザ依頼(2026-07-31): チームメイトから
> **「ModelB の特徴に 17次元の path — FG2-NUPF-A2(full249 + FG2 + nested UPF +
> `path_full249_d` + `path_warp_d` + `path_hmm_d` + `path_stride_d`)— を足すだけで、
> CV も LB も改善した」** との報告があった。これを我々の土台で検証する。
>
> **§1-§9 は実行前に書いた設計と事前登録した予測。書き換えていない。**

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp289/bench_upf.py --wells 128 --threads 4 --chunk 128   # UPF の単価実測
$VENV EXP/exp289/audit_struct_cloud.py --wells 120                  # リーク監査
# Kaggle: kaggle/build_upf_paths_kaggle.ipynb → results-18/ に配置
$VENV EXP/exp289/upf_columns.py          # 17列の定義確認
EXP/exp289/run_all.sh                    # 11 run(3.5時間)
$VENV EXP/exp289/evaluate.py
$VENV EXP/exp289/blend_transfer.py
$VENV EXP/exp289/plot_results.py
```

---

## 0. 結論 — ★**GO。yiyu の主張は再現し、しかも中身は1つの族に集中していた**

1. ★★**17列で CV は本当に改善する**。geo_v5na **6.7735 → 6.6915(Δ −0.0820)**。
   seed 3本平均でも **6.7807 → 6.7018(Δ −0.0789 ± 0.0096 SE、t = 8.2)**。
   [[exp282]] の MDE 0.0132 の **6倍**、井単位 paired bootstrap 2000回で
   **95%区間 [−0.170, −0.001] / P(改善) = 0.976**。
2. ★★★**効果は 100% が UPF10 由来。生 path 7列は null**。
   `upf10`(421列) **−0.0823** ≈ `full17`(428列) **−0.0820**、`path7`(418列)は **+0.0079**(MDE 内)。
   → **我々の v5na は既に4経路を `*_base_d` として持っており**(実測: `path_stride_d` ≡ `sdf_base_d` で
   max|Δ|=0、`path_hmm_d`/`path_warp_d` も 5e-4 以下)、yiyu の17列のうち我々に新しいのは UPF だけだった。
   [README §1](#1-17列の分解--我々の土台に既に有るか) の事前分解が当たっていた。
3. ★★★**UPF 内部は強い交互作用。確信度列は「予測子」でなく「ゲート」**。
   `upf_path`(経路1列) −0.0327 / `upf_stats`(井ごとの確信度9列) −0.0179 /
   両方 −0.0823 → **単純和 −0.0506 に対し交互作用 −0.0317 = 効果の 38%**。
   木は「PF 事後が多峰で曖昧な井では UPF 経路を信じない」という条件分岐を作れるが、
   **片方だけでは作れない**。[[exp285]]「confidence 列は木が16倍使うのに RMSE は動かない」は
   **単独では今回も成立**(−0.018)、しかし**ゲート相手が同席すると load-bearing になる**。
4. ★**ブレンドにも 44% 転移した**。[exp287](../exp287/README.md) の4アーム P3 ブレンドで
   **6.4932 → 6.4432**(seed 平均 6.4951 → 6.4604、**Δ −0.0347 / 転移率 0.44**)。
   ModelB の重みも 0.448 → 0.487 に上がる。
   [[exp285-arm-gain-transfer-decays-by-exposure-layer]] の GBDT スタック 7% や
   [[exp283]] の −100% と違い、**この軸は減衰が浅い**。
5. ★**難井ほど効く**。井バケット別 Δ = good ≤6 **−0.028** / medium 6-10 **−0.091** / hard >10 **−0.141**。
   yiyu の 334 が hard 井で −3.44 だったのと同じ形(規模は露出差で1/20)。
6. ⚠**脱相関はしていない**。SDF との残差相関 0.742 → 0.744、WARP 0.595 → 0.594、HMM 0.560 → 0.561。
   つまり利得は [[blend-gains-come-from-decorrelation-not-arm-polish]] の言う「脱相関」由来ではなく
   **アーム自体が強くなった**ぶん。それでも 44% 転移したのは、
   ModelB がブレンドの主重み(0.45-0.49)を持つアームだからと解釈できる。
7. ⚠**dup 列を抜くと悪化する**(予想外)。`full14`(dup 3列除去, 425列)は **−0.0480** で
   `full17`(−0.0820)より **+0.034 悪い**。差分列 `path_X_minus_full249` は
   素の path が同席していないと害になる。ただし σ_run 0.0144 の 2.4σ なので断定はしない。
   **実務的には `upf10`(421列)が最良かつ最小**なので、この軸は追わない。

### ★★public LB 実測(2026-08-01 提出)

```
public LB = 5.814   ← team 最良を更新(exp287 5.822 から −0.008)
ΔCV −0.0501  →  ΔLB −0.008  =  転移率 16%   ← 事前登録 P6「<30%」的中
gap(LB − CV): exp287 −0.671  →  exp289 −0.629   (0.042 縮小)
```

★[[exp287-modelb-as-arm-not-final-product]] の 42% ほどではないが、**正の転移**。
[[exp285]](0%)や [[exp283]](−100%)と違い、**ModelB に「我々に無い独立観測」を入れる軸は public にも届く**。
⚠ただし §0-6 のとおり**脱相関はゼロ**(SDF 残差corr 0.742→0.744)なので、
利得は脱相関でなく**アーム強化**由来。それでも 16% 転移したのは
ModelB がブレンドの主重み(0.49)を持つアームだからと解釈できる。
gap がさらに縮んだのも exp287 と同方向(CV を取りに行く改変が public-favorable 寄りを削る)。

**判定**: ★**`upf10`(UPF 10列追加、421列)を採用・提出済み**。
単体 6.6913 / 4アームブレンド CV 6.4432 / **public LB 5.814(team 最良)**。
17列すべてを足す必要は無い(生 path 7列は無駄に列を増やすだけ)。

### 事前登録した予測の答え合わせ(§8)

| 予測 | 内容 | 結果 |
|---|---|---|
| **P1** | path7 は \|Δ\| < 0.02 | ✅ **+0.0079** |
| **P2** | upf10 は −0.02〜−0.10 | ✅ **−0.079**(seed 平均) |
| **P2b** | 効果の大半は `upf_path_d` 1列、stats 9列は \|Δ\|<0.02 | ❌ **外れ**。1列は 40% どまりで、**交互作用 38%** が同格の主因 |
| **P3** | full17 ≈ path7 + upf10(加算的) | ✅ 予測 −0.074 / 実測 −0.082 |
| **P4** | gain は大きく出るが RMSE は動かない | ✅ `path_full249_d` gain **rank 3**・`path_stride_d` **rank 8** なのに path7 は null |
| **P5** | ブレンド転移率 < 50% | ✅ **44%** |
| **P6** | public LB 転移率 < 30% | ✅ **16%**(5.822→5.814) |
| **P7′** | cached/strict どちらでも同符号・同オーダー | ⏸ own-fold-out のみ実施 |

![exp289 結果](exp289_upf_transplant.png)

### 全 variant(seed 42)

| variant | 列数 | pooled | Δ vs base | level | swing | 4アームblend | Δblend | 転移率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none`(基準) | 411 | 6.7735 | — | 4.8653 | 4.7127 | 6.4932 | — | — |
| `path7` | 418 | 6.7814 | +0.0079 | 4.8731 | 4.7160 | 6.4837 | −0.0095 | — |
| `upf_stats` | 420 | 6.7556 | −0.0179 | 4.8344 | 4.7188 | 6.4850 | −0.0082 | 0.46 |
| `upf_path` | 412 | 6.7409 | −0.0327 | 4.8227 | 4.7096 | 6.4744 | −0.0188 | 0.58 |
| `full14` | 425 | 6.7256 | −0.0480 | 4.8040 | 4.7068 | 6.4664 | −0.0268 | 0.56 |
| **`upf10`** | **421** | **6.6913** | **−0.0823** | 4.7886 | 4.6736 | **6.4432** | **−0.0501** | 0.61 |
| `full17` | 428 | 6.6915 | −0.0820 | 4.7826 | 4.6801 | 6.4513 | −0.0419 | 0.51 |

**level も swing も動いた**(upf10: level 4.8653→4.7886 / swing 4.7127→4.6736)。
[[exp282-rmse-hides-level-swing-cancellation]] の相殺は起きていない。
level −0.077 は [[exp282-level-is-immovable-by-features]] の「64セルで sd 0.0168」に対し **4.6σ** で、
**「level は特徴では動かない」への初めての反例**になる。

### 検証ゲート(§5)の結果

| ゲート | 結果 |
|---|---|
| 1. 再現(`--variant none` が geo_v5na と一致) | ✅ **max\|Δ\| = 0.000e+00** |
| 2. 重複検定 | ⚠ `path_stride_d` ≡ `sdf_base_d`(max\|Δ\|=0)ほか2列も dup と判明 → variant を分けて両方測定 |
| 3. リーク検定 | ✅ 追加列 max\|ρ\| **0.8649** < 既存411列 max **0.8833**(`public_lgb_base_d`) |
| 4. 行順 | ✅ 生 path 4本の standalone が exp287 記録値と完全一致(7.9543/11.0542/11.0444/8.0830) |
| 5. 列数 | ✅ 411/412/418/420/421/425/428 すべて `--expect-cols` 通過 |
| 6. ブレンド | ✅ 基準の4アーム P3 が **6.4932** = exp287 と一致 |
| 7. early stopping | ✅ best_iter 崩壊なし([exp288](../exp288/README.md) の fold3 1261→385 のような事故は起きていない) |

### UPF アーム単体の情報量(参考)

Kaggle が出した 4ファミリ path を「自分の fold を除外した outer」で組むと:

```
upf_path_d(4ファミリ事前重み平均)  RMSE = 9.0544
  fam1 struct_hybrid                     10.6937
  fam2 softobs055                        10.4011
  fam3 softobs060_r075                    9.4180
  fam4 starttight                         9.1725
persistence(drift=0)                     15.9099   ← exp001 と完全一致(集計の検算)
```

**9.05 は我々のアーム序列で ModelB 6.77 < full249 7.95 < CNN-SDF 8.08 < UPF 9.05 < HMM 11.04 ≈ WARP 11.05 の位置**。
4ファミリ平均が単体最良(9.17)を上回っており、アンサンブルが効いている。
残差相関は full249 0.707 / ModelB 0.634。

---

## ★スコアの帰属(exp288 と同じ注意書き)

| 対象 | 773 geo CV | public LB |
|---|---:|---:|
| **geo_v5na 単体(411列)** ← **本 exp が動かすのはここ** | **6.7735** | **5.939** |
| exp287 4アーム線形ブレンド(geo_v5na + WARP + HMM + SDF) | 6.4932 | **5.822**(team 最良) |

本 exp が改変するのは **ブレンドの1本目(ModelB)だけ**。したがって
**比較の基準は 6.7735 であって 6.4932 ではない**。ブレンド後の値は §5 の P7 として別に測る。

## 先行 exp との関係

| exp | 何を ModelB に足したか | 結果 |
|---|---|---|
| [exp285](../exp285/README.md) | SDF 系の露出を増やす | 単体 −0.575 → GBDT スタック 7% → **実測 LB 0%** |
| [exp286](../exp286/README.md) | SDF を GBDT 特徴/線形アームで比較 | どちらでも終点は同じ(wash) |
| [exp288](../exp288/README.md) | yiyu arm D の `cons_*` 11列 | ★**NO-GO**。+0.024〜+0.041 と**わずかに害** |
| **exp289(本 exp)** | **生 path 4 + nested UPF 10 + α** | — |

★[exp288](../exp288/README.md) が閉じたのは「**4経路を集約した統計量**(median / 符号一致)」の軸であって、
本 exp の「**経路そのもの**と **UPF(= 我々に存在しない独立観測)**」の軸ではない。
両者を混同しないこと。

---

## 1. 「17列」の分解 — 我々の土台に既に有るか

出所は [ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/)
(2026-07-31 受領。334 = full249 249 + FG2 26 + nested UPF 10 + nested A2 49、canonical pooled RMSE **7.071852**)。

| 報告に出てくる要素 | yiyu の次元 | v5na(411列)の等価物 | 新規性 |
|---|---:|---|---|
| `path_full249_d` | 1 | `sg_prop_d`(exp249 anchor の sg pass) / [exp270](../exp270/README.md) full249_geo 7.9543 | **ほぼ有り** |
| `path_warp_d` | 1 | `warp_sg_prop_d` | **有り** |
| `path_hmm_d` | 1 | `hmm_sg_prop_d` | **有り** |
| `path_stride_d` | 1 | `sdf_sg_prop_d`(我々の4本目は SDF)。STRIDE 実体は [exp281](../exp281/README.md) U-beam 12.0147 | **部分的** |
| **nested UPF** | **10** | **無い**(`upf` を含む列は 411列中 0) | ★**完全新規** |
| FG2 | 26 | `tvtF_{ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA}_d` / `mk3_*` は近縁だが `tm_tau_*` / `tm_surface_gap_*` は無い | **部分的** |
| full249 | 249 | [exp270](../exp270/README.md) `oof_geo.npz` 7.9543 | **有り** |

### ★17 の内訳が確定していない(確認事項 #1)

報告文の "17-dimensional path (FG2-NUPF-A2 (full249 + FG2 + nested UPF + path_*4))" は
2通りに読める。**どちらでも UPF10 が共通の中核**であり、**我々の土台に唯一存在しない族**なので、
主軸は UPF に置く。列集合は config で切替可能にする。

| 解釈 | 内訳 | 計 |
|---|---|---:|
| **A(推奨・既定)** | nested UPF 10 + 生 path 4 + 差分 3(`path_{warp,hmm,stride}_minus_full249`) | **17** |
| B | fg2_nupf_a2 予測 1 + full249 予測 1 + FG2 予測 1 + nested UPF 10 + 生 path 4 | **17** |

解釈 B の「予測 1 列」3本は、我々側では `sg_base_d`(exp249 anchor)/ exp270 full249_geo /
本パッケージの frozen OOF で代替できる(§2 参照)。

---

## 2. ★ブロッカー: UPF10 は我々の土台で作れない

### 2-1. 受領パッケージに sidecar 実体が無い

`ASSET_MANIFEST.json` のとおり、A2 sidecar(**各 742MB**)/ UPF10 sidecar / nested path stack は
**向こうのホスト `/root/rogii/` に残置**されており、パッケージには**コードと列名リストしか入っていない**。
同梱の frozen 資産は `frozen_oof/fg2_nupf_a2_334_oof.npy`(334 の**最終予測 1列だけ**)。

### 2-2. UPF は「決定論的」ではない — held fold 除外が必要

同梱コード [upf_torch_deploy.py](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/upf_fg2_deploy/upf_torch_deploy.py)
を読むと、UPF は **4ファミリの構造ハイブリッド PF アンサンブル**
(`struct_hybrid_revert` 系、16〜32 seed × 120〜300 粒子)で、
**train 井由来の formation structural cloud(KDTree)** を参照する。

TECHNICAL_SPEC は「UPF9 は決定論的」と書くが、
[HANDOFF_20260729](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/results/HANDOFF_20260729_CV610_STRICT_GEO5_REBUILD.md)
はそれを自ら訂正している:

```
build_upf10_strict_geo5_20260729.py:
  For outer fold k, the complete fold is removed before constructing the
  formation structural cloud.  held_donor_overlap = 0

outer0 と旧 cached UPF の比較:
  all 3,783,989 rows changed in at least one dimension
  10-feature RMS difference:    2.0095
  mode_range RMS difference:    3.8050 ft
  top2_gap  RMS difference:     3.7831 ft
  maximum absolute difference: 38.5069
```

→ ★**旧 cached UPF は held fold を donor に含んでいた**。全行が変化し、最大差 38.5ft。

### 2-2b. ★★★決着 — canonical 334(7.071852)は **cached 版**で作られている

**本パッケージに両方のビルダが同梱されていた**ので、コードだけで確定できた。

| ビルダ | 出力先 | 中身 |
|---|---|---|
| [build_nested_upf10_geo5.py](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/cv/build_nested_upf10_geo5.py)(07-26, 106行) | `OOF/upf10_nested_geo5_20260726/` | **PF を回さない純 numpy スクリプト**(torch を import すらしない) |
| [build_upf10_strict_geo5_20260729.py](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/cv/build_upf10_strict_geo5_20260729.py)(07-29, 277行) | `OOF/cv609_strict_geo5_rebuild_20260729/upf10_outer_excluded/` | outer ごとに cloud を作り直して **PF を全再実行** |

**証拠の連鎖**:

1. [results/canonical_folds/fold_{k}_SUMMARY.json](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/results/canonical_folds/) の
   `upf_source` = `/root/rogii/OOF/upf10_nested_geo5_20260726/upf10_sidecar_outer{k}.npy`
2. その出力先は `build_nested_upf10_geo5.py` の `OUT` と一致
3. その中身:
   ```python
   old  = pd.read_parquet(OLD_UPF, columns=names)   # upf_level_cached_gap6_features.parquet
   base = old[names].to_numpy(np.float32, copy=True)
   ...
   block[:, comp_j] = block[:, upf_level_j] - well_level[codes]   # ← 10列目だけ作り直す
   ```
   METADATA にも自ら書いている: `"deterministic_columns_reused": [COMPARATOR 以外の9列]`
4. `OLD_UPF` のパスは `cv/artifacts/public_train19_lgb5fold_20260709/...` =
   **geo5 ではなく 07-09 の旧 lgb5fold 由来のキャッシュ**

→ ★**canonical 334 の 9/10 列は、fold 分割が違う 07-09 のキャッシュをそのままコピーしたもの**。
struct cloud には一切触れていない。**7.071852 は strict-safe ではない**。
strict UPF(`upf10_outer_excluded`)を使ったのは **D チェーン(CV 6.101265)だけ**である。

### 2-2c. ★★★これは**ターゲットリークではなかった** — 監査結果

> **詳細は [UPF_LEAK_AUDIT.md](UPF_LEAK_AUDIT.md) に独立文書としてまとめた。**
> 以下は要旨。★このセクションは当初「直接のターゲットリーク」と書いていたが、**その判断は誤りだった**。

**訂正の核心**: cloud を引く関数
[`_struct_local_plane_s`](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/upf_fg2_deploy/pf_torch_motion_prior_exact.py)(:785-808)
は query の時点で自井を弾いている:

```python
ji = ji0[(cloud_well[ji0] != self_well) & np.isfinite(cloud_s[ji0])][:KQ]
```

呼び出しは2箇所だけで両方 `w.well_id` を渡すので、**自井の面が自井の予測に入る経路は無い**。
この除外は cached 版・strict 版・deploy 版すべてに共通する。

[audit_struct_cloud.py](audit_struct_cloud.py) で原実装(SUBW=60 / KQ=60 / 最小二乗平面)を再現し、
cloud から読み出せる TVT ドリフトを測った(評価120井 / cloud 773井):

| donor 集合 | ANCC | EGFDL |
|---|---:|---:|
| 自井を含む(= self 除外が無い場合) | **7.42** | **7.27** |
| 自井のみ除外 = **cached / deploy** | 31.53 | 34.29 |
| 自fold全体を除外 = **strict** | 31.74 | 31.58 |
| persistence 参照 | 15.39 | 15.39 |

→ ★**cached と strict の差は ANCC −0.21ft / EGFDL +2.71ft(cached の方が悪い)= 符号すら不安定**。
**cached が答えに近いという事実は観測されない**。自井除外(両方に入っている)だけが load-bearing で、
それを外すと 7.4ft まで落ちる(最近傍点が自井である割合は **99.2%**)。

handoff の「全 3,783,989行が変化 / 最大差 38.5ft」は**リークの大きさではなく PF の感度**。
KQ=60 の近傍を占める donor 井は**中央値 5本**しかないので、fold を1つ外すと平面の支持が入れ替わり
軌道が発散的に分岐する([[warp-training-is-chaotic-1e-7-grows-to-percent]] と同型)。

**傍証**: D チェーンを strict 化したコストは **6.093588 → 6.101265(+0.0077)** しかない。
リークがあったならこの程度では済まない。

なお、疑いの根拠になった事実自体は正しい(監査 §1):
`[ANCC..BUDA]` は **train にしか無い列**(test は `MD X Y Z GR TVT_input` のみ)で、
`TVT = EGFDL − Z + C` を **train 772井**で再検算すると残差 sd は max **0.008849 ft**
(= 0.01ft 量子化ノイズ)、C は 87種の共通データム。**EGFDL は target そのもの**である。
それでもリークにならないのは、自井除外があるからに尽きる。

struct cloud の材料を確認した:

```
_init_struct_cloud / build_strict_cloud はどちらも
  train/{wid}__horizontal_well.csv の [X, Y, ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA] を読む
```

**この地層面6列は train にしか無い**(実測):

```
train/*__horizontal_well.csv : MD X Y Z ANCC ASTNU ASTNL EGFDU EGFDL BUDA TVT GR TVT_input
test /*__horizontal_well.csv : MD X Y Z                                    GR TVT_input
```

そして我々の [[exp116-tvt-egfdl-z-identity]] の恒等式を train 6井で再検算した:

```
TVT − (EGFDL − Z) の残差 sd = 0.0061〜0.0071 ft   (= 0.01ft 量子化ノイズそのもの)
C = 11683.409 / 12184.119 / 10855.329 …           (井ではなくフィールド共通のデータム定数)
```

→ ★★**`EGFDL` は target そのもの**(`TVT = EGFDL − Z + C`、C はフィールド定数)。
struct cloud は「**val 井の EGFDL 面を (X,Y) 引きできる辞書**」であり、
**held fold を除外しない cloud は PF に答えを直接引かせる**。
[[exp112-typewell-group-is-compact-field]] のとおり typewell group は地理的に密集しているので、
自井が donor に入れば最近傍は自分自身になる。

これで 07-29 handoff の実測(**全 3,783,989行が変化 / 10特徴 RMS差 2.0095 /
`mode_range` 3.8050ft / `top2_gap` 3.7831ft / 最大差 38.5069ft**)の大きさが説明できる。
**これはリークの実測値である**。

### 2-2d. 本 exp への帰結(監査後に書き直したもの)

1. ★**cached sidecar をリークとして却下しない**。前版の「絶対に使わない」は撤回する。
2. ★**我々が自前で作る場合は own-fold-out 以上**にする。理由は**リークではなく、
   チームの標準プロトコル(geo5 nested)に揃えて他アームと比較可能にするため**。
   監査 §3 より、この選択でスコアが不利になることは無い。
3. ★**`upf_level_vs_full249_base`(10列目)だけは別問題**。学習済みモデルの予測を使うので
   本物の nested が要る。yiyu も outer5×inner4 で作っており、ここは cached ではない。
4. ★**cached ≒ deploy 条件、strict は deploy より厳しい**(監査 §5-3)。
   test 井は 773 train 井すべてを donor にでき、しかも geo5 の group は typewell GR-hash なので
   **strict は「test なら使えたはずの近接井」を落としている**。
   「cached = 甘い / strict = 正しい」という単純な図式ではない。
5. 確認事項 #4 の目的が変わった: リーク判定ではなく、
   **同じものを再現するためにどちらのディレクトリの sidecar かを知りたい**という実務的な問いになる。

### 2-3. 調達の2ルート

| | ルートA | **ルートB(★実測の結果こちらを推奨)** |
|---|---|---|
| 内容 | チームメイトに **outer別 sidecar 配列**を要求 | 同梱 `code/upf_fg2_deploy/` をそのまま実行 |
| 必要データ量 | UPF10 のみ 5 outer で **757MB**(float16 なら 379MB)。17列版なら 1.29GB | 0 |
| 前提 | 行順が我々と一致すること → §3-1 で実測済(一致) | ★**動作確認済**(§2-3b′。コード修正ゼロ) |
| コスト | 転送のみ。ただし**相手の作業を待つ** | ★**own-fold-out 91分 / strict 7.6時間**(実測外挿) |
| 精度 | yiyu と bit 一致 | 同一コード・同一データなので実質同一(cloud も自前構築で2秒) |

★**当初はルートA を推奨としたが、実測でルートB が現実的だと分かったので推奨を入れ替える**。
待ち時間ゼロで、しかも我々の fold 定義で好きな厳格度で作れる。
ルートA は「yiyu と bit 一致を確認したい場合」の照合用に格下げする。

### 2-3b. ★コストの訂正 — 「test 推論が exp287 と同程度」との整合

ユーザ指摘(2026-07-31)「**test 200井の推論時間は exp287 とそんなに変わらなかった**」は正しく、
当初の「数十時間」は測定に基づかない上振れ見積もりだった。**per-well の単価は同じで、
効くのは井数と outer 本数の掛け算だけ**である。

[upf_torch_deploy.py](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/upf_fg2_deploy/upf_torch_deploy.py)
の実行構造:

```
pf_by_scale_for_wells(packs, n_seeds, n_particles, chunk=32)   ← 32井ずつ torch でバッチ
FAMILIES = 4本  (16,120) (32,300) (16,120) (16,120)            ← seeds × particles
```

| | 井数 | cloud/outer | 4ファミリ込みの well-pass | test 比 |
|---|---:|---:|---:|---:|
| **test 推論(チームメイトが測ったもの)** | 200 | 1 | 800 | **1.0×** |
| **CV: own-fold-out 1本**(§2-3c) | 773 | 1 | 3,092 | **3.9×** |
| **CV: strict nested 5 outer**(yiyu 準拠) | 773 | 5 | 15,460 | **19.3×** |

### 2-3b′. ★★実測完了 — ローカルで**そのまま動き、CPU で 7.07 秒/井**

[bench_upf.py](bench_upf.py) で同梱コードを import して train 32井に 4ファミリを回した
(`EXP/exp008/.venv`、M5、`--device` 未指定 = `DEV="cpu"`)。**コード修正はゼロ**、
環境変数 `ROGII_ROOT=input/` を渡すだけで動いた
(`cv_runner._find_root` が `train/` と `test/` を持つディレクトリを探す仕様のため)。

```
[import] ok  1.7s  DEV=cpu  SUBW=60 KQ=60
[store] wells=773  2.0s
[cloud] formations=6 points=277800 1.8s          ← struct cloud の構築は 2秒
[bench] wells=128 rows=837235                    ← 128井(既定 threads=16, chunk=32)
[fam] struct_hybrid_revert                                pack=1.3s pf=154.2s (1.21 s/井)
[fam] struct_hybrid_softobs055_revert                     pack=1.3s pf=331.1s (2.60 s/井) ← 32seed×300粒子
[fam] struct_hybrid_softobs060_rate075_revert             pack=1.3s pf=156.2s (1.23 s/井)
[fam] struct_hybrid_softobs060_rate075_starttight_revert  pack=1.3s pf=156.9s (1.24 s/井)
```

**4ファミリ合計 6.28 秒/井**(128井, 既定設定)。32井のときの 7.07 より下がったのは §2-3b‴ の padding 効果。
外挿:

| | 井数 × cloud | CPU 実測外挿 |
|---|---|---:|
| test 200井(チームメイトが測ったもの) | 200 × 1 | **21分** |
| CV: own-fold-out 1本 | 773 × 1 | **81分** |
| CV: strict nested 5 outer | 773 × 5 | **6.7時間** |

★ただし**この数字は CPU 実行のもので、deploy の実体ではない**。→ §2-3b″ で訂正する。
当初の「数十時間」が誤りだった点は変わらない。

**依存も閉じている**: `torch 2.12 / numba 0.65 / catboost 1.2.10 / lightgbm 4.6 / sklearn / scipy / joblib`
はすべて `EXP/exp008/.venv` に既にある(確認済)。追加インストール不要。

⚠ **MPS は使えない**(実測): `DEV="mps"` にすると
`run_chunk` の `torch.tensor(p["z_h"], device=DEV)` で
`Cannot convert a MPS Tensor to float64 dtype` で落ちる。
PF が内部で float64 を使っているため、MPS 化には float32 への書き換えが要り、**数値が変わる**。

### 2-3b″. ★★★上の 24分は **CPU の値** — deploy は CUDA で走る

ユーザ指摘(2026-07-31、2回目)
「**test 200件は提出時に特徴量生成する必要がある。private test は事前生成できない。
それでも推論時間が exp287 と大差ない。24分もかかるのはおかしい**」は正しい。
**私の測定は CPU で、提出カーネルは GPU で走る**。

```python
# pf_torch_motion_prior_exact.py:34-38
DEV = ("cuda"
       if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0)
       else "cpu")
```

我々自身の前例が同じ形状で測っている — [exp180](../exp180/README.md):
**同じ 773坑道の PF 推論が CPU 2.5時間 → Kaggle T4 GPU 4分 = 37.6x**。
これを当てはめると:

| | CPU(M5, 実測) | GPU(T4, exp180 の 37.6x を適用した推定) |
|---|---:|---:|
| test 200井(提出カーネル) | 24分 | **≈ 40秒** |
| CV 773井 × 1 pass | 91分 | **≈ 2.5分** |
| CV 773井 × 5 outer(strict) | 7.6時間 | **≈ 12分** |

→ ★**「exp287 と大差ない」は GPU で走っているから**。特徴量生成が提出時に必要という前提と
何も矛盾しない。**そして CV 側の 5 outer 完全版すら Kaggle GPU なら十数分で終わる**。

★★**罠**: `>= (7, 0)` の判定があるので、**P100(capability 6.0)を引くと CPU にフォールバック**して
24分に戻る。T4(7.5)/ L4(8.9)なら CUDA。提出 NB では accelerator を T4/L4 に固定し、
`print(motion.DEV)` で実際に `cuda` になっていることを必ず確認する。

### 2-3b‴. ローカル CPU 値自体も悲観的だった(chunk / 並列の効果)

`pf_by_scale_for_wells` は井を長さ順にソートしてから chunk するので、
**井数が少ないと Lmax パディングの無駄が大きい**。128井で測り直すと:

| 設定 | family1 の s/井 |
|---|---:|
| 32井, chunk=32(最初のベンチ) | 1.39 |
| 128井, chunk=32, threads=4 | **0.653** |
| 128井, chunk=128, threads=4 | **0.562** |
| 128井, chunk=128, threads=10 | 0.660 |

→ 773井を一気に流せば**最初のベンチの約半分の単価**になる。
また **torch のスレッドは 4(= M5 のスーパーコア数)が最速**で、既定の 16 はむしろ遅い。

**4ファミリ全部で測り直した確定値**(128井):

| 設定 | fam1 | fam2(32seed×300) | fam3 | fam4 | 合計 s/井 | 773×5 outer |
|---|---:|---:|---:|---:|---:|---:|
| 既定(threads=16, chunk=32) | 1.21 | 2.60 | 1.23 | 1.24 | **6.28** | 6.7h |
| **threads=4, chunk=128** | **0.57** | 2.72 | **0.56** | **0.56** | **4.41** | **4.7h** |

★**小さい3ファミリだけが 2.1〜2.2x 速くなり、大きい fam2 は逆にわずかに遅い**
(9600粒子で既に飽和しているため)。**ファミリごとにスレッド数を変える**のが最適で、
`fam1/3/4 は threads=4 / fam2 は既定` なら 4.29 s/井 = **773×5 で 4.6時間**。
ローカル完結ルートを採るならこの設定を使う。

### 2-3c. ★5× を 1× に落とすレバー(コストの主因は outer 本数)

| 版 | cloud の作り方 | train行の nested 性 | コスト |
|---|---|---|---:|
| **strict**(yiyu 準拠) | outer k ごとに fold k 全体を donor から除外 | ✅ 完全 | 19.3× |
| **own-fold-out**(妥協案) | 各井 w の cloud から **w 自身の fold だけ**除外 → **配列は1本** | ⚠ outer k の train行は fold k を donor に含みうる | **3.9×** |
| cached(yiyu 旧版) | 除外なし | ❌ | 3.9× |

★**own-fold-out は「cached の亜種」ではなく、cached と strict の中間**である。
cached は**何も除外していなかった**ため strict 化で全 3,783,989行が変化した(§2-2)。
own-fold-out は少なくとも val 側のリークを断つので、**まず own-fold-out で測り、
効果が出たときだけ strict を回す**のが費用対効果が良い。
※ただし判定に採用するのは strict の値。own-fold-out はスクリーニング用と明記する。

### 2-3d. 実装上の注意(ルートB を採る場合)

- **device**: `pf_torch_motion_prior_exact.py:34-38` は `cuda`(capability≥7.0)か **`cpu`** の二択で、
  **MPS 分岐が無い**。Mac では CPU に落ちるので、CLAUDE.md の方針どおり
  `DEV = "mps"` への1行パッチが必要。★ただし device を変えると浮動小数の並びが変わり
  **yiyu と bit 一致しなくなる**([[pf-gpu-cpu-not-equivalent-as-features]] と同じ罠)。
- **struct cloud は自前で作れる**: `_init_struct_cloud` は
  `train/{wid}__horizontal_well.csv` の `FORMATION_COLS = [ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA]` を読むだけ。
  **我々の [input/train/](../../input/train/) の列と完全一致することを確認済**(773ファイル)。
  同梱の `upf_struct_cloud.npz`(prepack)は**非同梱**だが、オンライン再構築の経路が生きている。
- `upf_level_vs_pf_ancc` は `pf_ancc_d` を、`upf_level_vs_full249_base` は base_pred を要求する。
  **両方とも我々が既に持っている**(`pf_ancc_d` は v5na の既存列、base は exp270 full249_geo)。

### 2-4. ★UPF10 の構造 — 9列は「井ごとの定数」

[upf_torch_deploy.py](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/upf_fg2_deploy/upf_torch_deploy.py)
の `build_upf_sidecar` を読むと:

```python
result["upf_path_d"] = (priors @ source)      # ← 行ごとに違う値(4ファミリの事前重み付き平均経路)
for _well, group in frame.groupby(...):
    ...
    result.iloc[pos, 1:] = values[None, :]    # ← 残り9列は井ごとの定数を全行にブロードキャスト
```

→ **UPF10 = 「per-row の経路 1列」+「per-well 定数 9列」**。
9列の中身は level(1) / level 差分(2) / **PF 事後分布のモード統計 6列**
(`mode_std`, `mode_range`, `entropy`, `top_prob`, `top2_gap_ft`, `neartie_10_25`)。

これは §8 の予測に効く。**井単位の confidence 記述**であり、
[[exp285-arm-gain-transfer-decays-by-exposure-layer]] の
「confidence 列は木が16倍使うのに RMSE は動かない(L2 は分散を当てない)」に該当しうる。
一方 `upf_path_d` は行ごとの独立経路なので、こちらが本体。
→ **`upf10` variant を `upf_path`(1列)と `upf_stats`(9列)に割って測る価値がある**(§4-2 に追加)。

**ルートA を主とし、返答が得られない場合にルートB へ落とす**。
ルートB を選ぶ場合でも、まず **UPF9 の1 outer だけ**を作って
[frozen OOF](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/frozen_oof/fg2_nupf_a2_334_oof.npy)
と整合するかを見るのが最短。

### 2-5. path 4列は**ルート不要**(今すぐ作れる)

`path_{full249,warp,hmm,stride}_d` は我々の既存アームで代替できる。
ただし §1 のとおり v5na には既に `*_sg_prop_d` として入っているので、
**これは「新規列」ではなく「sg pass 前の生 path を足す」という差分**にしかならない。
→ 対照群として測る意味はあるが、ここに利得は期待しない(§8 P1)。

---

## 3. 行順・fold の整合(★実行前に検算済み)

### 3-1. frozen OOF は我々の canonical 行順とそのまま整合する

```
np.load(frozen_oof/fg2_nupf_a2_334_oof.npy)  vs  EXP/exp280/artifacts/y.npy
→ RMSE = 7.0718517      (yiyu 申告 7.071852 と完全一致)
→ shape (3,783,989,) float32 / NaN 0
```

**申告値が我々の y に対して再現した** = 行順・行数・drift 空間の定義が完全に一致している。
したがって向こうの sidecar は**並べ替え無しで我々の行に貼れる**。

### 3-2. fold map も完全一致

```
EXP/exp276/foldmap_geo.json (fold_of, 773井)
  vs  wody_wody/geo_kmeans_5fold.csv (SHA256 ac4351ce…64da)
→ exact fold match: 773 / 773   (井集合も fold 番号も同一)
```

→ **yiyu の `*_sidecar_outer{k}.npy` は我々の fold `k` にそのまま対応する**。
このゲートが通っているので、outer 別 sidecar の貼り付けにおける fold 取り違えは起きない。

---

## 4. 実験設計(exp288 と同型のハーネス)

### 4-1. 学習

[exp276/train_modelb.py](../exp276/train_modelb.py) を **1バイトも変えずに** import し、
`build_matrix`(L458)を wrapper で包んで列を追加する
([exp288/train_cons.py](../exp288/train_cons.py) / [exp286/train_nosdf.py](../exp286/train_nosdf.py) と同型)。

- fold = [exp276/foldmap_geo.json](../exp276/foldmap_geo.json)、`n_splits=5`
- seed 既定 42、LGB ハイパラ既定(exp276 のまま)
- 実行: `EXP/exp008/.venv/bin/python`、`--n-jobs 6`

### 4-2. variant(要因計画 — 加算性を検定できる形にする)

| tag | 列数 | 追加する列 | 答える問い |
|---|---:|---|---|
| `none` | 411 | — | ★**再現ゲート**。geo_v5na の OOF と `max|Δ|=0` |
| `path7` | 418 | 生 path 4 + 差分 3 | ★**対照**。既存 `*_sg_prop_d` の再表現に過ぎないか |
| `upf_path` | 412 | **`upf_path_d` 1列のみ**(per-row) | ★§2-4。**本体は経路か** |
| `upf_stats` | 420 | 残り 9列(per-well 定数) | ★§2-4。**井単位 confidence は動かすか** |
| **`upf10`** | **421** | **nested UPF 10** | ★★**本命**。`upf_path + upf_stats` と加算的か |
| `full17` | 428 | 上記 17列すべて | 加算的か / 交互作用があるか |

`full17 = path7 + upf10`、`upf10 = upf_path + upf_stats` の二重の分解になっており、
**加算性を2階層で検定できる**(exp288 の `full = msign + msr` と同じ設計をもう1段深くしたもの)。
★この分解を入れた理由は §2-4 — UPF10 の 9列は井ごとの定数なので、
[[exp285-arm-gain-transfer-decays-by-exposure-layer]] の「confidence 列は使われるが RMSE を動かさない」
に該当する可能性があり、**経路 1列と混ぜたまま測ると帰属を誤る**([[exp283-attribute-by-control-not-gain]])。

解釈 B を検証する場合は `--variant b17`(予測 3列 + UPF10 + path4)を追加する。

### 4-3. seed(★exp288 からの改善点)

[[exp282-redundancy-pruning-is-pure-noise]] の **σ_run = 0.0188 / MDE = 0.0132**。
exp288 は seed 1本で回したため、`msr +0.024` のような小さい Δ の解釈が弱かった。
本 exp は **本命 `upf10` と基準 `none` を seed 42/43/44 の3本**で回す
(`path7` / `full17` は seed 42 のみ)。
→ 主効果の標準誤差が √3 で縮み、|Δ| ≈ 0.02 でも判定できる。

コスト概算: 1 run ≈ 30分(exp288 実績)× (3 + 3 + 1 + 1) = **8 run ≈ 4時間**。

---

## 5. 検証ゲート(実行時に機械的に落とす)

1. **再現ゲート**: `--variant none` で geo_v5na の OOF と `max|Δ| = 0`
   (= wrapper が既存経路を汚していない)。
2. **重複検定**: 生 path 4列と既存 `sg_prop_d` / `warp_sg_prop_d` / `hmm_sg_prop_d` / `sdf_sg_prop_d`
   の `max|Δ|` を**数値で出して記録**する。完全同一なら足さない
   ([[exp282]] の dup 効果 = 双子は軸の当選確率を 0.60→0.84 に上げるため、
   意図しない重複は交絡になる)。
3. ★★**リーク検定(本 exp 最大のリスク)**:
   - UPF sidecar が **strict 版**(held fold を structural cloud の donor から除外)であることを
     提供元 metadata の `held_donor_overlap = 0` で確認する。
   - 我々側でも独立に検定する: **outer k の sidecar が fold k の井の情報を含まないこと**を、
     「outer k と outer j の sidecar が fold k∪j 以外の井で一致するか」で間接確認する
     (strict なら outer 間で差が出るのは除外井周辺に限られるはず)。
   - 追加列と target の `|ρ| < 0.8`(経路の集約なので当然だが機械的に確認)。
4. **行順ゲート**: 行数 3,783,989 の一致 + `sg_base_d ≈ public_lgb_base_d`(exp276 の既存ゲート)。
5. **列数ゲート**: `--expect-cols` で 411/418/421/428 を強制。
6. **fold ゲート**: §3-2 の 773/773 一致を毎回 assert する。

---

## 6. ★早期停止の交絡を最初から潰す([[exp288]] の教訓)

exp288 では `msign` が **fold0/1/2 で改善(−0.061/−0.034/−0.026)しているのに
fold3/4 が全部食い(+0.129/+0.104)**、しかも **fold3 の `best_iteration` が 1261 → 385 に崩壊**していた。
[[warp-early-stopping-kills-hard-folds]] と同型で、
「特徴に情報が無い」のか「early stopping 事故」なのかが**事後には切り分けられなかった**。

本 exp は最初から:

1. **fold別 Δ と `best_iteration` を必ず併記**して出力する(memory
   [[exp288-foreign-gain-share-does-not-predict-transplant-value]] の作法)。
2. ★**固定 iteration での再測を計画に含める**。`none` の fold別 `best_iteration` に
   全 variant を固定した `--fixed-iter` モードで `upf10` を再測する。
   これで early stopping を交絡から外した「純粋な情報効果」が出る。
3. gain で帰属しない([[exp283-attribute-by-control-not-gain]])。
   追加列の gain シェアは**報告するが判定には使わない**。判定は対照実験の Δ のみ。

---

## 7. 出力する指標

- pooled RMSE(773井フル。[[CLAUDE.md 鉄則]]どおり部分集合では判定しない)
- **level / swing 分解**([[exp282-rmse-hides-level-swing-cancellation]]。
  RMSE が動かなくても level と swing が相殺している可能性があるため終点を RMSE だけにしない)
- fold別 RMSE / `best_iteration`
- 井単位 paired bootstrap 2000回で Δ の 95%区間と P(改善)
- 井バケット別(good ≤6 / medium 6-10 / hard >10)の Δ
  — yiyu の 334 は **hard 井で −3.44 / good 井で −0.002** という強い偏りを持つので、
  同じ形が出るかを見る
- 残差相関(SDF / WARP / HMM との)— 脱相関が増えたか減ったか
- **P7: exp287 の4アームブレンドへ差し替えたときの CV**
  (単体の Δ が何%ブレンドへ転移するか。exp288 では劣化が 89% 転移した)

---

## 8. 事前登録した予測(★実行前に書く。実行後も書き換えない)

- **P1**: `path7` の効果は **|Δ| < 0.02**(測定限界近傍)。
  根拠: v5na は既に同じ4経路を `*_sg_prop_d` として持っており、
  生 path はその sg pass 前版に過ぎない。[[exp288]] で `cons_*` が動かなかったのと同型。
- **P2**: ★`upf10` は **−0.02 〜 −0.10 の改善**が出る。
  根拠: UPF は我々の 411列に等価物が**本当に無い**唯一の族で、
  しかも構造クラウド + 4ファミリ PF という**独立の観測経路**を持つ。
  [[material-arm-choose-by-correlation-not-standalone]] の意味で新しい材料。
  ただし [[exp285-arm-gain-transfer-decays-by-exposure-layer]] のとおり
  411列スタックへの露出は薄まるので、**アーム単体相当の大きさ(yiyu の A2 で −0.83)は出ない**。
- **P2b**(§2-4 を読んだ後に追記、実行前): ★**効果の大半は `upf_path_d` 1列**が持ち、
  `upf_stats` 9列の寄与は **|Δ| < 0.02**。
  根拠: 9列は井ごとの定数(PF 事後のモード統計 = confidence 記述)で、
  [[exp285]] の「confidence 列は木が16倍使うのに RMSE は動かない(L2 は分散を当てない)」に該当する。
  さらに `upf_level_vs_pf_ancc` の相手 `pf_ancc_d` は v5na の既存列なので、
  差分列の情報は部分的に既出。
  → `upf10 ≈ upf_path`(加算性が破れて `upf_stats` 側がほぼゼロ)を予測する。
- **P3**: `full17 ≈ path7 + upf10`(加算的)。交互作用は無い。
- **P4**: ★**gain は大きく出るが RMSE はそれに見合わない**。
  yiyu の 334 では `cons_all_median` が gain 47.2%、`upf_path_d` が 3.5%。
  [[exp288]] は gain 5.30%(415列中5位)の列が **+0.028 悪化**させた実例。
  → 追加列が gain 上位 10 に入っても、それを採否の根拠にしない。
- **P5**: ★**ブレンドへの転移率は 50% 未満**。
  [[blend-gains-come-from-decorrelation-not-arm-polish]](91% vs 3.3%)より、
  ModelB を磨く方向は blend に届きにくい。
  さらに UPF は PF 族なので **SDF/HMM との残差相関はむしろ上がる**可能性がある。
- **P6**: ★**public LB への転移率は 30% 未満**。
  [[exp287-modelb-as-arm-not-final-product]] が 42% の正転移を出したのは
  「ModelB を1アーム化する」という**配置の軸**であり、本 exp の「ModelB を磨く」軸とは別種。
  [[exp283-m2-is-strongest-untapped-arm]] は −100%(符号反転)、
  [[exp280]] / [[exp285]] は 0% だった。
- **P7**(❌ 取り下げた旧版): 「チームメイトの UPF が cached 由来なら CV 改善はリークで説明できる」。
  → [UPF_LEAK_AUDIT.md](UPF_LEAK_AUDIT.md) §3 で否定された。**この予測は撤回する**。
- **P7′**(差し替え、監査後・実行前に登録): ★**cached / strict のどちらで作っても、
  UPF10 の ModelB への寄与は同じ符号・同じオーダーになる**。両方作れる場合、差は **|Δ| < 0.02**。
  根拠: 監査 §3(cloud の情報量が両者で変わらない)+ D チェーンの strict 化コストが
  **6.093588 → 6.101265 = +0.0077** しか無かったこと。

---

## 9. ★チームメイトへの確認事項(先に投げる)

1. **17列の正確な列名リスト**(§1 の解釈 A / B のどちらか、あるいは第3の集合か)。
2. **ベースにした ModelB は何か** — 我々の geo_v5na 411列と同一か、
   別の ModelB(v6arm 431列 等)か。**改善前後の CV 実数値**。
3. **改善幅の内訳** — fold別 Δ と `best_iteration`(§6 の交絡切り分けに必須)。
4. ★★**UPF sidecar の出所はどのディレクトリか**(§2-2b で問いが具体化した)。
   - `OOF/upf10_nested_geo5_20260726/` → **cached 版**。9/10列が 07-09 の旧 lgb5fold キャッシュのコピーで、
     struct cloud に held fold の `EGFDL`(= target 面)が入っている。**この場合 CV 改善はリーク**。
   - `OOF/cv609_strict_geo5_rebuild_20260729/upf10_outer_excluded/` → **strict 版**
     (`held_donor_overlap = 0` の METADATA 付き)。**こちらなら本物**。
   → canonical 334 の 7.071852 は**前者**である(§2-2b で確定済)ことを伝えた上で聞く。
5. **LB の改善は ModelB 単体提出での値か、ブレンド後の値か**。
   単体なら 5.939 からの差、ブレンド後なら 5.822 からの差。**基準が違うと意味が全く変わる**。
6. **sidecar 配列の共有可否**(outer 別 `.npy`、float16 可)。§2-3 ルートA。

---

## 10. 成果物

```
EXP/exp289/
├── README.md                  … 本ファイル(実行後に §0 結論を追記)
├── build_upf_features.py      … sidecar の読み込み + 重複検定 + リーク検定
├── train_upf.py               … --variant {none,path7,upf10,full17} / --seed / --fixed-iter
├── evaluate.py                … pooled/level/swing/fold別/bootstrap/バケット/残差相関
├── blend_transfer.py          … P7(exp287 4アームブレンドへの転移)
├── plot_results.py            … 結果図(japanize-matplotlib の ipaexg 直 addfont。
│                                 [[env-japanize-matplotlib-broken-py312]])
├── exp289_upf_transplant.png
├── artifacts/                 … results.json / oof_*.npy
└── logs/
```

## 11. 実行手順(sidecar 入手後)

★**構成(2026-07-31 ユーザ指示: 「kaggle 上でやる。とりあえず特徴量だけ生成して学習はローカル」)**:

```
Kaggle GPU  … 重い PF(4ファミリ × 5 outer × 773井)だけ。出力は 生 path (4, 3783989) × 5
ローカル    … その path から UPF10 の 10列を組み立てて ModelB を学習
```

**なぜこの分割か**: 10列のうち **8列は path だけで作れる**。ローカル資産が要るのは
`upf_level_vs_full249_base`(= 井平均 base_pred を引く)と `upf_level_vs_pf_ancc`
(= 井平均 `pf_ancc_d` を引く)の**2列だけ**で、どちらも井ごとの平均を引く算術にすぎない。
→ 我々の full249(exp270 geo OOF)と v5na の既存列 `pf_ancc_d` を Kaggle に持ち込む必要が無い。
転送量も 303MB で済む。

### 手順A — Kaggle(特徴量生成)

1. [kaggle/upload/](kaggle/upload/) を Kaggle Dataset として上げる(名前は `rogii-upf-code-geo5`)。
   中身 = yiyu パッケージの `code/upf_fg2_deploy/` 一式 + `geo_kmeans_5fold.csv`(300KB)。
2. [kaggle/build_upf_paths_kaggle.ipynb](kaggle/build_upf_paths_kaggle.ipynb) を新規 Notebook に読み込む。
3. アタッチ: コンペデータ + 上記データセットの2つ。**Accelerator = GPU T4 x2 または L4**
   (★P100 は capability 6.0 で CPU に落ちるため不可。セル3の `REQUIRE_CUDA` が検出して止める)。
4. Run All(GPU で 12〜20分)。出力 `/kaggle/working/upf_family_paths_outer{0..4}.npy`(各 60.5MB)+ `META.json`。
5. ダウンロードして `EXP/exp289/artifacts/upf_paths/` に置く。

★NB の中核(strict cloud 構築 + 4ファミリ実行 + `held_donor_overlap=0` の assert)は
**ローカルで 8井を通して動作確認済**(donors=619 / held=154 / overlap=0 / 出力 shape・有限性 OK)。

### 手順B — ローカル(組み立て + 学習)

```bash
VENV=EXP/exp008/.venv/bin/python

$VENV EXP/exp289/build_upf_features.py            # Kaggle 出力の検査 + outer 間差分の確認

$VENV EXP/exp289/train_upf.py --variant none      # 再現ゲート(max|Δ|=0)
$VENV EXP/exp289/train_upf.py --variant upf10    --seed 42
$VENV EXP/exp289/train_upf.py --variant upf10    --seed 43
$VENV EXP/exp289/train_upf.py --variant upf10    --seed 44
$VENV EXP/exp289/train_upf.py --variant upf_path --seed 42
$VENV EXP/exp289/train_upf.py --variant upf_stats --seed 42
$VENV EXP/exp289/train_upf.py --variant path7    --seed 42
$VENV EXP/exp289/train_upf.py --variant full17   --seed 42
$VENV EXP/exp289/train_upf.py --variant upf10    --seed 42 --fixed-iter   # §6-2
$VENV EXP/exp289/evaluate.py
$VENV EXP/exp289/blend_transfer.py
$VENV EXP/exp289/plot_results.py
```

**所要**:

★**UPF 構築は Kaggle GPU で回す**(CLAUDE.md「重い処理は Kaggle」方針そのまま)。
strict 5 outer でも十数分なので、**own-fold-out で妥協せず最初から strict を作る**。

| 工程 | 場所 | 所要 |
|---|---|---|
| ~~step 0 ベンチ~~ | ローカル | ✅ **実施済**(§2-3b′〜b‴) |
| UPF 構築 strict 5 outer | **Kaggle T4/L4** | **≈12分**(GPU 推定) |
| sidecar ダウンロード | — | 757MB(float16 なら 379MB) |
| 学習 10 run × ~30分 | ローカル `EXP/exp008` venv | **~5時間** |

**合計 ≈ 5.5時間**。
ローカル CPU だけで完結させる道もある: **strict 4.6時間**(§2-3b‴ のファミリ別スレッド設定)
**+ 学習 5時間 = 一晩**。

⚠ Kaggle NB では accelerator を **T4 x2 / L4** に固定し、
`print(pf_torch_motion_prior_exact.DEV)` が `cuda` であることを確認してから本実行する(§2-3b″の罠)。
