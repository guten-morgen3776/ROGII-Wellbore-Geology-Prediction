# exp296 / exp297 deploy — C354 の Kaggle 推論可能性

> ユーザ依頼: **「exp296, exp297 について提出用の ipynb ファイルを作成してください」**

## ★★結論(2026-08-04 最終・§0 で訂正)

**C354 の推論に必要な資産は 69ファイル全て手元にある。ルートA(我々の NB で完結)が可能。**
当初「重みが1つも無い」と判断したのは **CV610 パッケージ(109MB)だけを見ていた誤り**で、
実際は **`ROGII_CV609_D_REPRO_PACKAGE_20260729`(1.1GB)の `deployment/assets/` に全部入っていた**。
詳細は §0。§2〜§4(ブロッカー分析・ルートB のラダー)は**その誤った前提の下での記録**として残す
(ルートB の実測値自体は有効で、依頼の選択肢としては今も使える)。

---

## 0. ★★訂正 — 重みは手元にあった(`ROGII_CV609_D_REPRO_PACKAGE_20260729`)

`yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets/` に4つのデータセットが同梱されている:

| ディレクトリ | サイズ | 中身 |
|---|---:|---|
| `rogii-cv609-d-geo5-deploy-assets-v001` | 47MB | ★**C354 の5モデル** `fg2_nupf_a2_m2_models/model_fold{0..4}.txt` + `fg2_nupf_a2_m2_deploy.py` + `m2_arm.py` |
| `rogii-fg2-nupf-geo5-deploy-assets-v001` | 177MB | FG2 `marker_models/` `surface_models/` + `fg2_nupf_models/` + UPF `upf_struct_cloud.npz` |
| `rogii-full249-a2-geo5-deploy-assets-v001` | 132MB | `full249_models/` `a2_models/` `imputers/` `folds/` `stride_models/` `stride_surface_index.npz` |
| `rogii-physical5fold-warp-arm-v001` | 9.2MB | `deploy_warp.py` + `warp_raw_bundle.pt` |
| (+ GSN v3.1 / v3.51 各 314MB) | | 我々は自前の CNN-SDF があるので不要 |

★**必要 69 ファイルの存在チェック = 欠落 0**(検証: `verify_c354_assets.py`)。

### ただし **old(quarantined)版**である

| 版 | C354 単体 CV | sha256(fold0) | 重み |
|---|---:|---|---|
| **old**(CV609 パッケージ) | **6.956308** | `408c569b…` | ✅ **手元にある** |
| strict(CV610、exp296/297 が使用) | 6.971474 | `b968c471…` | ❌ 無い |

差は「UPF10 の構造ドナー雲から outer fold を完全除外したか」(strict の方が厳格 = CV が 0.015 悪い)。
**2版の残差相関 0.990 / RMS 差 0.97ft**。デプロイするモデルと重みフィット用 OOF を揃えるため
**old 版で測り直した**(`artifacts/c354_old_vs_strict.json`):

| 構成 | strict 版 | **old 版(デプロイ実体)** | Δ |
|---|---:|---:|---:|
| exp296 A1 | 6.0731 | **6.0714** | −0.0017 |
| exp297 B1 | 5.9947 | **5.9909** | −0.0038 |

差は [[exp282]] の MDE(0.0132)以下 = **どちらでも結論は変わらない**。
★報告値は strict(楽観の少ない方)、**デプロイは old**、という使い分けで問題ない。
old vs base の bootstrap: A1o **P=1.000** / B1o **P=0.992**。

### 実行時間 — 唯一残る未検証点

同梱の Kaggle 実行ログ `runtime_logs/rogii-cv609-d-geo5-v001.log`(**実際に Kaggle で走らせた実績**):

```
visible test = 3井 / 14,151行 で 全体 464秒
  M2(彼らの m2_arm)      50.5s   (773井でその場フィット = ほぼ固定費)
  STRIDE                 14.2s
  UPF Torch             ~205s   ★device=cpu(GPU なら大幅短縮。[[exp289]] は T4 で 773井×5outer=59分)
  FG2_NUPF_A2_M2        329.8s   (fold0 283.9s = 特徴構築 + 初回ロード / fold1-4 は各 ~11s)
```
→ **本番 test(約200井)へのスケールが最大の不確実性**。特に `fold0 283.9s` の
「固定費 vs 井あたり」の内訳が不明。★我々のエンジン(ModelB/TabM/SDF/M2/WARP/HMM)を
上乗せして 9時間に収まるかは要実測。緩和材料 = **exp296 A1 は full-fit で modelb w=0 / hmm w=0**
なので、その2つの推論を丸ごと省ける。

---

## 1. ブレンド定数は確定済み(NB 側の準備は完了)

`blend296.json` / `blend297.json` の full-fit 値。**丸めずにこのまま使う**。

### exp296 A1(6アーム, 773CV **6.0731**)
```python
BLEND_ARMS  = ("modelb", "warp", "hmm", "sdf_arm", "tabm", "c354")
BLEND_W     = (0.0, 0.060791, 0.0, 0.389643, 0.177177, 0.372389)
BLEND_CUBIC = (1.096272563778439, -0.0051724330006071555, 0.00015201787195582368)
```
★ full-fit では **modelb と hmm がともに w=0**(held-fold 平均でも modelb 0.000 / hmm 0.006)。
→ **exp296 の deploy では ModelB421 と HMM の推論を丸ごと省ける**(A2 = 5アーム 6.0728 と実質同値)。
   ModelB を外すと TabM の 421特徴生成に必要な部分だけ残ればよく、**推論コストが大幅に減る**。

### exp297 B1(7アーム, 773CV **5.9947**)
```python
BLEND_ARMS  = ("modelb441", "warp", "hmm", "sdf_arm", "tabm", "m2", "c354")
BLEND_W     = (0.013599, 0.033982, 0.014496, 0.356085, 0.184273, 0.166745, 0.23082)
BLEND_CUBIC = (1.1061678612916757, -0.0036946502083096506, 0.00012487995270491818)
```

土台エンジンはそれぞれ [exp292/deploy/build_nb.py](../../exp292/deploy/build_nb.py) と
[exp293/deploy/build_nb.py](../../exp293/deploy/build_nb.py) をそのまま使える
([exp295](../../exp295/deploy/) が同じ patch 方式で V5版/F6版の2本を作った前例あり)。
**残りは `arm_c354` を test 行に対して作るブロックだけ**。

---

## 2. ★ブロッカー — C354 は「アーム1本」でなく **yiyu の推論スタックほぼ全部**

yiyu の staged kernel
[`deployment/kernel/rogii-cv610-strict-d-geo5-v002.py`](../../../yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/deployment/kernel/rogii-cv610-strict-d-geo5-v002.py)(1338行)
の該当部:

```python
drift_stride = predict_stride(COMP_DIR, A2_ASSET, ids)
drift_fg2_m2, _ = predict_fg2_nupf_a2_m2_geo5(
    COMP_DIR, A2_ASSET, FG2_ASSET, ids,
    drift_warp, drift_hmm, drift_stride, drift_m2,   # ★上流4アームが要る
    model_asset=D_ASSET,
)
```

C354(354特徴)の内訳ごとに、test 時に何が必要かを追うとこうなる:

| ブロック | 列数 | test 時に必要なもの | 手元に |
|---|---:|---|---|
| full249 | 249 | `A2_ASSET/full249_models/model_fold{k}.txt` + `folds/train_wells_fold{k}.json` + imputer 一式 | ❌ (我々の `rogii-exp276-geo-assets/full249` は **exp276 版で別物**。`models/fold{1..5}.txt` しか無く `a2_features.json`/`folds/` が無い) |
| FG2 | 26 | `FG2_ASSET/marker_models/marker_fold{k}.txt` + `median_tau_fold{k}.npy` + `surface_models/surface_fold{k}.npz` | ❌ (exp289 の `kaggle/upload` には **json とコードだけ**で重みは無い) |
| UPF10 | 10 | UPF torch モデル(`upf_torch_deploy`) | 🟡 コードはある([exp289](../../exp289/), `rogii-upf-code-geo5`)、重みの所在は要確認 |
| A2 | 49 | `drift_warp`(**yiyu の WARP bundle**) / `drift_hmm` / **`drift_stride`**(A2_ASSET) | ❌ **stride アームは我々に存在しない** |
| M2 | 20 | `drift_m2` = `m2_arm.fit(COMP_DIR)` → ★**その場フィット。重み不要** | ✅ コードは `code/d_deploy/m2_arm.py` にある |
| **本体モデル** | — | `D_ASSET/model_fold{0..4}.txt`(**計 21.7MB**) | ❌ **sha256 と `/root/rogii/...` のパスだけ** |

### 必要な Kaggle データセット(yiyu0716 アカウント)

| # | データセット | 用途 | Kaggle 上の状態 |
|---|---|---|---|
| 1 | `rogii-full249-a2-geo5-deploy-assets-v001` | full249 + A2 + stride | 既存と推定(staging 一覧に無い) |
| 2 | `rogii-fg2-nupf-geo5-deploy-assets-v001` | FG2 marker/surface + UPF | 既存と推定(同上) |
| 3 | **`rogii-cv610-strict-d-geo5-assets-v002`** | ★**C354 の5モデル** + `m2_arm.py` | ★**`DEPLOYMENT_STAGING.json` に `LOCAL_STAGED_NOT_UPLOADED`** |
| 4 | **`rogii-warp-geo5-final-v002`** | A2 の `drift_warp`(strict replay) | ★**同上 未アップロード** |

(HMM は我々の exp224 実装と同一なので流用可。GSN は我々の CNN-SDF があるので不要。)

⚠ **1/2 も「staging 一覧に無い = 既存」と推定しているだけ**で、yiyu0716 の private データセットなら
我々のアカウントからは見えない。共有設定が要る。

---

## 3. 取り得る2つのルート

### ルート A — 資産を受け取って我々の NB に C354 を移植
- yiyu に **上記4データセットの共有 + #3/#4 のアップロード**を依頼
- 我々の NB に、yiyu kernel の該当ブロック(stride → FG2/UPF/A2 → C354)を**そのまま移植**
- 利点: 我々の枠・我々のエンジンで完結。exp295 と同じ patch 方式で作れる
- 欠点: 推論時間が大きく増える(full249 5fold + FG2 5fold + UPF + stride + 彼らの WARP)。
  **9時間制限に収まるかは未検証**。移植の e2e 検証も資産到着まで不可
  ([[exp292]] の教訓「NB は必ず e2e 実行する」= 静的チェックだけでは 2件の致命バグを逃した)

### ルート B — ★**yiyu の既存 kernel に我々のアームを足してもらう**(推奨)
- yiyu 側には **全資産が揃った 1338行の動く kernel** が既にある(CV6.10 = 5アーム)
- そこに我々のアームを足して重みを再フィットする(**具体的にどれを足すかは §4 で実測して決定**)
- 我々が渡すもの: §4 の full-fit 定数 + `rogii-exp283-m2lib`(必須)/ `rogii-exp292-tabm` +
  `rogii-exp276-geo-assets`(Tier2 用)。後処理は [exp287/blend.py](../../exp287/blend.py) = 彼らと同一実装
- 利点: **移植ゼロ・e2e 済みの土台**。彼らの C354 は既に kernel 内で動いている
- 欠点: 提出枠が yiyu 側になる / 反復が遅い

---

## 3b. ★訂正 — 足りないのは「学習済み重み」だけ。コードは全部手元にある(2026-08-04 追調査)

§2 で「C354 は推論スタックほぼ全部が要る」と書いたが、**移植すべきコードは1行も無い**。
deploy コード(`a2_deploy.py` / `fg2_nupf_deploy.py` / `fg2_nupf_a2_m2_deploy.py` / `m2_arm.py` /
`stride_deploy.py` / `deploy_warp.py` / `upf_torch_deploy.py`)と**特徴定義 json は全て
再現パッケージに同梱済み**。彼らの kernel が起動時にチェックする資産を1つずつ突き合わせた結果:

| asset | 必要なもの | 手元 |
|---|---|---|
| **A2_ASSET**<br>`rogii-full249-a2-geo5-deploy-assets-v001` | `a2_features.json` / `features.json` / `feature_columns.json` / `manifest.json` / `public_xgb_train19_source.py` | ✅ `code/a2_deploy/`, `code/full249_source/` |
| | `full249_models/model_fold{0..4}.txt` | ❌ **重み** |
| | `a2_models/model_fold{0..4}.txt` | ❌ **重み** |
| | `imputers/imputers_fold{0..4}.joblib` | ❌ **fit 済み状態** |
| | `folds/train_wells_fold{0..4}.json` | 🟡 **`geo_kmeans_5fold.csv` から自前生成可** |
| | `stride_models/fold{0..4}.txt` + `stride_surface_index.npz` | ❌ **重み** |
| **FG2_ASSET**<br>`rogii-fg2-nupf-geo5-deploy-assets-v001` | `base_features.json` / `fg2_features.json` / `upf_features.json` / `fg2_nupf_deploy.py` / `upf_torch_deploy.py` | ✅ `code/upf_fg2_deploy/`([exp289](../../exp289/) で Kaggle 実行済) |
| | `marker_models/marker_fold{k}.txt` + `median_tau_fold{k}.npy` | ❌ **重み** |
| | `surface_models/surface_fold{k}.npz` | ❌ **fit 済み地層面** |
| **D_ASSET**<br>`rogii-cv610-strict-d-geo5-assets-v002` | `fg2_nupf_a2_m2_deploy.py` / `m2_arm.py` / `m2_features.json` | ✅ `code/d_deploy/` |
| | `fg2_nupf_a2_m2_models/model_fold{0..4}.txt` = **C354, 21.7MB** | ❌ **重み**(sha256 は判明済) |
| **WARP_ASSET**<br>`rogii-warp-geo5-final-v002` | `deploy_warp.py` | ✅ `code/warp/` |
| | `warp_raw_bundle.pt`(sha `a1831ea7…`) | ❌ **重み** |
| UPF10 | `upf_torch_deploy.py` 一式 | ✅ **重み不要**(PF。[exp289](../../exp289/) で Kaggle T4 59分の実績) |
| 彼らの M2 | `m2_arm.py` | ✅ **重み不要**(その場フィット) |

→ ★**yiyu に「この重みファイル群(推定 100-300MB)だけ送ってくれ」と頼めば、
特徴生成から推論まで全部こちらで完結できる**。再学習は不要(§2 の「20回 nested WARP 学習」は
**重みが手に入るなら無関係**)。これによりルートA が現実的な選択肢に戻る。

### ルートA の残る未検証点

1. **実行時間**。C354 チェーン(full249×5 + A2 + FG2×5 + UPF + stride + 彼らの WARP + C354×5)を
   我々のエンジンに上乗せして **9時間**に収まるか。★緩和材料 = exp296 A1 の full-fit は
   **modelb w=0 / hmm w=0** なので **ModelB と HMM の推論を丸ごと省ける**。
2. **e2e 検証は資産到着後にしかできない**([[exp292]] の教訓)。
3. **スコア上の利得は無い**。ルートB の L2s(6.0003)が B1(5.9947)と MDE 以下で並ぶため、
   ルートA の価値は「**提出枠が我々側 / 反復が速い**」であってスコアではない。

---

## 4. ★ルートB 採用(ユーザ判断 2026-08-04)— 実測した統合ラダー

`route_b_configs.py` / `route_b_cheap.json` で、**yiyu の kernel に何をいくつ足すと CV がどこまで下がるか**を
彼らのアーム実体(frozen OOF)で実測した。★重要: exp296/297 の 6.0731/5.9947 は**我々の** WARP/HMM/SDF を
使った値なので、彼らの kernel に「重みだけ差し替え」はできない。どのアームを彼ら版のまま使うかで変わる。

| 統合コスト | 構成 | CV | Δ vs CV6.10 | bootstrap |
|---|---|---:|---:|---|
| L0 | 彼らの5アームのみ(= CV6.10) | 6.1013 | — | — |
| **L1bs** | **m2_nested → 我々の M2(exp233) に差替** | **6.0504** | **−0.0508** | CI90[−0.086,−0.017] P=0.995 |
| L1b | + M2(e233)、m2_nested 残す | 6.0585 | −0.0428 | (m2_nested の重みは 0) |
| L1 | + TabM のみ | 6.0404 | −0.0609 | CI90[−0.134,+0.001] P=0.948 |
| L2 | + TabM + M2(e233) | 6.0082 | −0.0931 | P=1.000 |
| **L2s ★推奨** | **+ TabM + M2、m2_nested を落とす** | **6.0003** | **−0.1010** | CI90[−0.169,−0.035] P=0.997 |
| L3 | L2 + 我々の SDF を GSN と併存 | 6.0163 | −0.0850 | ❌ L2s より **+0.016 悪い** |
| L3s | L2 + GSN を我々の SDF に差替 | 6.0073 | −0.0939 | ❌ **+0.007 悪い**(彼らの dual 復号のままでよい) |
| L4 | L2 + ModelB441 | 5.9958 | −0.1055 | 🟡 L2s から −0.006 = **MDE 以下** |
| L4s | L3s + ModelB441 | 5.9944 | −0.1069 | 🟡 同上 |
| (参考) | exp296 A1(我々のエンジン) | 6.0731 | −0.0282 | |
| (参考) | exp297 B1(我々のエンジン) | 5.9947 | −0.1066 | |

★★**L2s 6.0003 は我々の B1 5.9947 と Δ 0.0056 = MDE(0.0132)以下で区別できない**。
→ **彼らのスタックを我々に移植する理由は無い。彼らの kernel に2本足すだけで同じ場所に着く。**

★副産物の知見:
- **我々の CNN-SDF は渡す必要が無い**(GSN と ρ 0.994。併存も差替も L2s より悪化)。彼らの復号は変えなくてよい。
- **ModelB441 も渡す必要が無い**(−0.006 = MDE 以下なのに 441特徴パイプライン + 40MB のコスト)。
- **彼らの `m2_nested` は引退させるべき**: 我々の M2 が居ると重みが必ず **0.000** になる。

依頼文 → [HANDOFF_TO_YIYU_ROUTE_B.md](HANDOFF_TO_YIYU_ROUTE_B.md)(英語、full-fit 定数を埋め込み済)

## 5. 現時点の状態

- ブレンド定数・アーム構成・後処理は**確定済み**(§1)。どちらのルートでもそのまま使える。
- **我々側の `.ipynb` は生成しない**(ルートB採用のため)。提出 NB は yiyu の kernel を土台に作られる。
  我々が渡すのは §4 の定数と `rogii-exp283-m2lib`(Tier1)/ `rogii-exp292-tabm` + `rogii-exp276-geo-assets`(Tier2)。
- 773CV の測定([../README.md](../README.md) / [exp297](../../exp297/README.md))は**完了しており、この調査とは独立に有効**。

---

## 6. ★提出 NB の作成(2026-08-04)— 生成済み / e2e 未完了

ユーザ判断で **old(CV609)版の重みを使って我々の NB で完結**する方針に変更(§0 の訂正を受けて)。

| 生成物 | 構成 | 773CV |
|---|---|---:|
| [submission_exp296_v5_c354_6arm.ipynb](submission_exp296_v5_c354_6arm.ipynb) | V5 + C354(6アーム) | **6.0714** |
| [../../exp297/deploy/submission_exp297_f6_c354_7arm.ipynb](../../exp297/deploy/submission_exp297_f6_c354_7arm.ipynb) | F6 + C354(7アーム) | **5.9909** |

- 定数は `artifacts/deploy_constants_old.json`(full 精度・和1を厳密化)が唯一の出所。
- C354 の移植部品 = [c354_block.py](c354_block.py)。エンジンへは **`arms` 組み立ての直前**に差し込む
  (yiyu の `a2_deploy._import_source` が `os.environ["DATA_DIR"]/MODE` を書き換えるため、
  全特徴生成が終わった後でなければならない)。
- 上流4ドリフト = yiyu M2 / STRIDE / yiyu WARP / **我々の `hmm_d`**(彼らの HMM 設定は
  コメントに「exp224 CV=11.05 の構成」とあり同一。OOF ρ=1.000)。

### 潰したモジュール名衝突

| モジュール | 衝突相手 | 対処 |
|---|---|---|
| `m2_arm` | exp283 版(エンジンが import 済み) | 明示パス + 一意名 `yiyu_m2_arm` |
| `deploy_warp` | 我々の e207 WARP | 明示パス + 一意名 `yiyu_deploy_warp` |
| `upf_torch_deploy` | exp289 の upload | **sha256 バイト一致**を確認 → 無害 |
| `public_xgb_train19_source` | 我々の full249 | yiyu 側が `sys.modules.pop()` → 明示パス再ロード。競合しない |

### 検証の現状

| ゲート | 結果 |
|---|---|
| 静的チェック(exp296 18項目 / exp297 17項目) | ✅ 全通過 |
| `[c354:m2]` vs yiyu Kaggle ログ(3井) | ✅ **mean/std とも小数6桁一致**(-0.832784 / 7.129217) |
| `[c354:stride]` vs 同上 | ✅ **小数6桁一致**(-2.502622 / 10.203408) |
| C354 本体 + ブレンド(smoke) | ⏳ 実行中 |
| **NB 全体の e2e** | ❌ **未完了** |

⚠ **1回目の NB e2e は STRIDE の LGB predict 中で異常終了**した(`[STRIDE surface] neighbors=96`×3 の直後、
`[timing][STRIDE] physical_lgb=...` が出る前)。同じ呼び出しは**単体プロセスでは 0.62秒で成功**しているので、
NB 全体(ModelB/TabM/SDF/UPF を読み込んだ後)の**メモリ圧**が疑わしい。
★実行時に `2>&1 | tail -45` を挟んだため**終了コードが tail の 0 になり成功に見えた**(トレースバックも欠落)。
→ 再実行は**パイプを挟まずログを丸ごとファイルへ**。

### ローカル e2e のコスト(既知)

[exp295 §10-3](../../exp295/README.md) の実績: **20井で 82分**、うち **UPF が 3644s = 75%**
(ローカルは GPU 無しで CPU 実行。Kaggle の T4/L4 なら GPU に載る)。
UPF は struct cloud(train 773井)構築が主なので**test 井数にほぼ依存しない固定費**。
