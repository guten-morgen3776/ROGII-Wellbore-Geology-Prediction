# exp258 — Scheme2 保守ゲート × **exp257 アンカー**(full249+film_e6 2seed+HMM)/ **modelb_v2 復活の5候補**

## 問い(ユーザ)

> `EXP/exp255/rogii-exp2-scheme2-warp35-modelb-v001.py` をベースにしつつ、**exp257 をアンカーに
> 差し替えた**バージョンの提出用 ipynb を作る。exp255 では **modelB が無かったため除外**したが、
> 今度は `yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718` に用意したので必要なパーツは全て揃っている。

## 施策 = [[exp255]] からの差分は 2 点だけ

| | exp255 | **exp258(本 exp)** |
|---|---|---|
| ゲート既定アンカー | [[exp249]] = 0.60*full249 + 0.20***WARP(exp207)** + 0.20*HMM | [[exp257]] = 0.60*full249 + 0.20***film_e6(2seed)** + 0.20*HMM |
| 候補プール | 4候補(modelb_v2 を資産不足で除外) | ★**5候補**(modelb_v2 復活) |
| ゲート本体 | Scheme2 厳密(α=0.70 / cap=6ft / margin=0.75 / gap=0.05 / req_wins=1) | **不変** |
| 重み | 0.60 / 0.20 / 0.20 | **0.60 / 0.20 / 0.20(同一)** |

★**重みは [[exp249]]/[[exp257]] から一切動かしていない**。変えたのは「アンカーの WARP 枠の中身」と
「候補プールに modelb_v2 が居るか」の 2 点のみ = clean A/B。

## ★★最重要の設計判断: WARP 系は **2 系統を両方**走らせる(二重計上ではない)

土台の `warp_pred`(exp207 WARP)は **2 つの役割を兼ねていた**。exp258 では役割ごとに分離した。

| 系統 | モジュール / 重み | 使い道 | exp258 での扱い |
|---|---|---|---|
| **film_e6 2seed**([[exp253]]) | `deploy_geom.py` + bundle 2本(seed49+seed777=10モデル) | **アンカーの 0.20 枠のみ** | ★新規(exp257 の中身) |
| **exp207 WARP** | `deploy_warp.py` + `warp_raw_bundle.pt` | **modelb_v2 の入力特徴のみ** | ★**据え置き**(差し替えない) |

### なぜ modelb_v2 の側は exp207 WARP のままにするのか

ModelB-v2 の manifest が **明示的に要求している**:

```json
"anchor_policy": "Train uses OOF full249 and OOF WARP anchors. Test must use full249 5fold mean
                  plus deployed WARP path before generating sidecars.",
"requires_warp_asset": "exp207-warp deploy_warp.py + warp_raw_bundle.pt or equivalent WARP test path",
"requires_warp_sg_sidecar": "WARP-anchor sg_path features generated online with full deploy WARP path"
```

ModelB-v2 の LGB(**329 特徴**、うち `warp_sg_*` が 17 / cross が 17)は `warp_base_d` と
`warp_sg_*` サイドカーを **exp207 WARP の OOF で学習済み**。ここに film_e6 の drift を流すと
**train/test 分布不一致**になり候補そのものが壊れる(= 学習時と違う量を同じ列名で食わせる事故)。
→ カーネルは `predict_warp_drift`(exp207)と `predict_geom_drift`(film_e6)を**両方**呼ぶ。
**アンカーに入るのは film_e6 だけ**なので二重計上は発生しない([[exp255]] で warp35 を置換して
WARP 二重計上を避けたのと同じ原則を、役割分離の形で維持)。

★これはユーザ指示「**exp257 をアンカーに**差し替え」の文字通りの実装でもある(modelb_v2 は
アンカーではなく**候補**なので、その入力は触らないのが忠実な読み)。

## 期待と留意点

- **効果A(非発火の底上げ)が最大レバー**: [[exp255]] の実測でゲートは **LOWO で 59.9% の井が非発火**
  = 出力がアンカーそのもの。アンカーを替えると多数派が丸ごと動く。
- ⚠ ただし [[exp257]] の実測では **アンカー単体の public LB は exp249 6.558 → exp257 6.556(−0.002)**
  = **public では実質ゼロ**。従って **public LB で exp255(6.412)を大きく更新する期待は薄い**。
- ★**価値は private 側**: [[exp257]] は honest CV(blend)で **7.4831 → 7.4233(−0.060)** と実際に改善しており、
  public が動かないのは「WARP 枠が担っていた favorable draw を CV 改善と引き換えに手放した」ため
  ([[exp253]] の standalone gap が −1.887 → −1.262 と単調縮小)。本プロジェクトの確立原則
  ([[exp175]] 2軸 / [[exp226]] 最終選定は honest CV)では **private 寄りの候補**として意味がある。
- **modelb_v2 復活の効き**は未知数。単体 CV 6.4145(manifest)と強いが、ゲートは候補が
  **private-safe な証拠で勝った時だけ** `move = 0.70*clip(cand−anchor, ±6ft)` するので影響は限定的。
  → **提出後に `full249_gate_diag.csv` の `applied` 率と `[candidate]` ログで modelb_v2 の採用頻度を確認する**。

## 成果物

| ファイル | 内容 |
|---|---|
| [build_exp257anchor_kernel.py](build_exp257anchor_kernel.py) | ★ビルダ①。warp35 版 + exp224 HMM + film_e6 を合成(**modelb_v2 は残す**)→ 下記カーネル(.py)を生成。**手編集せずこれを編集→再実行** |
| [rogii-exp258-scheme2-exp257anchor-5cand-v001.py](rogii-exp258-scheme2-exp257anchor-5cand-v001.py) | ★生成カーネル(2326 行)。exp257 アンカー・5候補版 |
| [build_ipynb.py](build_ipynb.py) | ★ビルダ②。上記 .py を Kaggle 提出用 .ipynb に変換(パス集約 config セル + アタッチ表) |
| [submission_exp258_exp257anchor_5cand.ipynb](submission_exp258_exp257anchor_5cand.ipynb) | ★**Kaggle 提出用ノートブック**。cell0=アタッチ表 / cell1=🗂️パス設定 / cell2=カーネル本体 |
| [verify_local.py](verify_local.py) | ★ローカル配線検証(下記) |
| [plot_verify.py](plot_verify.py) → [exp258_verify.png](exp258_verify.png) | 検証結果の可視化 |

再生成(.py → .ipynb の順):

```bash
EXP/exp008/.venv/bin/python EXP/exp258/build_exp257anchor_kernel.py   # .py カーネルを生成
EXP/exp008/.venv/bin/python EXP/exp258/build_ipynb.py                 # .ipynb に変換
EXP/exp008/.venv/bin/python EXP/exp258/verify_local.py                # 配線検証
```

★**パス集約**: 全 finder は `ROGII_*_ASSET` / `DATA_DIR` の env override を第一候補にするので、.ipynb の
「🗂️ パス設定」セル1つで env を設定するだけでパスを完全制御できる(カーネル本体セルは編集不要)。
`GEOM_BUNDLES` も `ROGII_GEOM_BUNDLES`(カンマ区切り)で同セルから制御。

### アタッチが必要な外部データセット — **8つ**(exp255 の 6 + member-path + ModelB-v2、WARP は film_e6 と併存)

| # | 用途 | Kaggle パス(既定) | 手元 | 必須 |
|---|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | input/(sample) | ✅ |
| 2 | public-train19 LGB 5fold(full249 特徴生成 source 含む) | `rogii-public-train19-lgb5fold-assets` | `yiyu_/scheme2.../assets/` | ✅ |
| 3 | full249+UPF-level LGB 5fold | `rogii-full249-upflevel-lgb5fold-assets-v001` | 同上 | ✅ |
| 4 | sg_path LGB 5fold + selector | `rogii-public-train19-sgpath-lgb5fold-assets` | 同上 | ✅ |
| 5 | UPF+sg_path ModelB | `rogii-upflevel-sgpath-modelb-assets-v001` | 同上 | ✅ |
| 6 | **WARP(exp207)** → **modelb_v2 特徴専用** | `rogii-warp-arm-v001` | `EXP/exp207/` | ✅ |
| 7 | ★**member-path**(online sg/memb サイドカー生成) | `rogii-online-common-memberpath-assets-v001` | `yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/assets/` | ✅ |
| 8 | ★**ModelB-v2 warpsg**(329特徴 LGB 5fold) | `rogii-modelb-v2-warpsg-assets-v001` | 同上 | ✅ |
| 9 | ★**film_e6**(exp253)→ **アンカー専用** | `/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5` | `EXP/exp253/` | ✅ |

- #7/#8 = **今回ユーザが用意した pack**(`assets/` 直下の 2 ディレクトリをそのまま Kaggle Dataset 化)。
  各 89MB / 93MB。`dataset-metadata.json` の id は `yiyu0716/...` なので、自分のアカウントで上げる場合は
  id を書き換える(パスは config セルで吸収できるのでどちらでもよい)。
- #9 は [[exp253]]/[[exp257]] の提出で使ったものと**同一** = **再アップ不要**
  (`deploy_geom.py` + `warp_film_e6_raw_bundle.pt` + `warp_film_e6_s777_raw_bundle.pt`。★`raw` の方、ema は使わない)。
- **Accelerator = GPU T4** 必須(HMM の numba.cuda)。film_e6 / WARP は内部で **CPU 強制**、LGB も CPU。
- 出力: `submission.csv`。GPU 無し環境は config セルの `ROGII_HMM_STRICT=0` で persistence フォールバック。

## ローカル検証(2026-07-18) — 可能な範囲は全て PASS

[verify_local.py](verify_local.py) の結果:

| # | 検証 | 結果 |
|---|---|---|
| 1 | 生成カーネルの `py_compile` / import(cuda.jit 定義は GPU 無しでも通る) | ✅ |
| 2 | 定数: `W_F249,W_GEOM,W_HMM=(0.60,0.20,0.20)` / 5候補 / `GEOM_BUNDLES` が raw 2本 | ✅ |
| 3 | `find_geom_asset_root` が env override で解決 | ✅ |
| 4 | ★**`predict_geom_drift` を input/test の 3井で実走**: **10 models = 2 seed x 5 fold** ロード成功、3/3 井で drift 算出 | ✅ |
| 5 | HMM の `_prep`(GPU 不要部分)が sample 井で成功、driver が使う全キー(`dm`/`em`/`ev_index`/`rates`/`r0`)を保持。`em.shape=(3836,1502)`、`_hmm_buckets` も正常 | ✅ |
| 6 | 静的検査: アンカーに exp207 WARP が混入していない / modelb_v2 には exp207 `warp_pred` が渡っている / 呼び出し順序 | ✅ |
| — | ⏳ **GPU 専用の `run_batch_cuda`(HMM 本体)と全アセットでの full run は Kaggle 実行待ち** | ⏳ |

★**#4 の井別 drift が [[exp257]] の配線検証と bit 一致**:

| 井 | drift mean | std | exp257 README の記載 |
|---|---:|---:|---|
| 000d7d20 | **−0.891** | 4.652 | −0.891 ✓ |
| 00bbac68 | **+0.603** | 9.116 | +0.603 ✓ |
| 00e12e8b | **−2.935** | 6.749 | −2.935 ✓ |

= **exp258 のアンカー第2アームは exp257 のそれと完全に同一**であることの実証(移植ミスなし)。

ビルダ側の自動 assert(count!=1 なら停止 + 生成後チェック):
`WARP_WEIGHT` 残存ゼロ / `import deploy_warp` が**残っている**(消すと modelb_v2 が壊れる)/
`import deploy_geom` が入っている / アンカーに `W_GEOM * warp_pred` が無い / 5候補維持 /
`0.60, 0.20, 0.20` 維持 / modelb_v2 への引数が exp207 `warp_pred` のまま /
`cache=True` 無し([[kaggle]] ノートで no locator)/ `.load_bundles(` 未使用(古い deploy_geom.py 対策)/
[[exp235]] の rates バグ修正の存在 / config セルの env 10個。

![検証](exp258_verify.png)

## 結果

⏳ **Kaggle 実行待ち**(実行後にここへ CV / LB を追記し、[docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) にも1行追記する)。

確認すべきログ:

1. `[exp257-anchor] w=(f249=0.6,geom=0.2,hmm=0.2) ... mean_abs_geom_vs_warp207=...`
   → film_e6 と exp207 WARP がどれだけ違う量か(0 に近ければ差し替えの意味が無い)。
2. `[hmm] drift ... | persistence N/M` → HMM の欠損率(25% 超で停止する)。
3. `[exp258-exp257anchor-scheme2-5cand] ... applied=N/M` → 発火率([[exp255]] は 40.1%)。
4. `[candidate] modelb_v2: ... mean_abs_vs_gate=...` → **復活させた modelb_v2 が実際に採用されているか**。

## 次手

1. **床の確認**: アンカー成分の diag が [[exp257]] の実物と整合するか(単位・id 整合・移植の健全性)。
2. **発火の是非**: honest CV で `exp257 単独 vs アンカー差替ゲート(5候補)` を比較。
   (A)非発火の底上げ +(B)発火の± の純符号。[[exp236]] のアンカー方式で public LB を ±0.09 事前推定可。
3. **4候補 vs 5候補の切り分け**: 本 exp は「アンカー差替」と「modelb_v2 復活」の **2 変更を同時に**入れている。
   public LB が exp255(6.412)から動いた場合、どちらの寄与か分からない。
   → 切り分けが要るなら **exp255 のアンカーだけを exp257 にした 4候補版**(= modelb_v2 抜き)を
   追加で回すのが clean な A/B。ビルダは `TOP4_CANDIDATES` から `modelb_v2` を抜くだけで作れる。
4. ⚠ [[blend-gains-come-from-decorrelation-not-arm-polish]]: 本 exp は「既存アームの改良」型
   ([[exp257]] 実測 転移率 3.3%)であり、public の大幅更新は期待薄。**伸ばすなら新しい脱相関軸**。
