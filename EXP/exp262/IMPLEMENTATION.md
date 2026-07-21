# exp262 実装状況（2026-07-20）

設計書は [README.md](README.md)。本ファイルは**実装の現物と、どこまで実際に走ったか**を記録する。

★本ファイルの数値は、すべて verify フェーズで**実際にコマンドを走らせて得られた出力**のみを転記している。
得られていないものは明示的に「未取得」と書く。推定値は「推定」と明記する。

---

## 1. 実装したファイル一覧

Python は `~/.pyenv/versions/3.13.0/bin/python3`（lightgbm 4.6.0 / pyarrow 23.0.1 がここにのみ入っている）。

| ファイル | 役割 |
|---|---|
| `common.py` | パス定数30本・アセット存在チェック・オンラインlib の sys.path 注入・`rmse`/`diagnose`/`err_corr`・既知値辞書（`KNOWN_RMSE`/`KNOWN_GATE`/`LEAKY_ARMS`） |
| `arms.py` | 773井 OOF アームのロードと行順整合検証。`load_yiyu_pack`/`load_our_arms`/`verify_alignment`/`make_exp249`。honest×leaky の混合を `AlignmentError` で弾く |
| `gate_lab.py` | ゲート実験本体。`--repro`（既知値再現）/`--anchor-swap`（⑨アンカー差替）/`--margin-sweep`（Scheme2 保守性）/`--rescue`（救済の別軸化） |
| `prep_pseudo_root.py` | train 773井を test 形式（6列）へ再エクスポートし pseudo-root を作る。sg/member パイプラインが `data_root/test/` を要求するため |
| `build_sidecars.py` | 任意アンカーで sg_path / member_path の sidecar 特徴を生成（⑦の3本目=生HMMアンカーを作る本体） |
| `build_cross_features.py` | cross 特徴生成。既存 base_cross 17列 + HMM 対称9 + ★二原点不一致4 + 三者stack6 + 生HMM3 = 39列 |
| `train_modelb.py` | ModelB 再学習。`--features {v2,v3,v4,ablation_no_warpsg}` で 329/329/368/296 列を切替 |
| `run_all.py` | オーケストレータ。prereq 実在チェック + stage 可否を3値（READY / NO_RUNNER / BLOCKED）で判定、`artifacts/run_log.json` に追記 |
| `honest_anchor_ab.py` | ⑨の欠落セル `warp35_honest` を補う土俵合わせ A/B（FINDINGS §2） |
| `blend_decomposition.py` | 2-arm / 3-arm ブレンド分解（FINDINGS §5） |
| `final_integration.py` | 150セル行列（5アンカー × 5挑戦者 × 6ゲート） |
| **`diag_surface_prior.py`** | ★留保1。`ROGII_SURFACE_PRIOR_EXCLUDE_SELF` の leak 規模を層トップ MAE と sg_prop で実測 |
| **`diag_inner_gate.py`** | ★留保1。内側ゲート発火率 / KEEP 掃引 / selector 健全性 / oracle 分解 |
| **`es_probe.py`** | ★留保2。単一 fold を ES 完全無効・4000本で走らせ `premature_stop_cost` を測る |
| **`significance_fixed.py`** | ★留保3。井単位ペア bootstrap（n=10000）。ES版・固定1200版の両方を検定 |
| **`plot_reservations.py`** | 留保解消の主要結果図（artifacts の実測 JSON のみから生成） |

出力先はすべて `artifacts/` 配下（`gate_lab/` `sidecars/` `cross/` `modelb/` `pseudo_root/` `_smoke_fixture/` `_smoke_out/`）。

---

## 2. ★動作確認できたもの / できなかったもの

### 2.1 実データ 773井で走り、既知値と一致したもの（信頼できる）

| 対象 | コマンド | 結果 |
|---|---|---|
| アーム整合 | `arms.py --verify` | **24/24 PASS**（下表 §4.1） |
| ゲート再現 | `gate_lab.py --repro` | **ALL PASSED**、tolerance 1e-5 に対し実測 ≤1e-9 |
| ⑨アンカー差替 | `gate_lab.py --anchor-swap` | 6アンカー×2ゲート完走、69.1s |
| Scheme2 margin | `gate_lab.py --margin-sweep` | 10水準×2アンカー完走、121.1s |
| 救済の別軸化 | `gate_lab.py --rescue` | 10しきい値×2方式完走、61.7s |
| pseudo-root 生成 | `prep_pseudo_root.py` | 773井 5,092,255行、評価ゾーン **3,783,989行** が `targets.parquet` と完全一致 |

### 2.2 スモーク（少数井 / 合成データ）でのみ確認 — 配線のみ、スコアは無意味

★`build_sidecars.py` / `build_cross_features.py` / `train_modelb.py` は当初ここにあったが、
**2026-07-20 に 773井フルで走り切ったため §2.2b へ移動**した。残るスモークのみは以下。

| 対象 | 確認したこと | ★確認できていないこと |
|---|---|---|
| `run_all.py` | prereq 16/16 実在判定、3値判定、stage 順序制御、stub runner の subprocess 起動（rc=0） | 実 runner の完走経路。heavy 経路（prereq 欠落が先に効き `NEEDS_ALLOW_HEAVY` に**到達しない**） |

### 2.2b ★773井フルで走り切ったもの（2026-07-20 追記。ここが本 exp の中心）

| 対象 | 結果 |
|---|---|
| `build_sidecars.py` | **4アンカーすべて 773井フル完走**（`degraded=false`）。行数 3,783,989 一致、アンカー整合 `max\|Δ\|=0.0`。→ §4.8 |
| `build_cross_features.py` | 本番 sidecar で実行。v4 の cross は warp 17 + hmm 21列 |
| `train_modelb.py` | **4変種すべて 773井フル学習完了**（v2repro/v3base/v4/ablation）。列数 329/329/368/296。→ §4.9 |
| `final_integration.py`（新規） | 150セル行列（5アンカー×5挑戦者×6ゲート）完走。再現ゲート PASSED（persistence 15.90985287 / EXP1 6.9571191788 / EXP2 7.1017385894） |
| `plot_step1_summary.py`（新規） | 主要結果図 `artifacts/final/exp262_step1_summary.png` |

### 2.3 未実装（本 exp では**不要と判明**）

- ~~`build_full249_features.py`~~ → **不要**。exp242 が `EXP/exp242/artifacts/full/Xy.parquet`（3.06GB, 3,783,989行×252列）を
  2026-07-16 に生成済で、sg パイプラインが要求する列は**全て揃っていた**。2.5h の再実装は回避できた。
- stage 0/1 の専用 runner（`ablation_7a.py` / `step1_hmm_sgpass.py`）は書かず、
  **`train_modelb.py --features {ablation,v4}` で同じ実験を実施**した（変種ラベルを追加）。

---

## 3. 実行手順（安い順）

```bash
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262

# --- 0) 前提の健全性（数秒〜1分。ここが落ちたら以降は全部無意味） ---
$PY common.py                     # 30/30 present + self_test
$PY arms.py --verify              # 24 gates
$PY run_all.py --dry-run          # 何が足りないかの一覧

# --- 1) ゲート実験：今すぐ全部走る（実データ773井、合計 約5分） ---
$PY gate_lab.py --repro           # 23.3s  ★まずこれ。落ちたら他は読むな
$PY gate_lab.py --anchor-swap     # 69.1s  ⑨アンカー差替
$PY gate_lab.py --margin-sweep    # 121.1s Scheme2 保守性
$PY gate_lab.py --rescue          # 61.7s  救済の別軸化

# --- 2) 特徴生成の下ごしらえ ---
$PY prep_pseudo_root.py --verify              # 6ファイル byte 一致ゲート
$PY build_sidecars.py --anchor hmm --wells 12 --mode sgmember --workers 6   # 動作確認
$PY build_cross_features.py --self-check

# --- 3) 再学習（★現時点ではブロック中。§5 参照） ---
$PY train_modelb.py --smoke --features v4     # 配線確認のみ（合成フィクスチャ）
# $PY build_full249_features.py ...           # 未実装
# $PY build_sidecars.py --anchor {exp249,warp,hmm} --mode sgmember   # 773井フル
# $PY train_modelb.py --features v2           # まず 6.41454 の再現ゲート
```

---

## 4. ★verify フェーズで実際に得られた数値

### 4.1 `arms.py --verify` — 24/24 PASS

行数 3,783,989 / 773井。

| check | got | expect |
|---|---|---|
| persistence | 15.909853 | 15.9099 |
| hmm | 11.044430 | 11.0444 |
| warp_e207 | 11.308900 | 11.3089 |
| warp_e229_ens | 10.894072 | 10.8941 |
| pf | 10.724829 | 10.7248 |
| full249_ours / full249_yiyu | 7.876978 / 7.876971 | 7.8770 |
| raw_warp_yiyu (leaky) | 9.256014 | 9.2560 |
| corr hmm×warp_e207 | 0.258602 | 0.2586 |
| exp249_leaky_rawwarp | 7.238464 | 7.2385 |
| exp249_honest_e207 | 7.483105 | 7.4831 |
| exp249_honest_e229 | 7.534264 | 7.5343 |

補助ゲート: target bitmatch exp242 `max|Δ|=0.0` / target via last_tvt `4.706e-04`（float32 丸め）/ identity_warp35 `3.815e-06` / full249 ours-vs-yiyu `max|Δ|=0.7928, corr 0.999992, rmse_diff 7.43e-06` / honesty_guard は `['raw_warp']` で発火。

### 4.2 `gate_lab.py --repro` — ALL CHECKS PASSED

| metric | got | want | \|Δ\| |
|---|---|---|---|
| EXP1_loose_pair_warp35 / oof | 6.95711918 | 6.95711918 | 4.45e-10 |
| EXP1_loose_pair_warp35 / lowo_proxy | 6.94870896 | 6.94870896 | 2.53e-10 |
| EXP2_scheme2_warp35_modelb / oof | 7.10173859 | 7.10173859 | 6.53e-10 |
| EXP2_scheme2_warp35_modelb / lowo_proxy | 7.18261580 | 7.18261580 | 4.18e-11 |

persistence(drift=0) = 15.9099（集計ハーネス検算 OK）。

### 4.3 `--anchor-swap`（773井 OOF, drift 空間）

| anchor | 単体 | PairGate | 発火 | level | swing | Scheme2 | 発火 | level | swing |
|---|---|---|---|---|---|---|---|---|---|
| full249 | 7.8770 | 7.1923 | 437 | 5.2632 | 4.9018 | 7.6529 | 141 | 5.6360 | 5.1771 |
| warp20 | 7.4461 | 7.0279 | 391 | 5.2194 | 4.7062 | 7.2662 | 138 | 5.3799 | 4.8841 |
| **warp35（基準）** | 7.3628 | **6.9571** | 402 | 5.2142 | 4.6059 | **7.1017** | 178 | 5.3073 | 4.7189 |
| warp50 | 7.4941 | 6.9170 | 413 | 5.1807 | 4.5832 | 7.1291 | 227 | 5.3932 | 4.6624 |
| **exp249_leaky** | 7.2385 | **6.8531** | 344 | 5.0359 | 4.6481 | **7.0903** | 115 | 5.2490 | 4.7666 |
| exp249_honest | 7.5343 | 7.0150 | 362 | 5.1572 | 4.7554 | 7.3586 | 130 | 5.4618 | 4.9313 |

読み:
- **exp249 アンカーは PairGate で −0.1040（6.9571→6.8531）、Scheme2 で −0.0114。** 設計書 ⑨ の狙いは方向として正しい。
- 発火は 402→344（Pair）/ 178→115（Scheme2）と**減る**（設計書の予想通り）。
- 利得は **level 側**（5.2142→5.0359）で、swing はほぼ横ばい。
- honest 同士なら exp249_honest 7.0150 は warp35 に**届かない**。warp 系アンカーは WARP leak の下駄を履いている。
- ★解釈上の注意: `zscore_costs` が全井プール正規化のため、アンカーを替えると既存候補の z も動く。上表は「アンカー差替＋z再正規化」の**合成効果**であり、純粋なアンカー単独 A/B ではない。

### 4.4 `--margin-sweep`（Scheme2）

| margin | warp35 rmse | applied | exp249_leaky rmse | applied |
|---|---|---|---|---|
| 0.00 | 7.0534 | 501 | **6.9976** | 467 |
| 0.10 | **7.0506** | 482 | 7.0131 | 431 |
| 0.25 | 7.0537 | 419 | 7.0742 | 347 |
| 0.40 | 7.0556 | 330 | 7.0806 | 276 |
| 0.55 | 7.0641 | 252 | 7.0771 | 186 |
| 0.75（既定） | 7.1017 | 178 | 7.0903 | 115 |
| 0.90 | 7.1519 | 127 | 7.1269 | 83 |
| 1.10 | 7.1766 | 86 | 7.1443 | 64 |
| 1.30 | 7.1839 | 69 | 7.1535 | 50 |
| 1.50 | 7.1942 | 48 | 7.1553 | 41 |

raw_winner は warp35=631 / exp249_leaky=593 で固定。m=0.75 での rejected=453 は設計書記載と完全一致。
★**margin を上げるほど単調に悪化。Scheme2 の保守性は net 負。** ⑨で exp249 に統一するなら margin も同時に 0〜0.1 へ下げるのが筋。

### 4.5 `--rescue`（anchor=exp249_leaky, baseline PairGate/warp35 = 6.9571）

| th | (a) force_challenger | 救済井 | (b) pool_argmin | 救済井 |
|---|---|---|---|---|
| inf（無救済） | 6.8531 | 0 | 6.8531 | 0 |
| 12.0 | 6.8466 | 3 | 6.8496 | 3 |
| 10.0 | 6.7398 | 13 | 6.8120 | 12 |
| 8.0 | 6.7312 | 24 | 6.8345 | 18 |
| 6.0 | 6.6449 | 62 | 6.8622 | 47 |
| 4.0 | 6.5454 | 142 | 6.8718 | 106 |
| 3.0 | 6.4852 | 230 | 6.8080 | 174 |
| 2.0 | 6.4311 | 402 | 6.8523 | 309 |
| 1.0 | 6.3961 | 650 | 6.9088 | 497 |
| **0.0（全井）** | **6.3855** | 773 | 6.9040 | 593 |

★**(a) はしきい値に内点最適が無く、全井救済が最良。** つまり崩壊井を選別できておらず、単に modelb_v2（単体 6.4145）へ寄っているだけ。
→ **PairGate というゲート機構そのものが、無条件採用より悪い。** 本 verify で最も重い発見。(b) は 6.81〜6.87 で頭打ち。

### 4.6 sidecar スモーク（773井フルではない）

| anchor | 773井ゲート | subset RMSE（3井） | sg_prop | Δ |
|---|---|---|---|---|
| exp249 | 7.5343 | 4.6265 | 5.6554 | +1.029 |
| **hmm** | **11.0444** | 4.3925 | 5.6594 | +1.267 |
| warp | 10.8941 | 8.6097 | 6.9303 | −1.679 |

★subset RMSE は 3井のみ。**優劣の判断に使ってはならない**（CLAUDE.md の鉄則: 採否は 773 フルで）。
通過ゲート: persistence 15.9099 / `sg_base_d` vs anchor `max|Δ| 1e-6` / `memb_path_mtw0_d` vs `sg_prop_d` `max|Δ| = 0.000000`。

### 4.7 未取得の数値（2026-07-20 更新）

**取得済に変わったもの**: ⑦b の CV（§4.9）/ ⑦a アブレーションの CV（§4.9）/ v4 の実データ CV（§4.9）/
773井フルの `sg_prop`（§4.8）/ ModelB-v2 再現の試行（§4.9、**未達だが原因は特定**）。

以下は**依然として一切測れていない**:

- **LB は全項目 未取得**（本 exp の数値はすべて honest CV）
- Kaggle カーネル上での sg pass 3本の実測時間（ローカル実測からの外挿のみ）
- 固定1200 の ablation / v2repro を**単独プロセスで再走した場合の bit 一致**（この2本は同時実行された。§4.10）

**2026-07-21 に取得済へ変わったもの**: keep60（KEEP は `head(24)` ハードコードのままだが **24 vs 60 の A/B を実測**＝WASH、
FINDINGS §7.1）/ 固定 n_estimators での 4変種再走（§4.10）/ bootstrap 検定（FINDINGS §6.2）/
`ROGII_SURFACE_PRIOR_EXCLUDE_SELF` の leak 規模（FINDINGS §6.6）。

### 4.8 sidecar 773井フル（4アンカー、すべて `degraded=false` / rows=3,783,989）

| anchor | mode | anchor RMSE | `sg_prop` RMSE | Δ | s/well | 所要 |
|---|---|---:|---:|---:|---:|---:|
| full249 | sgmember | 7.8770 | 8.4110 | **+0.534** | 0.982 | 759.4s |
| exp249 | sgmember | 7.5343 | 8.4062 | **+0.872** | 0.986 | 762.2s |
| warp(e229) | sg | 10.8941 | 10.6124 | −0.282 | 0.730 | 564.4s |
| hmm(e224) | sg | 11.0444 | 10.8717 | −0.173 | 0.731 | 565.2s |

★**上表の Δ は「base にアンカーを渡した」場合の値。「sg pass はアンカー品質で符号が反転する」という当初の解釈は撤回された**
（FINDINGS §6.6）。yiyu の base は full249 ではなく `upf_level`（7.5745）であることが `max|move| = 7.678152 = α×clip×ramp` の
完全一致で同定された。base と α/clip を揃えた 773井フルでは、`ROGII_SURFACE_PRIOR_EXCLUDE_SELF=0`（yiyu 既定＝leak）にすると
我々も **7.4543** となり yiyu の 7.4536 を**残差 0.0007 ft で再現**する。honest（=1）は 8.2973。
実測 **0.73〜0.99 s/well**＝**9.4〜12.7分/アンカー**、4本合計 約44分（事前推定 13.5分/アンカーより速い）。

### 4.9 ModelB 773井フル学習（4変種）

| 変種 | 列数 | アンカー | RMSE | level | swing | fold別 RMSE | best_iter | 所要 | ピークRSS |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| v2repro | 329 | full249 | 7.7921 | 5.7333 | 5.2769 | 6.903/7.856/7.290/8.109/8.679 | 1448/178/1520/2510/129 | 2282.1s | 9.20GB |
| v3base | 329 | exp249 | 7.5922 | 5.5800 | 5.1483 | 6.962/7.389/7.277/7.883/8.370 | 2959/177/2298/529/106 | 2348.0s | 9.15GB |
| **v4** | **368** | exp249 | **7.2163** | 5.2291 | 4.9731 | 6.748/7.087/7.022/7.274/7.900 | 721/**3995**/503/1582/132 | 2557.0s | 8.41GB |
| ablation | 296 | exp249 | 7.6666 | 5.6216 | 5.2129 | 7.082/7.356/7.365/7.925/8.520 | 295/197/424/453/100 | 995.3s | 9.68GB |

ハイパラは4変種とも yiyu の `local_training_metadata.json` と完全一致（`identical_to_yiyu_local_training_metadata: true`、
差は `lgb_jobs 96 → n_jobs 6` のみ）。アンカー整合ゲートは全変種 `max|Δ| = 0.0`。

★**再現ゲート（6.41454）は未達（7.7921, Δ+1.3775）。配線バグではなく yiyu 入力の leak が原因**（[FINDINGS §7.1](FINDINGS.md)）。
2026-07-21 に **leak 設定（`ROGII_SURFACE_PRIOR_EXCLUDE_SELF=0`）を合わせると残差 0.0007 ft で yiyu の sg_prop を再現**でき、
**実装は忠実だと確定**した。6.41454 は今後もゲートとして使えないし、使ってはならない。

⚠ **v4 の fold2 は best_iter=3995 / n_estimators=4000 で上限に張り付いた**（§7-5 が予告した罠に実際に当たった）。
→ ★**この懸念は §4.10 の固定 n_estimators 再走で REFUTED**（学習量を完全に揃えても差は −0.4006 と拡大した）。

★結果の解釈は [FINDINGS.md §6](FINDINGS.md) を参照。

### 4.10 ★ModelB 773井フル 固定 n_estimators 再走（留保2 の検証、2026-07-21）

`train_modelb.py --n-estimators 1200 --early-stopping 0` で 4変種を再走。**全変種で学習量が完全一致**（5/5 fold が
`best_iteration=1200` に到達＝"hit num_boost_round" 警告）。

| 変種 | 列数 | 固定1200 RMSE | ES版 RMSE | 過学習ペナルティ | fold別 RMSE | 所要 | ピークRSS |
|---|---:|---:|---:|---:|---|---:|---:|
| v2repro | 329 | 7.789568 | 7.792076 | −0.0025 | 6.906/7.830/7.297/8.115/8.678 | — | — |
| v3base | 329 | 7.629313 | 7.592170 | +0.0371 | 6.978/7.420/7.283/7.887/8.488 | 2110.7s | 9.27GB |
| **v4** | **368** | **7.228682** | 7.216337 | +0.0123 | 6.749/7.116/7.018/7.276/7.931 | 2304.0s | 8.03GB |
| ablation | 296 | 8.136881 | 7.666629 | **+0.4703** | 7.120/8.105/7.741/8.539/9.048 | — | — |

- **主A/B（v4 − v3base）= −0.400631**、5/5 fold で v4 勝ち（−0.229〜−0.611）。ES版の −0.3758 より**拡大**
- ★**ablation だけ ES best_iter が全 fold 1200 未満**（295/197/424/453/100）なので固定1200 は最適点の 3〜12倍まで過学習させる。
  **副A/B（⑦a）を固定1200 で読むと +0.4331 の非対称ペナルティで交絡する**（FINDINGS §6.4）
- `es_probe.py` で v3base fold2 を ES 無効・4000本走らせた結果: `global_best_iter=177 / global_best_rmse=7.388641 /
  premature_stop_cost=0.0`（厳密にゼロ）。**177 は真の大域最小**で premature stop ではなかった
- ⚠ **ablation と v2repro の固定1200 run は同時実行された**（RAM 16GB に2プロセス、fold 時間が単独 ~420s → ~1000s、
  swapout 観測）。`num_threads=6` / seed 固定なのでスコアへの影響は無いはずだが、**単独再走との bit 一致は未検証**
- ★**固定1200 の絶対値は他 exp の CV と並べてはならない別系列。**採否判断に使うのは ES版のペア（7.5922 vs 7.2163）

出力: `artifacts/modelb/{v3base,v4,ablation_no_warpsg,v2repro}_full773_fixed1200/`（ES版のディレクトリは未上書き）、
`artifacts/diag/es_probe/v3base_fold2/{result.json,val_curve.csv}`、`artifacts/final/significance_fixed.{json,csv}` + PNG 4枚。

---

## 5. ブロッカーと解消に必要なもの

★**2026-07-20 時点で 1〜3・5 は解消、4 は「未達だが原因特定済で解釈可能」に格下げ。本 exp の中心は完走した。**

| # | ブロッカー | 状態 | 顛末 |
|---|---|---|---|
| 1 | `Xy.parquet` 未生成（約3.4GB） | 🟢 **解消** | `build_full249_features.py` は**書く必要が無かった**。exp242 が `EXP/exp242/artifacts/full/Xy.parquet`（3.06GB / 3,783,989行×252列 / 2026-07-16 生成, 9184s）を持っており、sg パイプラインが要求する列（`last_tvt`/`frac`/`md_since`/`ext_*`/`pf_ancc_d`/`beam_*`/`sc_ens_d`/`*_proj_d`）が**全て揃っていた** |
| 2 | sidecar 4本が 773井フル未生成 | 🟢 **解消** | 4本とも `degraded=false` で完走（§4.8）。実測 44分（推定56分より速い） |
| 3 | 軽量パスの列が縮退 | 🟢 **解消** | ①が実データだったため縮退せず。`cal_proj_d`/`noc_proj_d` も埋まっている |
| 4 | ModelB-v2 CV 6.41454 の再現が未達 | 🟢 **原因確定（数値ゲートは恒久的に到達不能）** | got 7.7921（Δ+1.3775）。**配線バグではなく yiyu 入力の leak**。2026-07-21 に **leak 設定を合わせて残差 0.0007 ft で再現**し、我々の実装が忠実だと確定（FINDINGS §7.1）。★**honest 対応値 7.7921 を基準にすれば A/B は解釈可能。6.41454 に合わせにいってはならない** |
| 5 | stage 0/1 の runner 未実装 | 🟢 **解消** | 専用 runner は書かず `train_modelb.py --features {ablation,v4}` で実施 |
| 6 | KEEP が `head(24)` ハードコード | 🟡 **コードは未変更だが論点は解消** | `ROGII_SGPATH_DIVERSE_TOPK` は**このアセット版に存在しない**（`sg_path_online_lib.py:582` の `head(24)` リテラル）。30井 A/B で KEEP **24→60 は −0.0116 の WASH**＝レバーでないと実測で確定（FINDINGS §7.1） |
| 7 | early stopping が不安定（留保2） | 🟢 **REFUTED** | `--early-stopping 0` を追加し 4変種を固定1200 で再走（§4.10）。学習量を完全に揃えても主A/B は −0.4006 と拡大。`es_probe` で `premature_stop_cost=0.0` も確定 |
| 8 | bootstrap 検定 未実施（留保3） | 🟢 **解消** | `significance_fixed.py` で n=10000 × 4比較 × 3指標を実施（FINDINGS §6.2/§6.4/§6.5） |

### 5.0 16GB マシンで通すために必要だった `train_modelb.py` の改修

`--smoke` では出なかった問題。**368列 × 3,783,989行 = 5.0GB** を扱うため:

1. 特徴行列を **C-order の memmap** 化。★F-order だと fancy index + `ascontiguousarray` で 8GB の二重コピーが発生し 16GB 機では確実に落ちる
2. sklearn API を `lgb.Dataset(free_raw_data=True)` + `lgb.train` に置換、`work` を学習前に完全解放
3. `lgb.Dataset(params=...)` を明示（未指定だと `Cannot change max_bin after constructed Dataset handle` で落ちる）
4. fold ごとに `oof_partial.npy` / `summary_partial.csv` を保存（再開可能）、終了時に 5GB スクラッチを削除
5. `feature_importances.csv` に gain / split の**両方**を出力（従来 split のみ＝族別 gain 分析ができなかった）

結果ピーク RSS は 8.4〜9.7GB に収まった（事前推定「12-14GB で余裕なし」より良い）。

### 5.1 解消済みのブロッカー（記録）

- ~~`sg_selector_models/et.joblib` が sklearn 1.8/1.9 でロード不能~~ → **解消**。joblib を解凍して `sklearn_version = 1.3.2` を確認。sklearn ≥1.6 は fit 時に `_fill_dtype = X.dtype` を保存し transform で読むが、1.3.2 の pickle にこれが無い。lib は `AttributeError` を握り潰して **ET を skip し LGB 単独の `tab_score` で続行**していた（証拠は print のみ）。`_fill_dtype` は fit 時の `X.dtype` のみで、数値パイプラインでは `statistics_.dtype` に等しく完全に復元可能。`_install_simpleimputer_shim()` が既存フック経由で backfill する（yiyu の lib は無改変）。ET が動作: `et.joblib mean=0.2429 std=0.3851` / `lgb mean=0.2240 std=0.3647`。**旧 sklearn の venv は不要。**
- ~~`arms.py` が使われていなかった~~ → **解消**。`load_arms()` が存在しない API（`load_aligned`/`load`/`load_arms`）を探して常にフォールバックへ落ち、「arms.py が見つからない」と偽の理由を print していた。実 API（`load_yiyu_pack`/`load_our_arms`）へ配線し、**フォールバックとの等価ゲート**を併設。そのゲートが即座に `full249` の `max|Δ| 0.79 ft` を検出した（hmm/warp/target/last_tvt は全て 0.0）。既知の exp242移植 vs yiyu LightGBM 実行系差。`--full249-source {yiyu,exp242}` を追加し**既定 yiyu**（下流のゲート/特徴が yiyu 側で組まれているため）。両ソースで全 RMSE が小数4桁まで一致することを確認済。

---

## 6. 773井フル実行の推定所要時間

### 実測に基づくもの

`build_sidecars.py --mode sgmember --workers 6` を n=12/40/100 で実測 → 18.4 / 46.9 / 109.2 s。**高い線形性**（限界コスト 1.03 s/well、固定費 約6s）。

| 処理 | 推定 | 根拠 |
|---|---|---|
| sidecar 1アンカー（sgmember） | **約13.5分** | 773 × 1.03 + 固定費 ≈ 800s（実測外挿） |
| sidecar 1アンカー（sg のみ） | 約10分 | 同上 |
| **sidecar 3アンカー（exp249+warp+hmm）** | **約40〜45分** | 同上 |

★README §4 が懸念する「sg pass 2→3本で推論時間 +50%」は、**ローカル CV では非問題**（3本目は約14分の追加）。
Kaggle は 4コア（ローカルは 6 並列）なので約1.5倍 → 3パスで約1時間。**9時間制限には十分収まる**（ただしカーネル側での実測は未実施）。

### ★2026-07-20 実測（推定を置き換え）

| 処理 | **実測** | 事前推定 | 判定 |
|---|---:|---:|---|
| sidecar 1アンカー（sgmember） | **12.7分** | 13.5分 | ほぼ的中 |
| sidecar 1アンカー（sg のみ） | **9.4分** | 10分 | ほぼ的中 |
| sidecar 4アンカー合計 | **約44分** | 40〜45分(3本) | 的中 |
| `Xy.parquet` 生成 | **0分**（exp242 の既存物を再利用） | 2.5h | ★**不要だった** |
| `train_modelb.py` 実データ 1構成 | **17〜43分**（ablation 16.6 / v2repro 38.0 / v3base 39.1 / v4 42.6） | 6〜12h | ★**推定が1桁悪い方に外れていた** |
| ピーク RSS（学習） | **8.4〜9.7GB** | 12-14GB | 改修（§5.0）で収まった |
| cross 特徴生成 | 数秒 | 数秒 | 的中 |
| `final_integration.py`（150セル） | 650.9s | — | — |

★**「実データ学習に 6〜12h」という推定は 1桁外れていた**（実際は 40分弱）。
本 exp 全体（sidecar 4本 + 学習4変種 + 統合行列）は**約3.5時間**で完了しており、
「重いから諦める」判断をしなくてよかった。**推定が高すぎて着手が遅れることのコストに注意。**

---

## 7. 実装中に判明した罠（他の作業でも踏む）

1. **CSV を pandas 経由で列抜きするとバイト一致しない。** C パーサ（既定 `float_precision='high'`）が round-trip 保証を持たず、`95.60000000000001` を 1ulp ずれた double に読み `95.6` と書き戻す。厄介なのは **`float_precision='round_trip'` を指定しても `np.abs(a-b).max()` が 0.0 と出る**点で、数値ゲートでは検出不能（バイト比較で初めて露見）。→ `prep_pseudo_root.py` は `csv` モジュールの逐語コピーに変更済。他所で CSV を経由する場合も同じ罠がある。
2. **「既存 cross は 11列」は誤り。yiyu の実装は 17列。** 11 は `abs_*`/`blend*`/`src_stack_*` だけを数えた部分集合で、タスク仕様と README §4 が同じ誤りを持つ。`249+17+29+17+17=329` と整合するのは 17。
3. **ModelB の join key が無い**（yiyu は `concat(axis=1)` のみ）ので行順不整合が無言で通る。`train_modelb.py` は `sg_base_d ≈ anchor` 等の恒等ゲートを既定で例外にしてある。
4. `blend035 = 0.65·sg + 0.35·warp_sg` の係数は **WARP35 由来のハードコード**で、アンカーが exp249 になる v3/v4 では意味論的な残骸（yiyu 仕様のまま踏襲。刈るなら `--drop-cols 'blend035_*'`）。
5. `best_iteration >= n_estimators` に達した fold は警告を出す。yiyu 実測で fold2 が 3925/4000 と上限寸前で、列を +39 足す v4 で当たる可能性がある（当たると v2↔v4 が同一条件比較でなくなる）。→ ★**実際に当たったが、固定 n_estimators 再走で結論は不変だった**（§4.10）。なお cap を 4000→上げても v4 fold2 は −0.003 しか動かない。
6. **設計書 §8 の実行順（0,1,2,3）は実行可能性と逆順。** 安い stage 2/3 のみが前提充足。`run_all.py` の既定は安い順（2,3,0,1）で、`--design-order` で §8 順も選べる。
7. `well_caches.pkl` の unpickle が numpy DeprecationWarning（`numpy.core.numeric` → `numpy._core`）を出す。無害だが numpy が private namespace を消したら壊れる。
8. zsh は `$VAR` を単語分割しない。コマンドを変数にまとめて渡す場合は `${=VAR}`。
9. ★**固定 n_estimators は「学習量を揃える」ための道具だが、それ自体が新しい交絡を作る。** 最適 best_iter が変種間で桁違いに違うとき（本 exp では 100〜3995）、固定値は**最適点から遠い変種だけを不当に罰する**（ablation は +0.470、v4 は +0.012）。**主A/B と副A/B で妥当なプロトコルが違いうる**ので、両プロトコルを併走させて突合せること。
10. ★**`_entropy_norm` のように値域が clip されている量に対する閾値は dead code になりうる。** `clip(x, 0, 1) <= 1.01` は恒真。ゲートを「効いているはず」と仮定せず、**発火率（`applied/total`）を必ずログして確認**すること（本 exp では 773/773 で全条件ノーオペと判明）。
11. ★**スカラー倍にすぎないノブを「レバー」と誤認するな。** sg の α は move の純スカラー倍（`move(α)=move(0.64)×α/0.64` が corr=1.0000000000）で、下げれば診断 RMSE は良くなるが下流に渡る情報量は変わらない。**ノブを振る前に、それが出力の何を変えるのかを恒等式で確かめる。**
