# exp255 — Scheme2 保守ゲートのアンカーを exp249(3-arm)に差し替え

## ★★結果(2026-07-18 提出) = public LB **6.412** = team 最良更新

| 提出 | public LB | vs 基準 |
|---|---:|---|
| exp249 単独(3-arm blend) | 6.558 | — |
| **★★exp255(exp249 アンカー × Scheme2 保守ゲート4候補)** | **6.412** | **−0.146** |

**team 最良更新**: [[exp249]] 6.558 から **−0.146**、旧 team 最良 [[exp236]] 6.775 からも **−0.363**。

★**仮説どおり**: ゲートは LOWO で 59.9% の井が非発火=出力がアンカーそのもの → アンカーを 6.558 級に替えると
多数派が丸ごと持ち上がる(効果A)。残り 40.1% の発火井の capped move(効果B)が [[exp248]] 型で public 良い井を
壊す懸念は**杞憂で、(A)+(B) の純和が −0.146 の改善**。yiyu_ Scheme2 の「full249 を既定に、候補は private-safe な
証拠で自分を証明せよ・勝っても move は 0.70×±6ft に制限」という保守設計が、**より強いアンカー(exp249)の上でも
downside を出さず upside だけ乗せた**ことの実証。★重み探索・発火閾値調整はまだ何もしていないので伸び代が残る。

## 背景 / 受領物

チームメイト(yiyu_)から受領した提出カーネルが 2 本ある。

- **元 Scheme2**(`yiyu_/scheme2_full249_conservative_gate_20260716/`): full249 を既定アンカーとし、
  4 候補(`sg_prop`/`upf_level`/`upf_sg_modelb`/`full249`)を **private-safe な保守ゲート**で比較。
  発火時のみ `move = 0.70*clip(cand-anchor, ±6ft)`。**public LB 6.858**。
- **exp255 warp35 版**([rogii-exp2-scheme2-warp35-modelb-v001.py](rogii-exp2-scheme2-warp35-modelb-v001.py)):
  上記の派生。アンカーを **warp35 = 0.65*full249 + 0.35*WARP** に差し替え、候補プールに
  **modelb_v2**(member-path 由来, 単体 CV 6.41)を追加した 5 候補版。ゲート本体は Scheme2 厳密のまま。

## 施策(本 exp)

**ゲートの既定アンカーを exp249 の 3-arm ブレンドに差し替える。** 変えるのは「アンカーの中身」1 点だけ。

```
旧(warp35)  gate_anchor = 0.65*full249 + 0.35*WARP
新(exp249)  gate_anchor = 0.60*full249 + 0.20*WARP + 0.20*HMM   ← [[exp249]] public LB 6.558 の実物比率
```

### なぜ効く見込みか

- ゲートは **LOWO で 59.9% の井が非発火**(`applied fraction 0.4010`)= 出力がアンカーそのもの。
  アンカーを 6.86 級 → **exp249(6.558 級)** に替えれば、その多数派が丸ごと持ち上がる = 単一変更の最大レバー。
- 残り 40.1% の発火井は `anchor + 0.70*clip(cand-anchor, ±6ft)`。move の向きが exp249 基準に変わるため
  ここは **±どちらもあり得る**(exp249 が既に候補より良い井では move が壊す = [[exp248-uk-family-as-gbdt-feature-kills-public]] 型の非転移リスク)。
  → **提出前に honest CV / private-148 軸で発火の是非を測る**。CV で負けるなら `GATE_MARGIN` を上げるか候補を絞る。

### 設計上の判断

1. ★**WARP 二重計上を避ける**: exp249 は WARP を 0.20 で内包する。warp35 混合(0.35*WARP)は**やめて**
   exp249 ブレンドで置換 → WARP は一度だけ登場。WARP アーティファクト(`deploy_warp.py`+`warp_raw_bundle.pt`)は
   warp35 版と**同一物**(= ユーザ提供の exp207 raw)なので、既存の `predict_warp_drift` をそのまま流用。
2. **HMM は学習済み重み不要**([[exp223]]/[[exp224]] の物理スムーサ)。各井自己完結・新規アタッチ不要。
   実装は exp224 `hmm2_gpu.py`+`hmm2_cuda.py` を**カーネルに inline**([[exp249]] と同一手順)。
   [[exp235]] の batched 初期 rate 事前バグ修正済み(`S["rates"].astype(np.float64)`)を assert で担保。
3. **GPU**: HMM は numba.cuda。元 Scheme2 の `kernel-metadata.json` が既に `enable_gpu:true` なので
   **accelerator 変更不要**。GPU/HMM が使えない環境では `ROGII_HMM_STRICT=0` で persistence(drift_hmm=0)フォールバック。
4. ★**B案(採用): modelb_v2 候補を外した 4候補**(sg_prop / upf_level / upf_sg_modelb / full249)。
   理由: modelb_v2 は member-path/ModelB-v2 データセット(teammate 資産)を要するが**手元に無い**ため。
   核心アイデア(exp249 アンカー差替)は modelb_v2 無しで成立し、**必要アセットは #1-6 のみ**(全て手元/Kaggle に揃う)。
   → 元 Scheme2 の 4候補ゲート + exp249 アンカーという最小構成。`predict_modelb_v2_drift` 等の def は dead code として残るが呼ばれない。

## 成果物

| ファイル | 内容 |
|---|---|
| [build_exp249anchor_kernel.py](build_exp249anchor_kernel.py) | ★ビルダ①。warp35 版 + exp224 HMM を合成し **modelb_v2 を除去(B案)** → 下記カーネル(.py)を生成。**手編集せずこれを編集→再実行** |
| [rogii-exp255-scheme2-exp249anchor-4cand-v001.py](rogii-exp255-scheme2-exp249anchor-4cand-v001.py) | ★生成カーネル(2208 行, .py)。exp249 アンカー・4候補版 |
| [build_ipynb.py](build_ipynb.py) | ★ビルダ②。上記 .py を Kaggle 提出用 .ipynb に変換(パス集約 config セル + アタッチ表を付与) |
| [submission_exp255_exp249anchor.ipynb](submission_exp255_exp249anchor.ipynb) | ★**Kaggle 提出用ノートブック**。cell0=アタッチ表 / cell1=🗂️パス設定(env で集約) / cell2=カーネル本体 |
| [rogii-exp2-scheme2-warp35-modelb-v001.py](rogii-exp2-scheme2-warp35-modelb-v001.py) | (受領)warp35 アンカー版 = ビルダ①の土台。不変 |

再生成(.py → .ipynb の順):

```bash
python3 EXP/exp255/build_exp249anchor_kernel.py   # .py カーネルを生成
python3 EXP/exp255/build_ipynb.py                 # .ipynb に変換
```

★**パス集約**: 全 finder は `ROGII_*_ASSET` / `DATA_DIR` の env override を第一候補にするので、.ipynb の
「🗂️ パス設定」セル1つで env を設定するだけでパスを完全制御できる(カーネル本体セルは編集不要)。
アタッチ名が違う時はこのセルだけ直す。GPU/HMM 無し環境は同セルの `ROGII_HMM_STRICT=0` で persistence フォールバック。

### アタッチが必要な外部データセット(生成カーネル) — B案は **6つ**

**HMM 用の新規アタッチは無し**(コード内蔵)。B案で **member-path / ModelB-v2 は不要**(手元に無い teammate 資産)。

| # | 用途 | Kaggle パス | 手元 | 必須 |
|---|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | input/(sample) | ✅ |
| 2 | public-train19 LGB 5fold(full249 特徴生成 source 含む) | `rogii-public-train19-lgb5fold-assets` | `yiyu_/scheme2.../assets/` | ✅ |
| 3 | full249+UPF-level LGB 5fold | `rogii-full249-upflevel-lgb5fold-assets-v001` | 同上 | ✅ |
| 4 | sg_path LGB 5fold + selector | `rogii-public-train19-sgpath-lgb5fold-assets` | 同上 | ✅ |
| 5 | UPF+sg_path ModelB | `rogii-upflevel-sgpath-modelb-assets-v001` | 同上 | ✅ |
| 6 | WARP(deploy_warp + bundle, = exp207 raw) | `rogii-warp-arm-v001` | `EXP/exp207/` | ✅ |

> #7 member-path(`rogii-online-common-memberpath-assets-v001`)/ #8 ModelB-v2(`rogii-modelb-v2-warpsg-assets-v001`)は
> **A案(5候補)専用で B案では不要**。手元に無いため B案を採用した。
| **Accelerator** | **GPU T4**(HMM numba.cuda。WARP は内部で CPU 強制) | ✅ |

## ローカル検証(2026-07-18)

アセットがローカルに無い + HMM は CUDA 必須のため、**Mac で可能な範囲**で検証:

- ✅ ビルダが 10 箇所の置換を全て一意適用(count!=1 なら停止)、`WARP_WEIGHT` 残存ゼロを assert
- ✅ `py_compile` PASS / モジュール import PASS(cuda.jit カーネルは GPU 無しでも定義成功・torch import OK)
- ✅ 全関数定義確認(`_prep`/`run_batch_cuda`/`predict_hmm_drift`/`_identity_pad_tables`/`_hmm_buckets`)
- ✅ **GPU 不要の `_prep` を input/test の sample 井で実行** → `S` は driver/bucket が使う全キー
  (`dm`/`em`/`ev_index`/`rates`/`r0`)を持ち、`em.shape=(3836,1502)`、`_hmm_buckets` も正常
- ⏳ **GPU 専用の `run_batch_cuda`(HMM 本体)と full CV は Kaggle 実行待ち**(Mac に CUDA 無し)

## 次手

1. **床の確認**: `ROGII_HMM_STRICT=1` で Kaggle 実行 → アンカー単体(発火無効相当の diag 確認)が
   [[exp249]] deploy 整合 CV 7.517 を再現するか(単位・id 整合・HMM 移植の健全性)。
2. **発火の是非**: honest CV で `exp249 単独 vs アンカー差替ゲート` を比較。(A)非発火の底上げ + (B)発火の±の純符号。
   [[exp236-public-lb-is-predictable-fixed-52-wells]] のアンカー方式で public LB を ±0.09 事前推定可。
3. 純増を確認してから提出。
