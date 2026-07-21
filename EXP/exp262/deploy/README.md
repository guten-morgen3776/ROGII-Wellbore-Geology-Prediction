# exp262 — ModelB v4 単体（direct）提出物

**状態: アップロード可能**（2026-07-21。e207/e229 とも 20井 smoke 完走・整合確認済）

full249 + WARP + HMM(exp224) → **exp249 anchor** → sg/member/warp_sg/**hmm_sg** path
→ cross(warp+hmm 38列) → **ModelB v4(368特徴)** → **direct**: `tvt = last_tvt + v4_drift` → `submission.csv`。
PairGate/Scheme2 ゲートは通さない（= v4 単体 direct）。e207 版と e229 版の2本。

**773井 honest CV**: v4(e207) = **7.3204** / v4(e229) = **7.2163**
⑦b HMM sg pass の効果 = v3base 比 **−0.233（P=1.000, 5/5 fold, 95%CI [−0.346, −0.122]）**。詳細 → [../SUMMARY.md](../SUMMARY.md)

★**yiyu の CV値（modelb_v2 6.4145 等）や LB 6.012 とは比較不能。**
向こうは surface prior 自井leak + WARP ensemble-replay 込み。honest 同士でしか優劣を言えない。

## 成果物

| ファイル | 用途 |
|---|---|
| `submission_exp262_v4_e207.ipynb` | 提出ノート（WARP e207 = `warp_raw_bundle.pt`） |
| `submission_exp262_v4_e229.ipynb` | 提出ノート（WARP e229 = `warp_multiseed_bundle.pt`, 3seed×5fold=15モデル平均） |
| `datasets/rogii-exp262-v4-e207-assets.zip` (108MB) | e207 版が使う全資産（自己完結） |
| `datasets/rogii-exp262-v4-e229-assets.zip` (125MB) | e229 版が使う全資産（自己完結） |
| `infer_modelb_v4.py` | エンジン本体（ノートはこれを埋め込む）。`--verify-cross` でローカル cross 検証 |
| `build_submission_nb.py` | `infer_modelb_v4.py` → 2ノート生成器（★エンジンを編集したら必ず再実行） |

## アタッチ手順（Kaggle）

**2つ attach するだけ**（ノート先頭 markdown セルにも明記）:

1. コンペデータ `rogii-wellbore-geology-prediction` → `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
2. `rogii-exp262-v4-{variant}-assets`（下の zip をデータセット化）→ `/kaggle/input/rogii-exp262-v4-{variant}-assets`

★**dataset の slug を上記名に合わせること**（CONFIG セルがこのパスを見に行く）。

データセット化の例（`dataset-metadata.json` の `KAGGLE_USERNAME` を自分のユーザ名に置換）:
```bash
cd datasets/rogii-exp262-v4-e207-assets
#  id を "<自分>/rogii-exp262-v4-e207-assets" に直してから:
kaggle datasets create -p . -r zip
```

### 実行設定

- **Accelerator: GPU 推奨**（HMM は numba.cuda 融合カーネル。無ければ torch/CPU フォールバックで動くが遅い）
- Internet: OFF（ネット不要）
- Run All → `/kaggle/working/submission.csv`

先頭 CONFIG セルが全パスを `OK` / `⚠ MISSING` で print する。**パスは CONFIG セル1箇所に集約**してあるので
（自動探索 glob は不使用）、MISSING が出たらそこだけ直せばよい。

---

## ★ ローカル検証の実測（2026-07-21）

pseudo_root（train 773井を test 形式に変換）の先頭 **20井**で、e207/e229 とも**完走**（各 ~19分, exit 0）。

| 検証項目 | e207 | e229 |
|---|---|---|
| パイプライン完走 | ✅ | ✅ |
| WARP bundle ロード | ✅ | ✅ `n_models=15` |
| **ET selector 読み込み** | ✅ | ✅ |
| hmm_sg pass 動作 | ✅ `base_source=hmm_base_d` | ✅ |
| cross 生成 | ✅ 38列 (with hmm) | ✅ |
| **368特徴 過不足なし** | ✅ `feature_missing_count=0` | ✅ |
| ModelB v4 5fold predict | ✅ | ✅ |
| submission.csv 出力 | ✅ 91,246行 | ✅ |
| **corr(deploy drift, CV OOF drift)** | **0.9240** | **0.9232** |

★**corr 0.92 が deploy 配線の正しさの証拠**（deploy と CV が同じものを計算している）。

★同 smoke の RMSE（deploy 2.69）は**性能指標ではない**。pseudo_root の test 井は train 井そのもので
全モデルが in-sample 予測になるため。**本番の未知 test では CV OOF 相当（7.32）になる。**

### ★ ET selector の shim（重要な修正）

`et.joblib` は sklearn 1.3.2 産で、新しい sklearn では
`AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'` で落ち、
ライブラリが **ET を silent skip して LGB 単独スコア**になる（= 学習時と別物）。

`_install_simpleimputer_shim()` を deploy にも入れて解決済み（学習側 `build_sidecars.py` と同一実装）。
3つの sg pass すべてで ET が読まれることを実測確認:

```
[shim] SimpleImputer._fill_dtype を 1 個補完 (sklearn1.3.2 pickle 互換)
[sg-selector] et.joblib        mean=0.273365 std=0.400360
[sg-selector] lgb_selector.txt mean=0.260980 std=0.391767
```

**Kaggle の sklearn も新しいので、この shim が無いと同じ問題が起きる。**

---

## e207 と e229 の違い

| | e207（**推奨**） | e229 |
|---|---|---|
| WARP 実体 | exp207 raw 単一seed 5fold | exp229 idea5 S=3 multi-seed（15モデル） |
| bundle | `warp_raw_bundle.pt` (9.6MB) | `warp_multiseed_bundle.pt` (29MB) |
| WARP 単体 honest CV | 11.3089 | 10.8941 |
| exp249 アンカー | **7.4831** | 7.5343 |
| v4 honest CV | 7.3204 | **7.2163** |

★**e207 が本命**。deploy が本来読む bundle は exp207 単一seed であり、
exp229 は単体こそ良いが **blend で負ける**（multi-seed 平均が脱相関を殺す）。
e229 の v4 CV 7.2163 が良く見えるのは leaky 寄りの WARP で嵩上げされているため。
両方出すのは「WARP 実体の違いが LB でどう出るか」を測るため。

---

## Kaggle 実行で初めて確認できること（未検証・正直に列挙）

1. **本番 test（public 52 + private 148 井）での完走**と 9時間以内か
   - 見積り根拠: yiyu の同型カーネル（sg pass 2本 + PairGate）が既に Kaggle で完走し LB 6.012 を出している。
     我々の差分は **hmm_sg pass 1本の追加**（20井で 4.3秒 → 200井で ~45秒）と **PairGate 削除**（短縮）。
     よって yiyu と同等かむしろ軽い。
   - ローカル 20井 = 1133秒。大半が imputer 構築（train 773井から・固定コスト）+ full249 特徴生成。
2. **HMM の numba.cuda 融合カーネルが Kaggle GPU で動くか**
   （ローカルは CUDA 無しのため torch/CPU フォールバック経路のみ検証済）
3. **実 test 井での予測分布**（pseudo_root は train 井なので分布が違う）

---

## zip 内構造（CONFIG の `ASSETS / "..."` と一致確認済）

```
full249/      public_xgb_train19_source.py, feature_columns.json(249), manifest.json, models/fold{1-5}.txt
memberpath/   sg_path_online_lib.py, member_path_online_lib.py, live_v2_candidate_generator.py,
              strong_base_online_lib.py, rawpfmean_strong_base_kernel.py, public_xgb_train19_source.py,
              sg_selector_models/et.joblib, sg_selector_lgb/lgb_selector.txt,
              member_selector_online_common_lgb.txt, *feature_columns.json, manifest.json, final_lgb_member_folds/
modelb_v4/    features.json(368), model_fold{1-5}.txt
warp/         deploy_warp.py, warp_raw_bundle.pt   (e229版は warp_multiseed_bundle.pt)
cross/        build_cross_features.py
dataset-metadata.json
```

## ローカルでの再実行

```bash
cd EXP/exp262/deploy
# ★torch/numba/lightgbm が揃うのは python 3.12.8（3.13.0 には torch/numba が無い）
WARP_VARIANT=e207 ROGII_MAX_TEST_WELLS=20 ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1 \
  PYTORCH_ENABLE_MPS_FALLBACK=1 ~/.pyenv/versions/3.12.8/bin/python3 infer_modelb_v4.py
```

- `ROGII_MAX_TEST_WELLS=0` で全井（pseudo_root なら 773井）
- `WARP_VARIANT=e229` で e229 版
- ★`infer_modelb_v4.py` を編集したら**必ず `build_submission_nb.py` を再実行**して .ipynb を作り直すこと
