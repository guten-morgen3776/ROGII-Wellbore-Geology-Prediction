# exp285 deploy — T1 / U1 の提出物

[exp276](../../exp276/README.md) geo_v5na(773 geo CV 6.7735 / public LB **5.939** = team public 最良)の
**CNN-SDF 源**を [exp284](../../exp284/README.md) の 2版マップ平均に差し替えた提出 NB 2本。

| ファイル | variant | 列 | 773 geo CV(seed42 = 本NBのモデル) | 3seed 平均 / ens |
|---|---|--:|--:|---|
| `submission_exp285_t1_avg.ipynb` | **T1** | 411 | **6.7428** | 6.7403 / 6.7241 |
| `submission_exp285_u1_conf.ipynb` | **U1** | 415 | **6.7305** | 6.7136 / **6.6955** |
| (参考)exp276 geo_v5na | V0 | 411 | 6.7735 | 6.7807 / 6.7636 |

- **T1** = SDF 源だけを差し替え。**列集合は geo_v5na と順序込みで完全一致**(交絡ゼロ)。V0 比 **−0.040**(seed CI95[−0.068,−0.013])。
- **U1** = T1 + 生 sdf/seg マップ由来の confidence 4列。V0 比 **−0.067** / T1 比 −0.027。
  ★ただし**利得の 2/3 は「列が4本増えた」副作用**(対照 U0 との差 = −0.0095 は測定限界未満)。
  「confidence が効いた」とは書けない。詳細は [../README.md §7-6](../README.md)。

## アタッチ(5つ。#4/#5 が新規)

| # | データセット | Kaggle パス | 中身 |
|---|---|---|---|
| 1 | コンペ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | `test/` |
| 2 | `rogii-exp276-geo-assets`(既存) | `/kaggle/input/rogii-exp276-geo-assets` | `full249/ memberpath/ warp/ cross/` |
| 3 | `rogii-cnn-sdf-v31`(既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | `code/` + `weights/` |
| 4 | ★`rogii-cnn-sdf-v351`(**新規**) | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | `weights/`(code は #3 を使う) |
| 5 | ★`rogii-exp285-modelb`(**新規**) | `/kaggle/input/rogii-exp285-modelb` | `t1_avg/ u1_conf/` |

```bash
# #4 — wody_wody/kaggle_infer_v3.51/ をその階層で(約 314MB)
# #5 —
cd datasets/rogii-exp285-modelb
kaggle datasets create -p . -r zip     # dataset-metadata.json の id を自分のものに
```

**Accelerator: GPU(T4)** / ネット無効 / 出力 `/kaggle/working/submission.csv`。

## ★エンジンの変更点(exp276 `infer_geo_v5na.py` からの差分は3箇所だけ)

1. **`compute_sdf_drift` を 2バンドル化**。v3.1 と v3.51 の sdf/seg 場を **10モデル分平均 → argmin 復号**。
   学習側 `sdf_avg`(= マップ平均してから復号)と同じ手順の deploy 拡張
   (exp276 が 1版5fold を平均していたのと同型)。
   ★v3.1 と v3.51 は**推論 forward が byte 同一・アーキ config も一致**するので、
   **code は #3 を共用し、#4 は weights だけ**でよい(`strict=True` で load できることを実行時 assert)。
2. **confidence 4列**(U1 のみ)。`sdf_conf_seg_peak` / `_seg_ent` / `_ver_gap` / `_seg_npeak`。
3. **variant 切替**(`EXP285_VARIANT=t1|u1`)と ModelB 資産の差し替え。

### ★confidence の deploy レシピ(ここが唯一の非自明な設計判断)

学習時の confidence は「**その井を見ていない fold 1本**」のマップ統計。deploy には honest fold が無い。
2案を実測で比較した([check_conf_deploy_recipe.py](../check_conf_deploy_recipe.py) /
[check_conf_fold_leak.py](../check_conf_fold_leak.py)):

- (a) **10モデル平均マップから統計を取る** → ピークが鈍り分布が変わる。ver_gap は学習 3.03 に対し **0.95**。
- (b) ★**fold 対ごとに統計を作って 5個平均** → 採用。

学習井で (b) を回すと ver_gap 2.07 と過小に出るが、これは**交絡**である:
学習井は 5 fold 中 **4本がその井を train で見ている**ので不一致が縮む(**leaky/honest 比 = 0.604** を実測)。
test 井は全 fold が未知なので、(b) は学習分布(honest)を再現する。
実際に deploy スモークで **seg_peak 0.864(学習 0.847)/ ver_gap 2.31** と近い値が出ている。
★残る不一致は **sd が圧縮される**こと(5個平均のぶん)。安全側のズレだが、U1 の情報寄与が
もともと測定限界未満なので実害は小さい。

## 検証済み(ローカル end-to-end、2026-07-29)

| 検証 | T1 | U1 |
|---|---|---|
| **生成 NB をそのまま実行**(`build_config` スタブ経路込み) | ✅ | ✅ |
| CONFIG 全13資産 解決 | ✅ | ✅ |
| SDF 2バンドル(`bundles=2 folds=5+5`) | ✅ | ✅ |
| SDF drift 欠損 | ✅ 0/9850 (0.00%) | ✅ 0/9850 |
| confidence 4列 欠損 | — | ✅ 0 |
| cross 63列 / feature_missing | ✅ 0 | ✅ 0 |
| 最終列数 | ✅ 411 | ✅ 415 |
| `submission.csv` | ✅ 9850行/2井 `id,tvt` | ✅ 同 |

**予測の差(同一2井、同一 id)**:

| 比較 | RMS 差 | 最大差 |
|---|--:|--:|
| exp276 geo_v5na vs **T1** | 0.5514 ft | 1.976 |
| exp276 geo_v5na vs **U1** | 0.5676 ft | 2.244 |
| T1 vs U1 | 0.1579 ft | 0.628 |

差し替えが実際に効いており、T1↔U1 の差が V0↔T1 より小さいのも CV の大小関係と整合。

## ★留意

- **public LB の上振れは期待しない**。アーム単体ですら CV −0.575 が LB +0.071(転移率 0%、ユーザ実測)。
  スタック経由の実効露出はさらに小さく CV 差は −0.040。事前登録の予測区間 **Δ_LB ∈ [−0.25, +0.10]**、点予測はしない。
  private 選定は 773 CV 基準([[exp175]])なので **private には実利がある**。
- **seed は 42 の1本**(exp276/exp283 の提出慣行に合わせた)。3seed アンサンブルにすると CV は
  さらに **−0.017**(T1 6.7241 / U1 6.6955)良くなるが、`predict_lgb` が 5モデル固定 assert なので
  `len(models) % 5 != 0` に緩める 1行改修が要る。**multi-seed は LB に転移する**ことが分かっている
  ([[multiseed-transfers-to-lb-architecture-noise-does-not]])ので、枠が余るなら試す価値がある。
- SDF が 2バンドルになったぶん **SDF 部分の推論時間が 2倍**(ユーザ実測で数分。全体では支配的でない)。
- 提出したら [docs/cv_lb_scores.md](../../../docs/cv_lb_scores.md) の**最終行の直後**に追記すること。

## 再生成

```bash
cd EXP/exp285/deploy
python3 build_nb.py          # infer_exp285.py を編集したら必ず再実行
# ローカル検証(2井スモーク)
ROGII_MAX_TEST_WELLS=2 ../../exp008/.venv/bin/python /tmp/run_nb.py submission_exp285_t1_avg.ipynb
```
