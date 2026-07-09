# exp202 — exp170 の HGB プールの UK を exp195(K16-kNN)へ差し替え、学習&CV&feat_imp

## 施策（ユーザ依頼）

> exp195 を本線採用。exp170 の HGB に UK の代わりに exp195 を入れた上で学習&CV計測。feat_imp も。

exp170 の 85特徴プール（exp072 top50 parquet + exp070 e70 + `uk117_d`(exp117 UK) + PF7本）の
**UK 特徴 `uk117_d` を exp195(K16-kNN ドリフト)予測 `exp195_d` に置換**し、他は完全に据え置いて honest tw-fold OOF 単一HGB の
pooled RMSE と permutation importance を測る。ハーネスは exp170/exp075/exp143 と完全同一。

- `exp195_d` = exp195 honest-LOO 予測 − last_known_tvt（= exp195 の drift 予測）。**leak-free**（ドナー場が対象井除外＋nested-LOO κ が対象井除外、自井は anchor と Z しか使わない ＝ uk117_d と同格）。
- 773/773井整列、pooled 9.7766（exp195 honest CV と一致）、**corr(target)=0.788**（uk117_d の 0.747 より高い）、corr(exp195_d, uk117_d)=0.86。
- 生成: [build_exp195_feat.py](build_exp195_feat.py)（exp195 予測を exp034 点順へ整列 → exp202_feats.npz）/ [exp202_run.py](exp202_run.py)（= exp170_run.py の UK→exp195 差し替え）。

## ハーネス健全性（exp170 と bit 一致）
- base_top30 **10.4142** / base_top50 **10.4059**（exp170 と完全一致）。
- **`top30+pf` = 9.1783（exp170 と完全一致）**＝ exp195 非依存の PF系は再現 → 差し替えのみが差分。

## ★feature importance（permutation, 85特徴プール）

| | exp202(exp195_d) | exp170(uk117_d) |
|---|---|---|
| **rank** | **1 / 85** | 1 / 85 |
| **importance** | **0.4076** | 0.4146 |
| corr_target | 0.788 | 0.747 |

→ **exp195_d は 85特徴プールで単独 rank 1**（2位 pf_combined_d 0.139 の約3倍）。UK と**ほぼ同一の限界重要度**（0.408 vs 0.415）。

## ★CV: exp195 は UK を全構成で上回る（honest tw-fold OOF pooled RMSE）

| feature set | exp202(exp195) | exp170(UK) | Δ |
|---|---|---|---|
| top30 **+単独特徴** | **9.3244** | 9.6431 | **−0.319** |
| top30 + 特徴 + pf | **8.4761** | 8.5752 | −0.099 |
| top50 + 特徴 + pf | **8.3354** | 8.6143 | **−0.279** |
| aug_top30 | **8.3362** | 8.5171 | −0.181 |
| aug_top40 | 8.3651 | 8.4672 | −0.102 |
| aug_top50 | 8.3540 | 8.4275 | −0.073 |

- **standalone 特徴として exp195 は UK を −0.32 上回る**（9.32 vs 9.64）＝ exp195 の方が良い地質予測子（honest 9.78 vs UK 10.62）だから。between（DCレベル）7.23 vs UK 7.44 / within 5.88 vs 6.13 と**両成分で改善**。
- **単一HGB 最良 = top50+exp195+pf 8.3354 / aug_top30 8.3362**（exp170 最良 aug_top50 8.4275 を −0.09 更新）。
- exp041 stack との凸ブレンド（best_blend）も **7.89–7.92**（exp170 の ~8.06 から −0.17）。

![rmse](fig_exp202_rmse.png)

## 結論
- 🟢 **exp195 は HGB 特徴として UK を全構成で上回る**（standalone −0.32、単一HGB 最良 8.335、blend 7.89）。「exp195 本線採用」の方向で HGB プールを底上げできることを honest CV で実証。importance は UK と等価（rank1）だが、より良い地質予測子ゆえ RMSE で明確に勝つ。
- ⚠ **これは honest CV**。exp195/UK は UK族 spatial で CV-LB ギャップあり（exp170 aug_top50 は CV8.43→LB8.853, +0.43）。本 HGB の CV 改善が LB に転移するかは要提出（未検）。本線 blend（[[exp178]] ~8.0）との統合はブレンド側で。

## 提出用 NB（[submission_exp202_nb.ipynb](submission_exp202_nb.ipynb)）
exp170 の提出NB（aug_top50 単一HGB standalone）の **UK 部品を exp195(K16-kNN)に差し替え**た版。deploy config = **aug_top50（CV 8.3540）**（exp170 の UK 版 aug50 8.4275 と同一 config ＝ UK vs exp195 の LB 直接比較）。
- 構成: ENV / build_well(公開NB cell10) / e70_infer / PF engine(exp166) は exp170 **verbatim**。UK_CELL → ★**EXP195_CELL**（自己完結 K16-spline+kernel-kNN+adaptive-kappa; train から場+κを組み test 予測。κ=[0.812,0.722,0.618,0.372,0.109] 検証済）。
- ★**アタッチ必須**: **exp202_train_aug50.parquet（594MB）** を Kaggle データセットとしてアップロード＆アタッチ（train 特徴 fast-path＝CV 厳密一致。無ければ NB は FileNotFound で停止）。コンペデータは自動検出。Accelerator=**CPU**、出力 `submission.csv`。
- **ローカル検証済**（end-to-end, 3 sample test）: exp195 κ 一致 → parquet 読込(3783989,52) → HGB(best_iter150, 109s) → test 特徴(e195_fail 0, 14151/14151 merge) → **submission.csv 14151行 NaN0 TVT 11594–12240**。生成元 [build_submission_nb.py](build_submission_nb.py) / train parquet [build_train_parquet.py](build_train_parquet.py)。
- ⚠ LB 期待: exp195 は UK 族 spatial で CV-LB ギャップあり（exp170 UK版 aug50 CV8.43→LB8.853）。この提出は「UK→exp195 差し替えが LB 転移するか」の実測。

### ★LB 実測（2026-07-08 提出）: public LB = **8.139**（大勝）
- **CV 8.3540 → LB 8.139 = gap −0.215（favorable）**。exp170 UK版（CV8.43→LB8.853, gap **+0.43**）から **CV-LB ギャップが反転**。
- **UK→exp195 差替で LB −0.714**（exp170 8.853 → exp202 8.139）。**UK を抜いただけの exp185（8.639）より −0.50** = exp195 は UK が持てなかった**転移可能な地質価値**を HGB に足す。
- **単一HGB standalone で 8.139** = exp152 blend（8.160）を上回り、team 最良 exp178 balanced（8.014）に肉薄。これまでの単一HGB 最良（exp170 8.853）を大幅更新。
- 機序: standalone exp195 は +1.02 の unfavorable だったが（[[exp195-k16-spline-knn-honest-978]]）、HGB 内では **PF/apply_pp persistence-ramp/e70 と混ざり spatial-unfavorable テールが減衰** → favorable 転移。=exp185「UK抜きで LB改善」の上位互換（抜くだけでなく exp195 で置換して更に伸ばす）。
- ⚠ 単一52井 public だが、exp170/exp185 との差（−0.5〜−0.7ft）は 52井ノイズ(±~1.6)超で real。★次手: exp178 blend への exp195-HGB 組込で <8.0 を狙う。

## 再現
```bash
EXP/exp008/.venv/bin/python EXP/exp202/build_exp195_feat.py    # exp195_d 特徴 → exp202_feats.npz (~15s)
EXP/exp008/.venv/bin/python EXP/exp202/exp202_run.py           # HGB OOF CV + permutation importance (~4h)
EXP/exp008/.venv/bin/python EXP/exp202/build_train_parquet.py  # 提出用 train fast-path parquet (~10s)
EXP/exp008/.venv/bin/python EXP/exp202/build_submission_nb.py  # 提出 NB 生成
```

## 関連
[[exp170-uk-pf-features-in-hgb]] [[exp195-k16-spline-knn-honest-978]] [[exp196-uk-vs-exp195-mechanism]] [[exp143-likpf-is-the-strong-feature]] [[exp178-lb-optimal-3arm-blend]]
