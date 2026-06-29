# exp137 — 公開 SCA-U2Net 学習済み重みのローカル honest CV 計測

## 目的

公開NB [`pub_nb/rogii-sca-u2net.ipynb`](../../pub_nb/rogii-sca-u2net.ipynb)（報告 5-fold CV RMSE(TVT)=**9.5521**）の
**学習済み重み**（`sca-u2net-artifacts.zip` = fold0–4 の `.pt` + 正規化統計）だけを受け取り、
**ローカル773井でリークのない honest CV を計測**する。

## 結論（先に要点）

| 指標 | pooled TVT RMSE | 判定 |
|---|---|---|
| flat persistence (sanity) | **15.9099** | exp001 と完全一致＝集計は公式773ハーネスと同一 ✓ |
| 素朴 `GroupKFold(5)` 再現 ([cv_local.py](cv_local.py)) | 8.3188 | ❌ **fold 不一致リーク**（採用不可） |
| 報告値（docstring） | 9.5521 | 配布**重みからは再現せず**（が、再学習すれば再現＝下記） |
| 配布 frozen 重みの真のリークフリー CV ([recover_honest.py](recover_honest.py)) | **10.7590** | 配布 .pt は劣化チェックポイント |
| **★再学習 full56（control, クリーン）** ([retrain.py](retrain.py)) | **9.4695** | 配布重みより −1.3ft＝報告9.55に整合 |
| **★再学習 refined 31特徴** ([retrain.py](retrain.py)) | **9.3045** | +特徴洗練 −0.17ft。**単一HGB 10.47 を上回る** |

- 参考(同一 eval セット 3,783,989点で厳密比較): 単一HGB(exp075 `r_raw`)=**10.4709** / offset-UK ~10.64 /
  HGBブレンド 8.06–8.26。
- **★訂正(重要)**: 当初「配布重み 10.76 ＝U2NetはHGBに劣る」と結論したが、**配布 .pt が劣化チェックポイントだっただけ**。
  忠実に再学習すると full56 で **9.47**(選択バイアス無)・refined で **9.30** となり、**単一HGB(10.47)を ~1.0–1.17ft 明確に上回る**。
  報告 9.55 は再学習で再現可能(私の full56 9.47≒9.55)。詳細は §特徴洗練・再学習。

## 何が起きたか（リーク検出の経緯）

1. 配布重みを使い、notebook と同じ `GroupKFold(5).split(groups=wids)` で「各 val 井をその fold モデルで予測」
   → pooled **8.3188**。報告 9.55 より**良すぎる**＝リークフリー再計測としては赤信号
   （リークを除いたら普通は同等か悪化する）。

2. **交差RMSE行列 M[k,w]（5モデル×773井）で fold 割当の健全性を診断**：
   - 私の割当モデル == 各井の最悪(=除外)モデル の一致率 = **20.1%（＝偶然 1/5）**
   - 私の割当モデルの平均ランク = **2.006（5中ちょうど中央＝偶然）**、ランク分布もほぼ一様
   → **私の GroupKFold 分割は、配布重みが実際に学習に使った分割と無相関**。
   つまり各井を「その井を学習に使ったモデル」で予測しており、8.32 は**部分リークで楽観化**
   （mean-over-models 8.26 とほぼ同じ＝ランダムなモデルで予測しているのと等価）。

3. **真の分割をモデル挙動から復元**（[recover_honest.py](recover_honest.py)）。
   除外モデルは「学習していない井」で明確に汎化誤差が大きいので、
   `excl_score[k,w] = M[k,w] − median_{j≠k} M[j,w]` の argmax＝除外モデル。
   - 全井で除外モデルが peer より悪い（**frac_excluded_worse = 1.0**）、94.6%が **>0.5ft** マージン、中央 **2.1ft**
   - 復元 fold ごとに、そのモデルは自分の井で peer より **+2.0〜2.5ft 一貫して悪い**（正しい OOF 署名）
   - 復元 fold サイズ **[178,158,118,129,190]**（不均衡）≠ 私の GroupKFold **[155,155,155,154,154]**
     → 配布重みは `groups=wids` の GroupKFold とは**別の分割**で学習されている（sklearn版差 or 別grouping）。
       原因が何であれ、**モデル挙動からの復元が真の分割を一意に与える**。

4. **各井をその除外モデルで予測 → pooled = 10.7590（リークフリー）。**

## 健全性チェック（自分側のバグ潰し＝敵対的検証）

- **persistence pooled = 15.9099**（exp001 と完全一致）→ eval点集合・集計が公式ハーネスと同一。
- **MPS ≡ CPU**: 同一重みの推論差 max **1.5e-5 ft**（pooled 1.7e-6 ft）→ 絶対値 10.76 は device 由来でない。
- 773井すべて retain（None脱落ゼロ）→ 集合が公式と一致。
- 復元は argmax と excl-score で**100%一致**、+2ft の明瞭分離 → 復元は実質確実。

## honest CV の中身（誤差プロファイル）

- pooled 残差 std **10.73ft**（平均 −0.78ft、ほぼ無バイアス）。
- 井別RMSE: 中央 **7.57** / 平均 9.00 / p90 15.66 / p95 19.16。RMSE<5 が142井、>25 が15井。
- **fat-tail**: 最悪10%の井が総SSEの **48.6%** を占める（既知の少数発散井律速。worst: 86454a6f, 91b301ce,
  1b1eba53, efe96181 … 既存の HARD wells / 断層ステップ井と概ね一致）。

## リークフリー性の論拠と残る注意

- **モデルレベルでリークなし**: 各井は、その井を学習に使っていないモデル（復元で確定）で予測。
- **特徴レベルでリークなし**: 特徴は notebook と同一手順（空間 imputer は全773井から構築、`self_wid` で
  自井を除外）。target 井の eval-zone TVT/formation は使われない（self除外）。
  ※凍結重みを公平に評価する唯一の方法＝学習時と同じ特徴分布で測ること。imputer 構築を変えると
    特徴分布がズレて重みを不当評価する。
- **残る second-order な楽観（target リークではない）**: CV では val 井同士が空間近傍になり得る一方、
  deploy では test 井は train のみを近傍に引く。val井はランダム部分集合なので≈対称ノイズで、
  これはプロジェクトが既に許容している offset-UK 構成（exp106 等）と同じ。

## 実装メモ

- 環境: `EXP/exp008/.venv`（arm64 py3.11 / numba0.65 / torch2.12 MPS / scipy・sklearn・pandas・joblib）。
- [u2net_core.py](u2net_core.py): 公開NB cell をローカル移植（パスをローカル化、DEVICE=MPS優先+CPUフォールバック、
  spawn worker 用 `_init_worker` 追加）。モデル・numba・特徴ビルダーは**そのまま**。
- 特徴ビルド: 773井 / 8並列(spawn Pool + initializer で imputer注入) / **1996s**。`features_cache.pkl` にキャッシュ。
- GroupKFold は内部 `np.unique(groups)` で wid をソートするため、各井の fold は wid 集合のみで一意決定
  （配列順非依存）。それでも配布重みの分割とは一致しなかった＝重み側が別分割。

## 特徴洗練・再学習（ユーザ依頼「HGB同様に特徴を絞れば？」の検証）

### ① frozen重みの特徴 ablation ([feat_importance.py](feat_importance.py))
各特徴を定数化(=正規化後0)して honest CV 劣化を測定（frozen重み・recovered fold）。
- **56中40特徴が個別 |ΔRMSE|<0.02ft＝実質未使用**（beam×7/lik-PF×4/NCC×3/DTW×4/TD-misfit×9/disagree×6 が
  同じ offset-UK/PF/persistence 信号を重複表現）。
- 効く特徴: `tvt_densew_d`(+0.61, dense-ANCC地層面/offset-UK)・`likpf_s12/s8/s5`・`dz_dmd`(既知Z勾配[[exp101]])・
  `form_mean_d`/`tvt_dense_d`・`frac`/`md_since`。**消すと改善する有害列**: `pf_ens_vs_single`(−0.11)/`beam_std_d`/`form_std_d`/`z_rel` 等。
- 有害25列を消すだけで frozen 10.76→**10.22**（ただし選択を eval 井で行う楽観バイアス込み）。[feat_importance.png](feat_importance.png)

### ② refined特徴で5-fold 再学習 ([retrain.py](retrain.py)) — クリーンな honest CV
**私が fold を握る**ので各 val 井は未学習モデルで予測＝リークなし(recovery不要)。notebook忠実(win512/stride256/bs32/ep50/pat7, MPS)。
`retrain/<tag>/` に保存。同一分割の A/B:

| 系統 | #feat | honest CV(TVT) | 備考 |
|---|---|---|---|
| full56 (control) | 56 | **9.4695** | 選択バイアス無・完全クリーン |
| keep_pos (refined) | 31 | **9.3045** | 有害25列除去 |

- **特徴洗練の純効果 = −0.165ft**（9.47→9.30, 同一分割A/B）。frozen ablation の−0.5ftは劣化ベースライン相手の過大評価。
- **★LB実測(両者 standalone 提出済)**: refined31 **CV9.3045→LB9.158**(Δ−0.15) / full56 **CV9.4695→LB9.313**(Δ−0.16)。
  **2アンカーが同一の小 favorable gap −0.15 で一致＝honest CV harness は LB-faithful**(−0.15は主に deploy時5fold-ens, CVは単一excluded-fold OOF=保守側)。
  **特徴洗練が CV→LB へ ~1:1 転移**(full56→refined: CV−0.165 / LB−0.155, 順位もCV通り)。詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)。
- **★配布frozen重み(10.76)は劣化チェックポイント**: 同一構成で再学習すると full56 で 9.47＝報告9.55に整合。
  → 報告9.55は「再学習で再現可能、配布.ptからは不可」。
- **★U2NetはGBDTに勝つ(当初結論の訂正)**: 単一HGB(exp075 `r_raw`=10.4709, 同一eval)に対し full56 9.47/refined 9.30 で
  **~1.0–1.17ft 上回る**。当初「系列conv+平滑が効いている可能性」と推測したが、**exp143 で正体は特徴 `likpf`(128-seed lik-PF) と判明**：
  HGB に likpf 3列を足すだけで 10.41→9.54(U2Net 9.30 目前)・within は U2Net と完全一致＝**conv/連続性アーキの優位はゼロ、強特徴likpf の差**。
  → 「系列conv+平滑が主因」は**否定**。[EXP/exp143/README.md](../exp143/README.md)。
- 留保: keep_pos の特徴選択は全773井集計から1回(exp075同様の軽い選択バイアス)。厳密版は fold内選択。
  full56(選択無)が既に 9.47 で勝つので、HGB超えは選択バイアスに依存しない。
- per-fold(delta): keep_pos [8.98,9.20,9.04,8.34,10.80] / full56 [9.06,9.15,9.39,8.86,10.78]（fold4が重い＝難井集中）。

## 成果物

- [recover_honest.py](recover_honest.py) … 配布frozen重みの真のリークフリー CV（fold復元＋honest OOF）=10.76。
- [feat_importance.py](feat_importance.py) … frozen重みの特徴 ablation 重要度。
- [retrain.py](retrain.py) … ★refined/full56 の5-fold 再学習＋クリーン honest CV（9.30/9.47）。`retrain/<tag>/{fold*.pt,oof.csv,summary.json,norm.pkl}`。
- [cv_local.py](cv_local.py) … 素朴GroupKFold版（**8.32はリーク**、検出経緯の記録）。
- `oof_honest.csv`(frozen) / `retrain/keep_pos/oof.csv`(=9.30, ★ブレンド検証素材) … OOF。
- `per_well_rmse.csv` / `recovered_fold.npy` / `xfold_rmse.npy` / [honest_cv.png](honest_cv.png) / [feat_importance.png](feat_importance.png)。

## ③ ブレンド直交テスト（refined-U2Net を既存ブレンドに追加）

`retrain/keep_pos/oof.csv`(9.30) と exp119 blend OOF を**完全整合**(well順 array_equal=True, target差0.0003ft)で結合。

| 対象 | RMSE | 備考 |
|---|---|---|
| exp075 単一HGB | 10.4142 | 2腕用 |
| U2Net refined | 9.3045 | 新・最良単一 |
| 2腕 U2Net×HGB(w0.32) | 8.9833 | gain −0.32 |
| **exp119 ベスト blend (proj_aug)** | **8.1512** | 既存最良 |
| **proj_aug + 0.23·U2Net** | **8.0303** | **★gain −0.12ft** |

- error corr(proj_aug, U2Net) = **0.767**（共線だが直交成分が残る→最適重み0.23で寄与）。
- **★転移見込み良好(diffuse)**: 改善井 423/773、**壊滅5井を除外しても 7.538→7.442＝−0.096ft 残存(利得の79%生存)**。
  ramp の thin-tail 非転移(exp132 excl-div −0.08で消滅, [[exp132-pf-combined-reference-thin-tail]])と**質的に異なる**。
- 留保: 混合重み1個を全eval点で in-sample 最適化(軽い楽観)・CV利得≠LB([[exp124-blend-search-joint-hgb-gate]]の教訓)→**LB転移は提出でしか確定不能**だが、diffuse性ゆえ ramp 系より見込みは高い。

## 提出用 notebook（refined-31 standalone）

- [submission_refined31_nb.ipynb](submission_refined31_nb.ipynb) … refined-31 の **推論のみ**で `submission.csv` を生成（全コード内蔵・ネット不要・ローカル実機実行で検証済: sample test 3井→14151行/NaN0）。
  - cell0 = 添付必須データセット表(コンペ + `sca-u2net-refined31`)、cell1 = SCA-U2Net core 内蔵(numba `cache=True`除去)、cell2 = パス解決(Kaggleハードコード→glob→ローカルfallback)+5fold アンサンブル+提出。
  - `APPLY_SG=False`（検証した no-SG OOF=9.30 に一致）。Accelerator=GPU推奨。
- [sca-u2net-refined31.zip](sca-u2net-refined31.zip) … **Kaggle Dataset として上げる中身**（`retrain/keep_pos/{fold0..4.pt, norm.pkl}` を構造保持、7.6MB）。
  推奨 slug `sca-u2net-refined31` → `/kaggle/input/sca-u2net-refined31/retrain/keep_pos/...` に展開され notebook 先頭候補パスに一致。
- 手順: ①zip を Kaggle Dataset 化 → ②notebook にコンペ + 当 dataset を attach → ③GPU で Run → `submission.csv`。
- 注: これは **standalone refined-U2Net(honest 9.30)** の提出＝LB 転移の実測用。**ブレンド(proj_aug+0.23·U2Net=8.03)** は別途 exp119 パイプラインへの腕追加が必要（次の一手）。

### 切り分け用: full-56 再学習版（特徴は公開NBのまま）
「**特徴洗練の効果**」と「**再学習の効果**」を分離するため、**特徴を全56のまま再学習しただけ**(honest CV **9.4695**)の提出物も用意。refined-31(9.30) と対で LB を測れば、9.47→9.30 の差(=特徴洗練 −0.17)が LB でも出るか判定できる。
- [submission_full56_retrained_nb.ipynb](submission_full56_retrained_nb.ipynb) … refined-31 と**同一ドライバ**（norm.pkl の keep_idx でスライス、full56 は keep_idx=0..55=恒等）。ローカル実機実行で検証済(14151行/NaN0)。
- [sca-u2net-full56-retrained.zip](sca-u2net-full56-retrained.zip)(7.7MB) … `retrain/full56/{fold0..4.pt, norm.pkl}` を構造保持。推奨 slug `sca-u2net-full56-retrained`。
- weights は `EXP/exp137/retrain/full56/`（= [[exp140]] の公開設定再学習と OOF bit 完全一致＝同一パイプライン）。
- **3点セットで提出すると最も情報的**: ①full56 再学習(9.47) ②refined-31(9.30) ③（参考）配布shipped(10.76)。①②の差=特徴洗練、shipped→①の差=再学習。

## 次の一手（高価値）

- **★Kaggle提出**: exp119 blend に refined-U2Net 腕(w~0.2-0.25)を足した submission を LB 提出し、−0.12ft CV利得の転移を実測。
  U2Net 推論はnotebook側(test inference)に既存→ブレンド合成のみ追加。現状の主スコアレバー。
- 追検証: fold内特徴選択でのクリーン化(選択バイアス除去)、seed/window追ensemble、混合重みのnested最適化。
