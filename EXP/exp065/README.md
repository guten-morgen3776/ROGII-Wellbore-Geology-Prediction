# exp065 — MTP (GeoStirringNet) を honest CV で実力測定

公開NB [`pub_nb/rogii-cnn-mtp-train.ipynb`](../../pub_nb/rogii-cnn-mtp-train.ipynb)（hengck23系
MTP = K本軌道 + winner-take-all + softmax加重平均）の**真の実力**を、EXP系列と比較できる
**honest CV** で測る。**モデル本体・WTA損失・2ch入力は不変**。

> MTP と EXP系列 CNN-SDF の構造的差分（K本軌道の softmax加重平均 vs SDF場→Viterbi で1本にコミット）は
> 本 exp の動機。要点：MTP は曖昧井で **soft平均が多峰を中点へ潰し persistence へ戻りやすい**のに対し、
> Viterbi は平均せず1本にコミットする。だから本NBは soft とともに **hard(argmax)** も併記し対照する。

## なぜ honest 化が要るか（公開NBの3問題）
1. **CV分割**：公開NBは `GroupKFold(groups=all_ids)`＝各井が自分1人の群＝**実質ただのKFold**で
   **同一型井がfold間でリーク**しうる。→ `EDA/typewell_groups.csv`（**54群**）でグループ分割に是正。
2. **評価指標**：公開NBの `row_rmse` は**行index単位・履歴列込み**で競技指標でない。
   → パネル予測を**元の1ft indexへ逆写像**し、**評価ゾーン（TVT_input=NaN）だけ**で
   **ft RMSE を pooled 集計**＝競技指標そのものに是正。
3. **集計検算**：起動時に flat persistence の pooled が **15.9099**（exp001＝公式773CV）になるか確認。
   → ローカル全773井で **15.9099 完全一致を確認済**（378万点）。CLAUDE.md「ローカルCV算出の鉄則」準拠。

## ★測定前に判明した構造的制約（測定方針の根拠）
ローカル実測（全773井・サンプル）で：
- MTPパネルの**未来射程 = PS後 512ft のみ**（HA16×S32）。一方**評価ゾーンは中央値4786ft / 最大9285ft、
  512ft以内に収まる井は0%**。
- MTPの**縦窓 ±16ft**（TH32×0.5ft）。評価ゾーンのTVTドリフトは**中央値22ft / p90 46ft**で
  **過半の井で真の境界をクリップ**。
- typewell刻みは 0.5ft/row で一定。pre-PS既知は中央値1711行（HB8×S32=256で十分）。

→ 公開NBそのままでは評価ゾーンをほぼ覆えない。そこで**ユーザ指示により2モードを両方測る**。

## 2つのカバレッジモード
| mode | geom | 未来射程 | 縦窓 | 意味 |
|---|---|---|---|---|
| **asis** | S32 HB8 HA16 TH32 | 512ft | ±16ft | **公開NBそのまま**。末尾は最終予測列の定数外挿 |
| **extended** | S32 HB8 HA224 TH128 | ~7168ft | ±64ft | **MTPアーキ本体の実力**（exp043相当の射程に拡張） |

## 公開NBから必要に迫られた小改修（本質は不変）
- `build_sample`：範囲外を **edge-pad + 列マスク**化（HAを伸ばすと未来パネルが坑井長を超えるため。
  公開NBは `raise ValueError` で井ごと脱落＝extendedで大半が消えるバグになる）。asis(HA16)では実質全列valid＝挙動不変。
- `mtp_loss`：**列マスク付き**（padした未来列を損失から除外）。asisでは挙動不変。
- デコード：**soft（softmax加重平均＝公開NB）** と **hard（argmaxモード）** の両方を出力・採点。
  （soft平均は多峰を中点へ潰しpersistenceへ戻りやすいので hard を対照に併記）。
- best-ckpt / 早期終了は **honest ft-CV(soft)** で選択。単一GPU（DDP撤去）、AMP有効（公開NBはAMP=False。速度/メモリ用、結果ほぼ不変）。
- 履歴線は cv2 非依存の numpy 実装（ローカル↔Kaggle同一）。

## 成果物
- **[rogii-mtp-honest-cv-exp065.ipynb](rogii-mtp-honest-cv-exp065.ipynb)** … Kaggle実行用NB
  （`%%writefile mtp_honest_cv.py` + run + 可視化の4セル。既定 **--modes asis extended --epochs 30**）。
- **[mtp_honest_cv.py](mtp_honest_cv.py)** … 中核モジュール（config/dataset/model/WTA損失/ft逆写像デコード/
  honest OOF CV/persistence検算）。`python3.11`（torch CPU）で `--debug` スモーク可。

## 検証（ローカル python3.11, CPU smoke）
- `--debug`（24井・2fold・2ep・縮小geom）で **両モード end-to-end PASS**：dataset→model→masked WTA→
  ft逆写像→soft/hard両読み出し→型井54群ロード→OOF出力（parquet無ければcsvフォールバック）。
- ノート埋め込みモジュール = ソース byte一致 & コンパイルOK を確認。
- **flat persistence pooled = 15.9099（全773井）** を別途確認＝集計が公式773CVと同一。

## Kaggle 実行手順
1. NB＋**コンペデータ**＋**`EDA/typewell_groups.csv` を Kaggle dataset 添付**（honest 54群CVに必須。
   無いと各井=1群の楽観CVに自動フォールバックし WARN を出す）。
2. GPUで Run。⚠ asis→extended の順で両モード。9hが不安なら run セルを
   `--modes asis` と `--modes extended` に分けて2回 Run。
3. ログ末尾 `SUMMARY` の pooled OOF ft-CV を persistence **15.9099** と比較。`exp065_honest_cv.png` 出力。

## 結果

🟡 **実装・ローカル検証完了。Kaggle実走待ち**（数値は実走ログで本欄に追記）。

| mode | pooled OOF ft-CV (soft) | (hard) | Δ vs persistence(15.91) | per-well中央値 |
|---|---|---|---|---|
| asis | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| extended | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### 事前予想（実走で検証する仮説）
- **asis** は評価点の約9割が末尾外挿のため **persistence近傍**に張り付く見込み（=「公開NBは評価ゾーンを
  覆えない」の定量化）。
- **extended** が MTP本体の実力。**soft平均は曖昧井で中点崩壊**しやすく、**hard(argmax) ≥ soft** なら
  「平均はマルチモーダルを潰す」仮説を支持。EXP系列の天井（GR-aliasing, PF 11.08 /
  CNN-SDF ~15）と同水準なら**スタック要員**として OOF残差直交性で採否判断（[exp060] `oof_orthogonality.py`）。

関連：[exp043](../exp043/)（CNN-SDF baseline）/ [exp063](../exp063/)（cost volume）/
[exp064](../exp064/)（CNN-SDF の PF風ビームデコーダ＝同じ emission 天井の検証）。
