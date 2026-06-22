# exp110 — Neural Kriging（offset井 form_f 推定の ML 置換）

> 依頼: exp029（offset Universal Kriging, K=4）で地層面 `form_f(X,Y)` を推定している **UK を Neural Kriging（NK）に差し替える**。
> 物理機構（anchor / knerr加重 / drift cap±100 / flat blend）は温存し、`form_f` 推定エンジンだけ NK 化する。

## 位置づけ・資料

- 設計方針: [neural_kriging_design.md](neural_kriging_design.md)（論文NKの本タスクへの移植設計）
- 論文まとめ: [neural_kriging_summary.md](neural_kriging_summary.md)（Koike et al. 2022, Math Geosci）
- **実装計画書: [neural_kriging_impl_plan.md](neural_kriging_impl_plan.md)** ← 本実装はこれに従う

## 何を作るか（フル NK を直接実装）

差し替え点は [exp029_offset_uk_k4.py:313](../exp029/exp029_offset_uk_k4.py#L313) の `form_all = krige_uk(...)` ただ1行
（NK は同じ長さ `len(df)` の `form_all` を返す。`base = -Z + form_all` 以降は完全温存）。

- 出力 = 固定グローバルトレンド + nn_residual（正規化残差空間, UK のトレンド+残差と地続き）
- 入力 = 流儀2（最近傍点の `(Δx̃,Δỹ,r̃)` を距離昇順連結, 次元 `K_feat×3`）
- 損失 = **L1（再現） + λ·L2（γ(h)制約, 微分可能ペア損失）を最初から同時**最適化
- CV = 坑井単位 5-fold honest CV（全773井, flat persistence pooled = 15.9099 を毎回検算）

## 実行環境

- ローカル（M5/MPS）: **形状検証・smoke・集計チェックサム**のみ。
  interpreter = `EXP/exp008/.venv/bin/python`（arm64, torch 2.12 + MPS, scipy/sklearn/japanize）。
- 本学習・確定値・提出: **Kaggle GPU**（CLAUDE.md 方針）。device = `mps if available else cuda/cpu`。

## モジュール

`nk_common / nk_data / nk_variogram / nk_model / nk_loss / nk_train / nk_predict`（[実装計画書 §3](neural_kriging_impl_plan.md) 参照）。

## 検証（設計 §7 / 実装計画 §9, go/no-go ゲートなし）

| 測定 | 内容 |
|---|---|
| V1 | フル NK の全773 honest CV（vs UK-on-5fold 同分割, 参考 LOO-UK 10.6414, flat 15.9099） |
| V2 | γ on/off アブレーション（λ=0 ↔ λ∈{0.1,0.3,1.0}）+ 外挿テール井 per-well 監査 |
| V3 | K_feat スイープ {4,8,16,32} + per-form vs shared |
| V4 | 方向（相対座標）アブレーション（(Δx,Δy) 抜き） |

## 実装状況（2026-06-22）

モジュール一式 `nk_common / nk_data / nk_variogram / nk_model / nk_loss / nk_train / nk_predict` を実装。
ローカル interpreter = `EXP/exp008/.venv/bin/python`（arm64, torch 2.12 + MPS）。

**ローカル検証ゲート（実装計画 §8）= 全通過:**

| ゲート | 結果 |
|---|---|
| テンソル形状（feats=(B,K_feat*3) 等） | ✓ |
| KDTree self井除外（学習時, 同一井点が近傍に出ない） | ✓ |
| smoke: L1/L2 がともに減少, full CV path 動作 | ✓ |
| λ 自動バランス（L1/L2 同オーダー化→γ が寄与） | ✓ balance≈47.6（グローバル平面残差の総分散≫局所sill のため必須だった） |
| **flat persistence pooled = 15.9099 検算**（3,783,989 eval点） | ✓ 完全一致（集計は公式773 CVと同型） |
| **UK-on-5fold ベースライン**（同分割・apples-to-apples） | ✓ **pooled=11.16**（flat 15.9099 ✓） |

**測定済みベースライン:**
- flat persistence = **15.9099**
- **UK-on-5fold = 11.16**（NK の正規比較対象。5-fold 密度で LOO 比 +0.52ft）
- 参考: LOO-UK（exp029）= 10.6414

→ NK が 5-fold で **11.16 を下回れば UK 超え**、10.64 に迫れば LB 価値あり。

**γ 再fit の実測（重要・設計の想定どおり）**: 固定グローバル平面残差の sill は局所 detrend(partA)より大きく、
`SR_f≈31–35ft`（partA 15ft の倍）, range は観測ラグ上限付近まで伸びる（plateau せず）。
→ partA 直流用は不可で再fit が必要、という設計判断が実測で裏付けられた。L1（総分散）≫ L2（局所 γ）の
スケール差は λ 自動バランスで吸収。

## 結果

### ローカル予備測定（MPS, 全773 honest CV, k_feat=8, shared, 12 epochs, seed=1）

全773 honest CV（k_feat=8, shared, 12 epochs, seed=1, MPS）。flat=15.9099 は全構成で完全一致。

| trend | γ-off (λ=0) | γ-on (λ=0.3) | 備考 |
|---|---|---|---|
| **global 平面** | **13.69** | 14.38 | global では **γ が悪化**（残差RMS≈120ft で γ̃_target が誤指定, balance≈48） |
| **local IDW** | 14.50 | **13.64** | local では **γ が改善**（残差RMS≈24ft・γ̃≈partA・balance≈1.9） |
| UK-on-5fold（公平比較） | **11.16** | | NK の正規比較対象 |
| 参考 LOO-UK (exp029) | 10.6414 | | |
| flat persistence | 15.9099 | | 下限（checksum 一致） |

**主要な知見**:
1. **γ(h)制約は「well-specified なら効く」**: global トレンド（残差RMS≈120ft, γ̃_target 誤指定）では γ が悪化
   （13.69→14.38）だが、**local IDW トレンド（残差RMS≈24ft, γ̃≈partA）では γ が +0.86ft 改善（14.50→13.64）**。
   設計の核（γ が空間相関を注入）は**残差/γ_target が整合していれば成立**することを実証。
2. **だが最良 NK(≈13.64) は UK-on-5fold(11.16) に ~2.5ft 届かない**（全4構成で一貫）。
3. **決定的診断**: local γ-on で L1 は 27.6→24.6ft しか下がらない＝**ネットは局所残差分散の ~11% しか再構成できない**。
   この残差は[[exp106-geology-surface-estimation-error]]が irreducible と判定した cross-well 面ズレで、ネットが拾える余地が小さい。
   UK が勝つのは「GLS平面+最適クリギング」が「IDWトレンド+小MLP」より予測可能成分を多く抽出するため。
4. 実装・集計は検証済（flat=15.9099 完全一致）＝これは実装バグでなく構成の実力。8井の地層欠損由来 NaN は
   exp029 同様「欠損地層 skip + anchor フォールバック」で解消済。

**best-effort 追試**（local + γon(0.3) + **per_form + k_feat=16 + 25ep**）= pooled **13.69**（median 9.15, wins 523）。
12ep の local γ-on(13.64)とほぼ同値＝**per-form化・近傍倍増・epoch倍増でもギャップは縮まない**。
NK は ~13.6-13.7 で頭打ち、UK-on-5fold(11.16) に届かないことが頑健に確認された。

（参考: global トレンドの学習曲線では L1 が ep3 で ~34/6地層 に頭打ち = 残差RMS≈120ft の大半を再構成できず。
local トレンドで残差を 24ft に圧縮し L1≈4.8 まで下がったが、それでも局所残差分散の ~11% しか説明できない。）

## 結論（ローカル予備, 2026-06-23）

- **実装・ハーネスは検証済**（flat=15.9099 完全一致 / UK-on-5fold=11.16 / self井除外 / λ自動バランス / 欠損地層 skip）。
- **NK の γ(h)機構は妥当性を実証**: well-specified（local trend, 残差≈24ft, γ̃≈partA）なら γ が +0.86ft 改善。設計の核は正しい。
- **だが NK（本設計）は UK を超えない**: 最良 ~13.64-13.69 vs UK-on-5fold 11.16（~2.5ft 差, 全構成一貫,
  per-form/k_feat/epoch チューニングでも不変）。
- **機序**: ネットは局所残差分散の ~11% しか再構成できない＝残りは[[exp106-geology-surface-estimation-error]]の
  irreducible cross-well 面ズレ。UK の最適クリギングが「IDWトレンド+小MLP」より予測可能成分を多く抽出する。
  → [[exp107-local-variogram-nogo]]/[[exp108-neighbor-set-ensemble-nogo]]/[[exp109-spline-mincurv-nogo]] の
  「面側は UK floor で打ち止め」と同系。

**採否**: 🔴 本線非採用（NK は offset-UK を置換できない）。副産物の知見=「γ制約は残差が well-specified なら効く」
「IDW局所トレンドで残差を 120→24ft に圧縮できる」。
**Kaggle 本測定（フルスケール）はギャップ2.5ftが irreducibility 由来でチューニング不感のため verdict を覆す公算が低い**
（実施するなら V4 方向ablation/seed平均で機序確認の位置づけ）。
