# exp256 — WARP(exp207)を M2(exp233)で選択的救済(保守案)

## 施策
純GR WARP アーム([exp207](../exp207/) raw, honest pooled **11.3089**)は、崩壊すると
井別レベル offset(under-warp)で大外しする([exp228](../exp228/))。一方 exp233 の **M2**
(幾何 kriging local-linear + √pos, honest **9.3354**)は GR マッチングに一切依存しない純幾何なので
**WARP の崩壊テールで頑健**。この M2 を使って WARP を**選択的に救済**する。

ただし M2 は幾何族ゆえ **public に定数罰 +1.0〜1.1**([exp233](../exp233/README.md))を持つので、
全井に混ぜると LB が死ぬ([exp250 の教訓](../../docs/all_exps.md))。よって
**「WARP が崩壊 かつ M2 が明らかに良い時だけ」寄せる保守ゲート**にして露出を絞る(ユーザ指示)。

## 前提の検証(crux, leak-free)
WARP worst 井で M2 が実際に勝つかを per-well RMSE で実測 → **強く肯定**:

| WARP worst | WARP pooled | M2 pooled | M2 勝率 | M2 優位 |
|---|---|---|---|---|
| 9% (78井) | 24.49 | **15.82** | 91% | **+8.68** |
| 15% (116井) | 21.97 | **14.38** | 91% | **+7.59** |

## 方法
**leak-free ゲート(3 信号 AND, per-well)**:
1. **崩壊しやすい**: `warp_pred_std >= q0.75`（WARP は under-warp なので自予測分散が大きい井＝崩壊regime）
2. **M2 が信頼できる**: `donor_med <= q0.50`（近ドナー＝kriging 場が信頼できる, exp233 の median donor dist）
3. **明確に不一致**: `disagree = RMS(WARP−M2) >= q0.60`

→ **41 井(5.3%)が発火**、そのうち **M2 が実際に WARP より良い＝80%(精度)**。

**混合(発火井のみ soft capped)**: `pred = WARP + clip(0.7·(M2−WARP), −15, +15)`。
非発火井は**純 WARP**(＝public の favorable draw を壊さない)。cap=15 が悪化井の downside を抑える。

## 結果(773 honest CV, well-bootstrap B=3000)
- **WARP 11.3089 → 救済 10.9031(Δ −0.406)**、bootstrap 95%CI **[+0.245, +0.603]**, **P=1.000**。
- 発火 41 井の内訳: **改善 36 / 悪化 5**（cap で悪化を軽微に抑制）。
- 残差相関 WARP–M2 = 0.506 → **救済後 0.533**(＝露出 5% なので**脱相関ほぼ不変**。アームの多様性価値を維持)。
- 集計正当性: persistence pooled = 15.9099(exp001 一致), M2 pooled 9.3354 は exp233 とビット一致。

## 結論
🟢 保守ゲートで WARP standalone を **honest −0.406(P=1.000)** 改善、悪化井は 5/41 に限定、
脱相関はほぼ維持。ユーザ要件「崩壊 かつ 明らかに良い時のみ寄せる」を満たす。

**★判断軸の注意**: この救済は WARP の**hard 井**(＝public52 のような favorable draw には不在)を直すので、
**public LB はほぼ不変・private のみ改善**が期待値([exp207](../exp207/) LB9.42≪CV11.31,
[exp236](../../docs/all_exps.md) の public 予測性)。よって **public で測るな＝最終判定は honest CV / private 推定**。

## 提出 NB(standalone)
[submission_exp256_warp_rescued.ipynb](submission_exp256_warp_rescued.ipynb)([build_sub_nb.py](build_sub_nb.py) で生成)。
- 可視井=物理 tvt_from_contacts / 隠し井=WARP 5-fold アンサンブル → **train 由来の絶対閾値**
  (`T_STD=7.700 / T_DONOR=854.6 / T_DIS=7.718`, 773 OOF から算出=finalize と一致)で 3 信号 AND ゲート発火時のみ
  `p=WARP+clip(0.7·(M2−WARP),±15)`。非発火は純 WARP。
- M2 の定義/場フィットは exp233 の NB を**そのまま流用**して bit 一致(実行時 honest CV=**9.3354** で健全性確認可)。
- **アタッチ**: コンペデータ + `exp207-warp`(deploy_warp.py + warp_raw_bundle.pt)。M2 は追加データ不要。GPU 推奨・出力 submission.csv。
- ローカル検証済: M2 場フィット再現(κ・CV 9.3354 一致)/ WARP↔M2 の ev_index 整合(len 一致・ev_min=s+1)/
  submission 全 14151 行充填・finite / テスト3井ドナー 479-906ft=exp233 記録と一致。WARP forward 本体は exp207 verify_deploy 検証済。

## 未了(次手)
1. **balanced blend への投入**(本命): 救済 WARP を [exp249](../exp249/)/[exp255](../exp255/) 系 balanced blend で
   exp207 と差し替えて private CV を測るのが本当の関門(standalone −0.406 は必要条件)。
   → `oof_rescued.npz`(wid/n/pred/true/gate)を差替アームとして供給済。
2. **standalone LB 実測**: 上の提出 NB を Kaggle 実行。判断軸は public でなく private(public は WARP favorable ゆえ不変期待)。

## ファイル
- `gen_m2_oof.py` — exp233 の関数を import して M2/M3 の honest OOF **点別予測**を再生成 → `m2_oof.npz`
- `rescue.py` — 3 信号ゲート × soft cap のスイープ(全動作点 P=1.000 を確認)
- `finalize.py` — 保守ゲート確定・救済 OOF 出力・脱相関検査・作図
- `m2_oof.npz` / `oof_rescued.npz` / `exp256_result.png`
