# exp217 — Precise BN 診断(fable2 案(1前)、再学習ゼロ)

[[exp215]] fable2 案(1前)。fable2 案(1)の BN→GroupNorm 本移行(再学習が要る)に進む前に、**再学習ゼロの安い診断**で
「BatchNorm の統計汚染が本当に推論精度を削っているか」を切り分ける。

## 背景・仮説

- 学習は `L_max=2560` の random crop(n_eval 中央4840・**97.9%井が>2560 → ほぼ全て2560長にcrop**)+ ごく一部の
  短井(≤2560, ~16井)で zero-pad したバッチで `BatchNorm1d`([REBNCONV](../exp140/src/model.py#L19), 計112層)の
  `running_mean/var` を蓄積。
- 推論(`predict_well`)は **井単体・全長(~4840+)・pad無**の eval-mode BN(=running統計使用)。
- → running統計が **crop長(2560) / padding** に汚染され、推論分布とズレる可能性(train/eval mismatch)。
  非定常ch(`frac`=位置/nh, `md_since`=累積MD)は crop窓と全長で分布が違うため、これが主因候補。

## 手法(Precise BN)

学習済み **exp207 WARP(raw bundle, honest OOF 11.31)** の重みは**一切変えず**、各 fold で:
1. baseline: 元の BN 統計のまま val 井を予測(= exp207 oof_raw を再現するはず=パリティ)。
2. Precise BN: BN を `reset_running_stats()`+`momentum=None`(CMA) にし、**その fold の train 井のみ**を
   pad無・全長・井単体で `model.train()` forward → running統計を取り直す(leak-free)。→ val 井を再予測。
3. BN 統計の相対シフト量 `||Δstat||/||stat||` を層別に記録。

**判定**: honest OOF が Precise BN で **改善 → BN統計汚染は実在=GN 移行の期待大** / **不変 → 汚染は非律速=
GN 優先度下げ**。★caveat: Precise BN は eval時statのみ修正で、学習時の重みは padded batch-stat で最適化済 →
**GN の効果の下界**(null でも GN を完全否定はしない。但し「BN統計は既に妥当」の強い証拠にはなる)。

判定軸は 773 フル honest + well-bootstrap(採否でなく診断なので方向性重視)。

## 結果 🔴(fold0/1 で方向確定 → 打ち止め, ユーザ判断)

fold2 で MPS OOM crash(traceback 無=SIGKILL)。だが **fold0/1 で結論は不変**([`fig_exp217_precise_bn.png`](fig_exp217_precise_bn.png)):

| fold | base(元BN) | Precise BN | Δ | BN統計シフト med(mean/var) | パリティ(base vs exp207 raw) |
|---|---|---|---|---|---|
| 0 | 9.3834 | 9.7168 | **+0.333** | 0.051 / 0.075 | +0.00003 ✓ |
| 1 | 10.8668 | 11.6193 | **+0.753** | 0.327 / 0.118 | −0.00002 ✓ |

- **Precise BN は両 fold で悪化**(+0.33/+0.75)。base は exp207 raw を **5桁一致で再現**(パリティ✓=正しい重み/評価経路)。
- **BN 統計は実際に動く**(running_mean 相対シフト median 0.05〜0.33, 一部層 max 1.4)= **空でない診断**。だが
  **動かすほど精度が悪化**(fold1 はシフト大→悪化大)。
- → **元の crop-based running 統計は学習済み重みに整合的で、"取り直す"と壊れる**。**padding/crop 汚染は
  推論精度を削っていない(非律速)**。仮説(汚染を直せば改善)は **反証**。

## 結論 🔴 診断ネガティブ → BN→GN は優先度下げ

- **fable2 案(1前) Precise BN 診断 = ネガティブ**。「BN 統計汚染が精度を削っている」仮説は **反証**
  (取り直すと悪化=元統計が正しい)。→ **fable2 案(1) BN→GroupNorm 本移行の "eval統計 mismatch を直す" 効果は
  見込み薄**。
- ★caveat: Precise BN は **eval 時 stat のみ**修正で、学習時の重みは padded batch-stat で最適化済 = GN の効果の
  **下界**(GN は学習ダイナミクスも変える)。**但し重みが BN 統計に強く結合**(取り直すと +0.3〜0.75 悪化)=
  **BN は正常機能しており壊れていない** → GN は非レバーの公算大([[exp215]]「壁は情報/信号」とも整合)。
- ★**副産物**: base が exp207 raw を 5桁一致再現 = **exp207 raw bundle と honest OOF 経路の parity を独立確認**
  (deploy 重みの健全性の追加保証)。
- **打ち止め**(ユーザ判断「可能性低いなら打ち止め」)。次は fable2 の**アンカー距離是正**(98%井の train/infer 乖離,
  [[exp215]] で私が上方修正した本命)/ **GR 拡張**へ。
- 再開したい場合: `run217.py`(既に `empty_cache`+BN再計算井サブサンプル+base再利用の OOM 対策済)で full 5-fold 可能
  (但し各 fold ~25分, MPS)。診断結論は 2 fold で確定なので通常は不要。

## ファイル
- `run217.py` … Precise BN 診断(exp207 raw bundle 読込, BN のみ再計算, forward only, OOM 対策済)
- `finalize217.py` → `res_precise_bn_partial.json` / `fig_exp217_precise_bn.png` … 2-fold 確定結果+図
