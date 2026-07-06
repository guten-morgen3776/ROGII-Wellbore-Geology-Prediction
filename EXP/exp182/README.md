# exp182 — Gold prefix-cal を「水平ラテラルのみ」で較正する版で再計測

## 施策(ユーザー依頼)

> exp094 の Gold prefix-cal honest は prefix を「既知TVT(TVT_input notna)の**全行**」で取っており、
> **垂直ビルド区間まで含めて** poly fit・backtest に食わせていた。評価ゾーンは 100% 水平なのだから、
> **prefix として使うのは既知区間 かつ 水平区間であるべき**。水平ラテラルのみで較正した版で再計測せよ。

## 問題の所在(なぜ水平で絞るべきか)

- exp094 `exp094_run.py:78` = `kn = hw[hw["TVT_input"].notna()]` → prefix = 既知**全行**。
- pre-PS(prefix)中央 **1,703行**のうち **水平ラテラルは中央 698行(41%)、残り 59% は垂直ビルド**
  ([[data-preps-includes-build-and-lateral]]、本 exp `lat_stats` で実測)。評価ゾーンは全て水平。
- `u = TVT + Z` を MD の関数として見ると、ビルド区間は Z が MD あたり急変=急な傾き/曲率、
  水平ラテラル/eval はほぼ平坦。両者を混ぜて低次poly を当てると **(a) fit がビルドの急トレンドに歪む**。
- さらに backtest の cut = `全既知長 × (0.55, 0.70, 0.84)`([postproc.py:195](../exp094/postproc.py#L195))は、
  ビルドが 59% を占めるため **0.55/0.70 の cut がビルド区間内に落ちる** → holdout backtest が
  「ビルドに fit してビルド→ラテラルの折れ目を跨いで外挿」する幾何的に無意味な検証になり、
  **実 eval タスク(PSからの水平外挿)に相似しない**。persistence default(cut点値=ビルド途中のZ位置)も eval の代理にならない。
- = exp174 が online-training augmentation で踏んで潰した「ビルド汚染」と**同型**
  ([[exp174-online-training-nogo-for-hgb]]: 素朴 k 打切りが垂直ビルドを掴み合成 target が 50倍汚染 → `incl≥85° 水平のみで打切る`修正で機能)。

## 実装

exp094 の Gold ハーネス(`postproc.gold_honest_well` / profiles / cut / candidate)を**完全据え置き**、
**prefix(known_md/z/tvt)だけ** を exp174 と厳密同一の水平マスクに制限:

```python
def incl_deg(df):                                  # exp174 build_aug_feats.incl_deg と同一
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))         # ~0°=垂直, ~90°=水平
hor = incl >= 85.0
il = argmax(hor)                                    # 最初の水平行(full-well index)
kn_lat = cal[searchsorted(cal, il):]                # 既知行のうち水平ラテラルに属するものだけ
```

- **anchor(`last_known_tvt` = PS点値 = 全既知の最後)は不変**。制限したのは較正データのみで、寄せ先(persistence anchor)は同じ。
- eval(MD/Z)も不変(元々全水平)。**leak なし**(採否は可視prefixのみ・target は評価にのみ使用)。
- A/B: **control = full-prefix(exp094 の `gold_geom_cache.npz` 再現)** vs **treatment = horizontal-only**。同一 harness・同一 blend・同一 bootstrap。

再現: `EXP/exp008/.venv/bin/python EXP/exp182/exp182_run.py && python EXP/exp182/plot.py`

## 結果(honest 773井プール RMSE / baseline = exp075 blend 8.2582 / bootstrap P(gain))

`exp182_results.csv` / `fig_exp182.png`。lat_stats: full_known 中央 1703行 / lat_known 中央 698行 / lat比中央 0.409 / 水平ラテラル<40行の井 4本。

| profile | full-prefix (exp094) | horizontal-only | Δ(hor vs blend) | ダメージ削減 | P(gain) | CI(Δ) |
|---|---|---|---|---|---|---|
| conservative | 8.5523 (+0.294) | **8.4032** | **+0.145** | **−51%** | 0.00 | [+0.057, +0.241] |
| balanced | 9.5671 (+1.309) | 8.8578 | +0.600 | −54% | 0.00 | [+0.393, +0.850] |
| aggressive | 12.6776 (+4.420) | 10.7128 | +2.455 | −44% | 0.00 | [+1.935, +2.995] |

**control は exp094 を厳密再現**(8.5523/9.5671/12.6776・conservative worse=62.9%/mean+0.799 も一致)= harness 一致の検算。

### 適用挙動の変化(conservative)

- 発火井 **267 → 178本**(誤発火が減少)、moved 33.3% → **22.5%**、mean_dRMSE +0.799 → **+0.550**、適用井の悪化率 62.9% → **59.6%**。
- gated が 321 → 427 に増加 = ビルド汚染で誤って「勝つ」と判定されていた井がゲートで正しく弾かれるようになった。

## 結論 = 🟡 ユーザー指摘は正しい(ビルド汚染が実害)。だが Gold は依然 net 負 = **NO-GO 据え置き**

- **✅ 指摘は的中**: 水平ラテラルのみで較正すると **全 profile でダメージが約半減**(conservative +0.294→+0.145=−51%)。
  ビルド汚染(fit歪み + backtest cut がビルドに落ちる)は実在し、exp094 の Gold 悪化の**約半分はこれが原因**だった。
  exp094 の「Gold honest = 悪化」は**フェアな較正でなかった**版の測定、という補正が入る。
- **🔴 だが本質は残る**: 最良(horizontal conservative)でも **+0.145ft 悪化・P(gain)=0.00・CI 厳密正**、適用178井の **59.6% が悪化**。
  残差の理由は当初から予告した **prefix≠eval の外挿距離ギャップ**: backtest は「ラテラル内の near 外挿(数百ft)」だが
  eval は「PS からの far 外挿(数千ft・隠し末尾中央4,840行)」。水平で幾何を揃えても、**prefixで勝つ poly が eval で勝つ保証は無い**。
  加えて default を persistence(弱)にせざるを得ず誤発火が残る + 生 blend(exp041 gated物理+HGB)が既に drift を良く捉えており cruder poly に寄せると劣化、という exp094 の②③機序は水平化でも解消しない。
- **採否**: 後処理で採用は **projection(deg4)のみ**据え置き([[exp094]])。Gold は水平版でも提出土台(exp075 blend 8.2582)を割れない。
  ただし「ビルド汚染で半分損していた」事実は記録価値あり = 将来 Gold 系/prefix 較正を再訪する時は**必ず水平ラテラルで切る**こと。

## ファイル
- `exp182_run.py` — control(full-prefix, exp094 cache)+ treatment(horizontal-only)を honest 773 で A/B、`exp182_results.csv` 出力。
- `plot.py` → `fig_exp182.png`(pooled 棒 + Δ削減率)。
- `gold_geom_hor_cache.npz` — 水平限定 prefix geom キャッシュ(773井, incl>=85°)+ lat_stats。
- `exp182_results.csv` — 全結果(method/params/pooled/Δ/P_gain/CI)。

### honest 性・健全性
- flat persistence = 15.9099(公式773一致)、blend = 8.2582(exp075 blend 一致)を毎回 assert。
- control が exp094 の Gold 3 profile を厳密再現 = ハーネスが exp094 と同一である検算。
- 水平マスクは exp174 `incl_deg`/`lateral_split_ks` と同一定義(incl>=85°)。anchor 不変・eval 不変・leak なし。
