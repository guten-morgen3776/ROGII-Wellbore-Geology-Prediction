# exp153 — Formation-membership reframe (discrete classification instead of continuous TVT regression)

## 施策
連続TVT回帰の代わりに、各eval点で**地層(formation)を分類**し、型井(typewell)の
Geology→TVTバンド対応で formation→TVT に写像する離散リフレーム。GR多義性・近傍井ギャップ
という壁を「分類問題」に置き換えれば綺麗/頑健になるか? を honest 773 CV で検証。

## 結論: NO-GO（壁を消さず relocate するだけ）。best honest CV ≈ 15.88 ≈ persistence、exp116(12.15)に遠く及ばず。

## 数理的決定打（measured, leak-free）
1. **eval zone の 95.2% は PS と同一 formation**（EGFDL geosteer, 全体の 84.8% が EGFDL）。
   → 離散ラベルは坑井ごとほぼ定数 = persistence(delta 0)。分類で得られる情報がほぼ無い。
2. **ORACLE formation でも persistence を超えない**:
   - band-midpoint予測: 22.50（level破棄で persistence 15.91 より悪化）
   - anchored band-midpoint-diff（PS formation基準の相対バンド差）: 16.09（5%のcrossingで16ft段差がovershoot、DIFF点で oracle 32.2 > persist 30.3）
3. **分散分解**: oracle per-(well,formation)平均は分散の71.4%除去(resid 8.51)だが、
   oracle per-WELL平均(level)だけで既に67.7%除去(resid 9.04)。
   → **formationが level を超えて足す情報はわずか3.6%**。支配信号は連続な per-well level offset。
4. **leak-free GR-match分類器**（±40ft窓で型井GR最近傍→formation/TVT）: raw 23.32、
   persistenceへ収縮しても最適 a≈0（a=0.1で15.88が頭打ち、a≥0.2で悪化）。
   = exp073/074/122 の dominance≈1.10 / 過少決定GR の壁が**分類ステップに移動しただけ**。

## なぜ離散化が効かないか
TVTの真の変動は (a) per-well level offset + (b) within-well scatter(floor 9.04ft)で、
**両方とも連続量**。95%単一地層ゆえ離散ラベルは坑井内ほぼ定数→(a)(b)どちらも捉えられない。
exp116の幾何式が勝つのは連続幾何(ΔZ+dip)を使うから。離散化は多義性を消さず再配置する。

## 期待transfer
best practical = persistence(a≈0) ゆえ提出する意味なし(LB≈15.88、exp116 LB11.99に劣る)。

## scripts
- exp153_oracle_ceiling.py … oracle formation天井 + 分布
- exp153_anchored.py … PS基準anchored相対バンド差 oracle
- exp153_within.py … 分散分解(level vs formation)
- exp153_leakfree.py … leak-free GR-match分類器の honest CV

---

# exp153b — EGFDL-restricted GR registration reframe (姉妹検証, 別エージェント)

## 施策
formation-classification(上記)と相補。~93% が EGFDL に geosteer される事実を使い、
**GR レジストレーションを EGFDL サブ区間に限定**してフルカラムより posed を良くし、
absolute TVT を絞れるか検証。exp116(12.15)を超えるか。

## 結果(honest 773 pooled CV, delta空間, persistence sanity=15.9099)

| アプローチ | CV | 備考 |
|---|---|---|
| exp116 prior alone(再現) | **12.1561** | =brief 12.15 ✓ |
| naive nearest-GR, full-column | 282.17 | 破綻 |
| naive nearest-GR, **EGFDL-restrict** | 50.30 | restrict で大幅改善も依然破綻 |
| windowed match (W5-10, +anchor) | 33-37 | persistence に大敗 |
| windowed match + 強shrink alpha0.3 | 15.90 | persistence 同等(利得≈0) |
| **EGFDL gradient corr on persistence** | 15.905 | gain **-0.0045**(ノイズ) |
| **EGFDL gradient corr on exp116** | 12.153 | gain **-0.0035**(ノイズ) |
| EGFDL-center anchored level(per-well const) | 47.33 | 破綻(true-vs-pred corr 0.228) |
| 定数level GR-match(eval中央値) | 20.83 | persistence より悪化 |

## 機序(なぜ floor するか — 正確に)
reframe は **posedness を実改善**: EGFDL 窓内 dominance(2nd/1st GR-mismatch比)=
**1.845**(フルカラム exp074=1.10)。局所では GR マッチが遥かに一意=**仮説は正しい**。
だが利得ゼロ。3つの irreducible 壁:
1. **オラクル天井 4.36ft**: 真TVT±8ft窓内 nearest-GR でも RMS 4.36ft。
2. **cross-well GR fidelity 12.0 API**(exp073 の 11.6 と同等): 真TVTでサンプルしても
   eval GR と 12 API ずれる=型井は別物理井で絶対測位不能。
3. **level offset**: 13% の井で eval TVT が型井 EGFDL レンジの完全外(frac=0)。
**決定的分解**: EGFDL gradient correction と真残差の corr=**0.033 → R²=0.0011**、
最小二乗最適 alpha=0.074(≒ゼロ縮約)。補正信号 std 5.4ft はほぼ全ノイズ(残差 12.2ft)。

## 結論
**geosteer single-formation reframe は exp116(12.15)を超えない。NO-GO。**
EGFDL限定で多義性は下がる(dominance 1.10→1.85)が、律速は多義性でなく
**cross-well GR fidelity(12 API)= per-well level offset の irreducibility**
(exp073/105/106/141/151 と完全整合)。GR は ~1 API/level の一致は出すが TVT を絞れない。
転移: median per-well delta=0.000(全 thin-tail)で利得が出ても非転移。提出価値なし。

## scripts (exp153b)
- exp153_egfdl_registration.py … naive full vs EGFDL-restrict nearest-GR
- exp153_windowed_reg.py … windowed/soft/anchor/shrink 変種
- exp153_oracle_dominance.py … oracle天井/dominance/cross-well GR fidelity 診断
- exp153_vec_gradient.py … 全ベクトル化 EGFDL gradient correction(persist/exp116 prior)
- exp153_egfdl_anchor.py … build-anchored EGFDL-center per-well level
- exp153_correction_on_prior.py … 定数level GR-match
