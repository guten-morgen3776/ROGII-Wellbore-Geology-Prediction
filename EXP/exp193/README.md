# exp193 — PF 遷移(measurement 間モーション)の物理補正候補の列挙と検証

## 施策
競合 daulettoibazar(Public LB 53位)の writeup で唯一 construction を伏せた
**「Fix 2 = correct an assumption in how the trackers move between measurements」**
(= 我々が「レバー1」と呼ぶもの)に対応する、**PF 遷移(predict)ステップの物理補正候補**を
列挙し、full-773 honest CV でそれぞれ検証する。

PF 遷移(lb7295 系トラッカ, [EXP/exp160/pf_numba.py](../exp160/pf_numba.py)):
```
rate = MOM*rate + VN*randn          # MOM=0.998, dip の momentum walk(attractor=0)
pos  = pos + rate*dm + PN*randn     # pos=EGFDL=TVT+Z が rate*dMD で前進
tvt  = clip(pos - z, lo, hi)        # TVT = pos - Z(既知 Z を観測時に使用, exp116 恒等式)
```

## 候補設計プロセス
6視点(幾何/drift-leash/構造anchor/process-noise/方位/free-hunt)を **workflow で並列導出→
敵対 critique→統合ランク**(13 agents, 954k tokens, 各 agent が 773井で実測+過去exp精査)。

### ★決定的な発見(critique が実測で確定)
1. **dm ≡ 1.0(全773井・全ステップ)**。eval ゾーンは 1ft 刻み MD で連続 → `dMD`/`dHoriz`/`√dm`
   系は**すべて bit-exact no-op**。幾何補正(dHoriz)・ノイズ距離scaling は**構造的に無効**。
2. **rate の attractor が 0 = pos-freeze で物理的に誤り**。`rate=MOM*rate` は rate を **0** へ revert
   するが、pos(EGFDL)凍結は TVT=pos−Z を **−Σdz だけ一方向 drift** させる(ラテラルは傾斜地層を
   追うため; median|net dZ|≈160ft, = [[exp151]] の実測 −7.7ft drift)。**flat-TVT(dTVT→0)には
   rate→g=dz/dMD が必要**。← これが本命レバー。
3. **MOM は exp020 が既に byte-identical に sweep 済**。mom-down は破滅(mom≈0.996→14.5,
   mom≈0.994→20)、唯一 favorable な方向は UP(0.9996)だが利得は robust_thresh 由来の thin-tail。
   dip autocorr 実測 MOM_ols≈0.9975 で **MOM=0.998 は既にデータ整合** → drift-leash 仮説は反証。
4. **ir-anchor は既知の破滅トラップ**(PS slope 永続外挿 = RMSE~124 クラス、[[exp123]] passive 失敗と同型)。

### 候補ランク(統合結果)
| rank | 候補 | ノブ | 予測 | 判定根拠 |
|---|---|---|---|---|
| **1** | **revert-to-g(flat-TVT attractor)** | `revert_target='g'`: `rate = mom·rate + (1−mom)·mu_g + vn·randn`(retention=mom 据置, attractor 0→g) | **diffuse −0.1〜−0.4**(exp098 flat-motion-prior −0.75 相当もあり) | 未検・恒等式&LSO安全・in-component(daulettoibazar Fix2 プロファイル)。mu_g=既知Zの trailing median(dz/dm) |
| 2 | ir-seed-shrink | `ir_shrink∈{0.5,0.25,0.0}`: `rate=ir_shrink·ir+0.01·randn` | 小 diffuse −0.05〜−0.15(seed noise 帯内の恐れ) | 未検・恒等式&LSO安全だが rank1 に従属。revg 上で上乗せ検証 |
| DROP | G-dHoriz | motion∝dHoriz | \|Δ\|<0.07(dm≡1) | 幾何 no-op。sanity のみ |
| DROP | A0 mom-down / rev0 | mom↓ | 破滅 | exp020 既測(mom0.996→14.5) |
| DROP | A-ir-anchor | rate→ir | +大(破滅) | slope外挿トラップ。falsification 用に revir_k05 1本のみ |
| DROP | N-noise / Z-azimuth | √dm / 方位 | no-op | dm≡1 / 振幅0.4% < RNG floor |

## エンジン / harness
- [pf_motion.py](pf_motion.py): 1エンジンで全ノブをトグル。RNG 引き順を保存 → **base cfg は
  pf_vec bitexact と max\|Δ\|=0.000e+00(exp011 厳密一致)**。各候補は同一 seeds(PCG 0..127)で1ノブだけ変更。
- [pf_common193.py](pf_common193.py): exp160 prep + X,Y / per-step dz / dhoriz / ir_horiz / **mu_g**。
- [run193.py](run193.py) full-773 honest CV(per-well SSE 保存) / [analyze.py](analyze.py) diffuse↔thin-tail 分類。
- **A/B 比較点は base 11.0791 のみ**(numba 正準 10.7248 は別 RNG draw = exp186 +0.35 engine gap で混同禁止)。

## 結果(full-773 honest, PCG seeds 0..127)
| cfg | pooled PF | Δ vs base | impr/wor | 判定 |
|---|---|---|---|---|
| **base**(exp011 bit一致) | **11.0791** | — | — | 集計健全 ✓(persist 15.9099) |
| revg(flat-TVT attractor, mom0.998) | 11.0718 | **−0.0073** | 395/378 | ⚠**NEUTRAL(wash)** RNG noise 内・非 diffuse(top5%share 0.65) |
| revg_m95(強 flat 引き mom0.95) | 15.8563 | **+4.78** | — | 🔴**破滅**。rate が flat-TVT 固定→ほぼ persistence(15.91)へ潰れる=attractor が wash の直接証拠 |
| ir05(ir_shrink 0.5) | 11.0396 | **−0.0395** | — | 唯一プラスだが seed-draw noise(±0.08〜0.35)内・単一 bank で識別不能 |
| ir025(ir_shrink 0.25) | 11.1495 | +0.0704 | — | **悪化**(縮めすぎ=非単調)→ ir_shrink は robust レバーでない |
| revg_raw / revg_ir05 | — | — | — | 打切り(結論確定のため未完)|

### revg 診断(なぜ neutral か)= 高分散ゼロ平均の wash
- attractor は意味あり: base(rate→0=pos-freeze)は eval で **median 150ft / p90 219ft も TVT を一方向 drift**(=[[exp151]] の drift 正体)。mu_g≈0.03。
- だが revg は**勝ち負けが相殺**:
  - base が over-drift する井を劇的救済(708caea9 46.4→16.4 −30ft / b3388334 26→3.9)
  - **base が正確だった井を破壊=破滅井新生**(ba48188d 6.7→**46.7** +40 / 2fd68f7b 9.9→48 / 9d5e14d4 2.5→16.5)
- 機序: flat-TVT を強制すると**真に dip する井**を壊し、GR は aliasing で arbitrate できない(curvature r²=0=どの井が dip か予測不能)。[[exp144]]/[[exp161]] の破滅井新生と同型。standalone レバー不成立。

## 結論(NO-GO 確定)
**PF 遷移(daulettoibazar Fix2「measurement 間モーション」)には identity/LSO 安全な diffuse honest レバーは無い**:
- **幾何 / ノイズ距離scaling** → dm≡1.0(全773井)で **bit-exact no-op**
- **mom-down(drift leash)** → exp020 既測の破滅(revg_m95=強引きで実測 15.86 も追認)
- **ir-anchor** → PS slope 永続外挿トラップ
- **flat-TVT attractor(revg)** → **wash**(over-drift 井を −30ft 救済も真dip井を +40ft 破壊し相殺、破滅井新生)。curvature r²=0 で「どの井が dip か」が予測不能なのが根本
- **ir_shrink** → −0.04(0.5)/ +0.07(0.25)の**非単調・seed noise 内**=robust レバーでない

= [[exp184-pf-variants-gpu-faithful-thin-tail]]「PF内部ノブ打止め」を遷移(predict)側でも確認。daulettoibazar の
Fix2 が仮にこの系でも、彼らの実利得(chain−0.26/LSO−0.33 の diffuse)は**コンバイナ/信頼度で arbitrate した部分**
由来の公算(単なる遷移補正では wash)。**本線は遷移でなく、複数推定器の blend / arbitration に残る**([[exp178-lb-optimal-3arm-blend]])。

### 副産物(再利用可)
- パラメトリック PF エンジン([pf_motion.py](pf_motion.py)): base が exp011 ビット一致のまま遷移ノブ(mom/vn/pn/attractor/ir_shrink/motion_dist/noise_scale)を1軸トグル。将来の PF 遷移実験の土台。
- **dm≡1.0** の確定(eval は 1ft 刻み MD 連続)= 今後 dMD ベースの補正を提案しない根拠。
- `pos=EGFDL` の attractor は **0(pos-freeze)であって flat-TVT でない**という遷移の性質を明文化。

## 参照
[[exp151-nonfault-divergence-is-underdetermination-plus-motion]] / [[exp154-problem-is-path-integral-extrapolation]] /
[[exp098-hgb-motion-pf-gr-hurts-good-prior]](flat motion prior −0.75) / [[exp116-tvt-egfdl-z-identity]] /
exp020(MOM sweep 既測) / [[exp149-kde-proposal-pf-thin-tail]] / [[exp186-cap-precision-not-the-shift-rng-is]]
