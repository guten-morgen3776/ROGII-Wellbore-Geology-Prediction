# exp204 — WARP 相当ニューラルアーム(dTVT 積分 + アンカー)を純 GR で検証

## 動機

writeup『Wiggle is free』の LB 主役 = **WARP**(dTVT 積分 + typewell cross-attn)。その核心を
再現しつつ、ユーザ仮説「**U2Net が強いのはアーキでなく強い特徴(likpf 等)のおかげ**」
([[exp143-likpf-is-the-strong-feature]])を直接検証する:

> **強い特徴(PF/地層系)を一切使わず、純粋に GR だけで、U2Net アーキの実力を測る。**

U2Net アーキは洗練されているのでバックボーンとして流用(ユーザ了承)。

## WARP の核心(writeup line 417 を忠実に)

> predicts a per-step derivative dTVT, integrates it by cumulative sum anchored at the
> last known TVT, and treats GR only as a weak corrector via cross-attention to the typewell.
> well-conditioned (it cannot drift far from the anchor).

→ 3 点を実装:
1. **dTVT 増分予測**: ネットは per-position の増分を出す。
2. **cumsum 積分(アンカー)**: last known TVT を起点に累積和 → well-conditioned(アンカーから
   離れられない)。最終 conv を微小初期化 → 初期予測 ≈ persistence(良い事前)。
3. **typewell cross-attention**: 生 GR だけでは dip 盲目([[exp101-gr-pos-is-tvt-relabeled]]:
   ΔGR は dip 変換に dGR/dTVT 必須)なので、typewell(GR vs TVT)を ruler として cross-attn。

## 入力(純 GR + 幾何 + typewell ruler のみ。PF/地層/likpf/beam/dtw は無し)

- GR 系(7ch): hgr, gr_d1, gr_d2, gr_env(rolling max), gr_sm5, gr_sm15, gr_lstd
- 幾何系(8ch): z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth
- typewell ruler: (tw_gr, tw_tvt_rel) を固定 T=192 トークンへ resample、cross-attn の key/value
- **合計 in_ch=15**(exp140 の 56ch から強い 41ch を除去)

## 手法

- backbone = exp140 `SCA_U2Net_Reg`(1D SCA-U2Net, 6段, deep supervision)を in_ch=15+ctx で流用。
- 訓練 = ランダムクロップ(L_max, ERF~150点 [[exp146]] なので情報損失なし)で増分→cumsum 積分、
  積分済み delta に deep-supervision masked RMSE。推論 = 全 eval を1パスで cumsum(実アンカー起点)。
- honest CV = exp140 と**同一 recovered_fold 分割**([[exp141]] 同一分割の鉄則)。fold0 で方向確認
  → 有望なら 5-fold OOF。判定は pooled TVT RMSE、flat persistence=15.9099 を毎回併記。
- device=**MPS**(CLAUDE.md 準拠)。
- ablation: `--no-typewell`(生 GR のみ)で typewell ruler の寄与を切り分け。

## ファイル

- `build_gr_features.py` → `gr_features_cache.pkl` … 純 GR+幾何 15ch + typewell トークン(773井)。
- `warp_model.py` … TypewellCrossAttn + WARP_U2Net(cumsum 積分ヘッド) + 積分 deep-sup loss。
- `train_warp.py` … クロップ訓練 + 全井 cumsum 推論 + honest OOF(MPS)。

## 比較の物差し

| 参照 | pooled TVT RMSE |
|---|---|
| flat persistence | 15.9099 |
| isolated PF (exp160) | 10.72 |
| **full-feature U2Net (exp140, 56ch)** | **10.18** |
| writeup WARP (pure GR, 彼らの holdout) | ~11.0 |

**問い**: 純 GR + WARP アーキは ~11(isolated-PF 水準)に届くか? 届けば「アーキ+GRだけで
isolated-PF 級 = U2Net の 10.18 の上積みは特徴由来」を実証(ユーザ仮説を支持)。届かなければ
typewell ruler の実装 or 生 GR の情報限界を示す。

## 結果(5-fold honest OOF, MPS, 40ep, ~8s/ep)

集計健全性: flat persistence=**15.9099**✓(=exp001)。exp140 と同一 recovered_fold 分割。

### (1) standalone: 純GR WARP は PF/full-U2Net に約3ft届かない → ユーザ仮説を支持

| モデル | pooled TVT RMSE |
|---|---|
| flat persistence | 15.9099 |
| 純GR WARP (typewell **OFF**, 生GR+幾何のみ) | 13.5791 |
| **純GR WARP (typewell ON, +ruler)** | **13.1584** |
| isolated PF (exp160) | 10.7248 |
| **full-feature U2Net (exp140, 56ch)** | **10.18** |

分解(writeup『wiggle is free, trend is the wall』の再現):
- flat 15.91 → **13.58** (−2.33): アーキが幾何(z_rel/dzdmd)経由で **−Z の無料 wiggle** + 滑らか trend を抽出。
- → **13.16** (typewell ruler は **−0.42 のみ**): **GR は trend をほとんど動かせない**(GR localization 壁,
  [[exp101-gr-pos-is-tvt-relabeled]]/[[gr-registration-standalone-ceiling]]/writeup §6)。
- → 10.72(PF)/10.18(full-U2Net) の残り約3ft は **強い特徴(likpf 等)が運ぶ**。
- **∴ U2Net の competitive strength はアーキでなく特徴由来**(ユーザ仮説を支持)。ただしアーキが悪い訳では
  なく、生GRの情報天井(~13)が PF/full-U2Net より上にあるだけ(writeup の naive GR 手法は ~30 で崩壊、
  WARP の continuity-anchor は 13 に留める = アーキは有効)。

### (2) ★本命の発見: 弱いが PF と強く脱相関 → ブレンドで −0.91(P=1.0)

| 指標 | 値 |
|---|---|
| WARP↔PF 誤差相関 | **0.4114** (writeup WARP↔pipeline 0.52 より低い=より脱相関) |
| PF×WARP ブレンド (w_pf=0.65) | **9.8169** (PF単体 10.7248, **Δ −0.9079**) |
| bootstrap(B=3000) | Δmean−0.906 95%CI[**−1.25, −0.58**] **P(改善)=1.000** |
| テール集中 | worst10井=30.4% / worst40=70.3% (exp201 の 72%/82% より**広範**) |
| 井別 | 改善419/悪化354, 中央値Δ**−0.18**(median 井も改善) |

- standalone は弱い(13.16)のに、PF と混ぜると **−0.91**(exp201 の同族PFブレンド −0.18 の 5倍、
  かつ P=1.0 で完全有意・広範)。これは **異手法(NN×PF)の真の脱相関**。
- ★**[[exp203]] の結論を裏から実証**: PF 族は corr 0.88 の床(共有 nugget)を割れないが、**別クラスの推定器
  (純GR NN)は corr 0.41 を達成**し大きなブレンド価値を生む。writeup WARP(corr0.52 で LB 主役)の再現。
  「異手法 rescue が唯一」([[exp173]]/[[discussion-stop-reforking-712037]])。

図: `ceiling_ladder.png` / `pf_warp_blend.png`(重み掃引, w_pf=0.65 谷底) / `oof_preds_tw.npz`。

## 結論

- **ユーザ仮説は支持**: 純GR+WARP アーキ standalone=13.16 ≪ full-U2Net 10.18。差の約3ft は特徴(likpf 等)
  由来。アーキ自体は有効(naive GR の 30 崩壊を 13 に抑える)だが、**生GRの情報天井が PF より上**。
  typewell ruler の寄与は −0.42 のみ = GR localization 壁の再確認。
- ★**真の価値は standalone でなく脱相関ブレンド相手**: WARP↔PF corr **0.41**(exp203 の PF族床0.88 を突破)、
  PF×WARP で **−0.91(P=1.0, 広範)**。exp201/exp203 が「PF内では分散削減が飽和」と示したのに対し、
  **本 exp は異手法アームこそ次のレバー**であることを honest CV で実証。
- **次手(要実測)**: (a) この純GR WARP アームを本線ブレンド([[exp178-lb-optimal-3arm-blend]] 8.014 /
  [[exp152-u2net-stack-diversity-blend]])に足し、既存の U2Net/stack アームと非冗長か測る(冗長なら利得縮小
  =writeup full-stack 縮小の再現、非冗長なら実利)。(b) v0 は val 不安定(長尺 cumsum ドリフト)で
  best=12.05 も出た → EMA/drift 減衰/multi-scale GR で standalone・相手性能とも上積み余地(writeup は EMA 併用)。
- 実装 = exp140 U2Net backbone 流用 + typewell cross-attn + cumsum 積分ヘッド(`warp_model.py`)。
  純GR特徴 15ch(`build_gr_features.py`)。MPS 学習(`train_warp.py`)。