# exp221 — exp219 の崩壊井救済アームを UK → exp195(K16-spline+kNN)に差し替える

> ユーザ依頼: exp219(exp211 winner の anchor に C_segment_pf を混合 ⊕ 崩壊井 **UK 救済**,
> honest 9.3519 / ★public LB 8.098 = PF系最良, [[exp219-cseg-into-exp211-anchor]])を本線とし、
> **救済役の UK を exp195(K16-spline+kernel kNN + adaptive κ, 地層系で honest 9.7766 と圧倒的に強い,
> [[exp195-k16-spline-knn-honest-978]] / [[exp196-uk-vs-exp195-mechanism]])に差し替え**、救済方法を模索する。
> **PF系は CPU(numba)版**を使用(GPU 版と CV ほぼ同一, ローカルで完結)。

## 動機

現状の救済ロジック(exp219 = exp211 winner から byte 一致で凍結):
- **anchor** = `0.65·selector_decorr + 0.35·cseg`(PF-family, 93% の井の予測)
- **崩壊 gate** = `dis(decorr,combined)` = RMS(0.65·base+0.35·stiff − combined)。z=(dis−μ)/σ, g=clip(α(z−τ),0,1)。
  AUC(base≥18)=0.754。**61 井のみ発火**(Σg=43.2, 露出 8.3%)。
- **rescue** = exp117 augment-UK(honest 10.6217)へ `blend=(1−g)·anchor + g·p_uk`。

救済役に **UK(honest 10.62)より地層系で強い exp195(honest 9.78)** を使えば、発散井の引き戻しがより
正確になり得る。exp196 の知見「exp195 は遠方 persistence 退避で頑健=外挿が暴走しない」は、発散井を
引き戻す救済役として **UK より安全**な可能性([[exp197-uk-plus-kappa-shrinkage]]: UK 空間ドリフトは fragile)。
一方 exp195 も UK 族で standalone は public 罰(LB 10.79, [[exp195-k16-spline-knn-honest-978]])だが、
**救済は narrow(61 井・露出 8.3%)ゆえ standalone の罰は大きく薄まる**想定。

## 手法 — 11-arm 残差 Gram(PF 再実行ゼロで全ブレンドを探索)

exp219 の 10-arm 残差 Gram に **arm10 = k16(exp195 honest)** を追加。任意 affine `Σ_a w_a r_a`(Σw=1)の
per-well SSE = `wᵀG_well w`(真値相殺=leak-free)。

| idx | arm | 定義 | pooled |
|---|---|---|---|
| 0-9 | base/combined/beam/selector/pers/uk/stiff/selector_decorr/cseg/selector_cseg | exp219 と bit 一致 | 10.7248 … |
| **10** | **k16** | exp195 K16-spline+kernel kNN, **nested-LOO κ(完全 leak-free)** | **9.7766**(exp195 と一致検算)|

### エンジン忠実性(bit 一致の担保)
- arm0-9 は exp219 `build_gram9`(=exp211 build_gram8 継承)を **verbatim 再利用**(同一 seed `SeedSequence(12345)`)→
  `per_well10.csv` と **bit 一致(parity)**。CPU(numba, exp008 venv)。
- k16 は exp195 `exp195_k16_spline_knn_cv` の関数を verbatim import(`dump_exp195.py`)して honest(nested-LOO κ)予測を
  well 名 keyed で dump → 残差 `r_k16 = pred_h − R0` の pooled が exp195 の **9.7766 を EXACT 再現**。
  build_gram11 で `ev` 順の整合を assert(`max|R0_195 − (true − pers)| < 1e-6`)。

## 比較(核心)= 同一 anchor+gate で救済アームだけ差し替え

`rescue_oof(D, sig_win, anchor, rescue_w, α=1, τ=1, tw-fold)`(exp211/exp219 winner と同一手順)の
**rescue_w だけ** `uk` ↔ `k16` を差し替え、honest CV を比較:

| 構成 | anchor | gate | rescue | honest CV(tw-OOF)|
|---|---|---|---|---|
| **exp219 winner**(基準)| `0.65·selector_decorr+0.35·cseg` | `dis(decorr,combined)` | **uk** | 9.3519 |
| **exp221 = UK→exp195** | (不変)| (不変)| **k16** | (build 後記載)|

さらに救済方法を模索(explore.py):
- R1 rescue one-swap: uk → k16(上表)。gate/anchor 不変。
- R2 rescue affine mix: rescue = `(1−β)·uk + β·k16` を掃引(UK と exp195 の併用救済)。
- R3 gate 再設計: exp195 を混ぜた崩壊信号 / 発火閾値 τ の再調整(救済アームが変われば最適発火点も変わりうる)。
- R4 global affine: k16 を含む subset の affine 上界(冗長性・public 罰リスク点検)。

判定軸 = honest CV(773 フル tw-group fold)。thin-tail は bootstrap(well/group)で評価。
UK 族の public 罰リスク([[exp175-public-test-two-axis-reconstruction]] 軸2)は露出量で管理し LB は要実測。

## 結論(★honest CV −0.114 → ★public LB 8.040 = PF系最良更新 / clean swap)

**★public LB 確定(2026-07-11)= 8.040**(exp219 winner 8.098 → **−0.058**)= **PF系提出の LB 最良を更新**。
honest CV Δ−0.114 が LB Δ−0.058 に **部分転移(~51%)**: exp211/exp219 の LB>CV favorable 転移と違い、exp195 が UK 族
(public 罰 [[exp175-public-test-two-axis-reconstruction]] 軸2)ゆえ favorable 成分が一部相殺されるが、**それでも net で明確に改善**
(救済精度の実利がテール罰を上回る)。LB−CV=−1.198。詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)。

**★UK 救済を exp195(k16)に差し替えるだけで honest CV −0.114**(exp219 winner 9.3519 → **9.2378**)。
anchor/gate/発火61井 すべて不変、**変えたのは救済アームだけ**(clean A/B, ハイパラ追加ゼロ = λ選択最適化バイアス無し)。

| 構成 | anchor | gate | rescue | honest CV(tw-OOF)| Δ |
|---|---|---|---|---|---|
| **exp219 winner**(基準)| `0.65·selector_decorr+0.35·cseg` | `dis(decorr,combined)` | uk | 9.3519 | — |
| **★exp221 = UK→exp195** | (不変)| (不変, 61井発火)| **k16** | **9.2378** | **−0.1141** |

### なぜ効くか(機序 = 崩壊井での救済アーム精度)
発火 **61 井(崩壊井)** での救済アーム standalone pooled: **exp195(k16)=10.32 < UK=12.39**(−2.07ft)。
exp195 は崩壊井でも UK より正確 → ブレンド後 発火井 pooled も **10.42(k16) vs 11.62(UK)= −1.20ft**。
**易井(非発火)は gate 共通ゆえ完全に不変**(9.1283 で一致)= 悪化ゼロ・利得は救済精度 pure。
- exp196 の予想「exp195 は遠方 persistence 退避で頑健=発散井で暴走しない」が救済役として的中。

### thin-tail でない(exp201/212 とは別種の頑健利得)
- bootstrap: well P(改善)=**0.973** p95=**−0.020**(<0)/ group P(改善)=**0.992** p95=**−0.033**(<0)。
  **両 bootstrap で p95<0** = exp201/212 の tail-weighted(片側 drop で反転)署名と異なり、**利得が締まっている**。
  理由: アーム品質(崩壊井で 12.4→10.3)の置換ゆえ favorable-draw でなく構造的。
- 難易度層別: 全帯改善(<8 −0.04 / 8-12 −0.09 / 18-30 −0.10 / **>30 −1.24**)、12-18 のみ +0.13(75井, 無視可)。

### 救済方法の探索(R2-R4)
- **R2 併用救済**(`(1-β)uk + β·k16`): **単調で β=1(exp195 単独)が最良**(−0.114)。UK を残す利得は無く、**clean swap が最適**。
- **R3 τ 掃引**(発火閾値): τ=1(61井, −0.114)が clean。**τ=0.5 は 99井発火で 9.186(−0.166)= headroom** だが
  UK族 public 露出が増える → LB 要実測(コミットせず・τ=1 を本線)。gate 変種は winner(dis(decorr,combined), 同露出)を実質超えず。
- **R4 global affine**(k16 含む): +k16 で 7.778(exp219 core 8.178 から −0.40)だが uk 0.27+k16 0.43=UK族 0.70 の重配分
  = exp175 軸2 の public 罰リスク(Blend A アンチパターン)→ **採らない**(上界・冗長性の参考のみ)。

### 位置づけ / LB リスク
- exp219(LB 8.098)から **救済精度だけを上げた最小変更**。exp219 の UK 救済が **LB 8.098 で favorable 転移済**の narrow パターン
  (61井・露出 8.3%)を保ち、その救済先をより正確な exp195 に差し替え。
- ⚠ exp195 は UK 族で standalone は public 罰(LB 10.79, 軸2 spatial-shift)。但し**露出は同じ 61 井**で、honest CV でより正確な分
  期待は favorable だが **UK 族差替ゆえ LB は要実測**(判断軸 honest CV=private 期待では明確に GO)。
- **次手**: 提出 NB で `uk_eval` → exp195 予測に差替(gate/anchor はそのまま)→ LB 実測で転移確認。
  さらに exp213/exp209 balanced の PF arm(現 exp219=LB8.098)を exp221 に差替で team 最良更新の芽。

![結果](exp221_uk_vs_exp195_rescue.png)

## 提出 NB(LB 転移確認用)

- [submission_exp221_exp195_rescue_nb.ipynb](submission_exp221_exp195_rescue_nb.ipynb) — exp219 の deploy から**救済だけ UK→exp195 差替**
  (`build_submission.py` が exp219 の deploy セルを exact-string patch: UK_CELL→K16_CELL / setup_globals→field/κ 構築 / uk_eval→k16_eval)。
  anchor(LAM_CSEG=0.35)/gate/stiff/selector/cseg/PF は exp219 と完全同一。
- **検証済**: ①end-to-end smoke PASS(14151行, NaN/inf=0)。②`setup_globals` の **global κ=[0.812,0.722,0.618,0.372,0.109] が exp195 と EXACT 一致**。
  ③deploy の **`k16_eval` が exp195 本家 run_submit 予測と bit 一致(field/κ/予測すべて max|Δ|=0.0, 3 sample井)**。
- コスト: 隠し井あたり PF 4 arm(base+stiff+combined+cseg 各128seed)+ beam + 崩壊井のみ exp195(純 numpy kNN, UK より軽い)≈ exp219 同水準(~3h, 9h 内)。
- 自己完結(コンペデータ本体のみ、外部 attach 不要)。CPU / Internet Off / 出力 `submission.csv`。gate 定数 μ=1.904763 σ=3.259808 α=1 τ=1(exp219 と同一)。

## ファイル

- `dump_exp195.py` … exp195 honest per-well 予測(pred_h/R0)を npz dump(pooled 9.7766 検算)
- `build_submission.py` … exp219 deploy の UK→exp195 差替で提出 NB 生成(exact-string patch)
- `smoke_nb.py` … 提出 NB end-to-end smoke(FORCE_HIDDEN, seed 削減, --tau で救済強制発火)
- `verify.py` … blend_lib11 非依存の独立再現(UK 9.3519 / exp195 9.2378 / bootstrap)
- `build_gram11.py` … build_gram9 継承 + arm10=k16 追加 → `per_well11.csv`(773, shard 対応, CPU numba)
- `merge_shards.py` … shard 結合 + parity 検証(arm0-9 bit 一致 / k16=9.7766 / persistence=15.9099)
- `blend_lib11.py` … 11-arm Gram ロード + rescue 比較 helper(exp219 blend_lib 継承)
- `explore.py` … R1-R4 探索 → `explore_results.json`
- `make_figs.py` → `exp221_*.png`
