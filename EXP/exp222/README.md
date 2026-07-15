# exp222 — exp213 の 2アームを改善版に差替えたブレンド + 最適比率の再探索

> ユーザ依頼: exp213(★team 最良 public LB 7.348 / honest CV+proj safe 7.640, [[exp213-warp-arm-diversity-blend]])
> をベースに、その後 GBDT / PF-family で改善したアーム — **CB の exp218**([[exp218-catboost-swap-within-gain]], LB 8.011)と
> **PF の exp219**([[exp219-cseg-into-exp211-anchor]], LB 8.098)— に **一部アームを差し替えたブレンド版**を作り、
> **アームを差し替えた上で最適なブレンド比率を模索**する。実装 exp222。

## 構成(exp213 からの変更 = 2アーム差替のみ)

| arm | exp213 | **exp222** | honest CV | public LB | 備考 |
|---|---|---|---|---|---|
| pf | exp211 winner(9.579) | **exp219 winner**(cseg anchor)| **9.358** | **8.098** | `0.65·selector_decorr+0.35·cseg` ⊕ UK救済([[exp219]])|
| hgb | exp202 HGB(8.354) | **exp218 CatBoost**(combo)| **8.255**(CPU OOF)| **8.011** | HGB→CB, aug_top50, GPU combo deploy([[exp218]])|
| cnn | exp176(9.259) | exp176(据置)| 9.259 | 9.107 | refined31 U2Net |
| warp | exp207_raw(11.309) | exp207_raw(据置)| 11.309 | 9.422 | 純GR WARP, 最脱相関 ρ0.46-0.53 |
| pers | 0(de-shrink) | 0(据置)| 15.910 | 15.883 | |

**cnn / warp / pers は未変更**(据置)。差し替えたのは pf(exp211→exp219)と hgb(exp202→exp218 CB)の 2本のみ。

## 手法 — exp213 の per-point 残差 Gram 枠を verbatim 流用

exp213 の枠(exp178 per-point 残差 Gram + exp094 projection deg4/raw_w0.30 + anchored-corr LB モデル)を**そのまま**使い、
per-point OOF の 2アームだけ差し替える。任意 affine ブレンド `Σ_a w_a·arm_a`(Σw=1)の honest CV = `wᵀGw`(真値相殺=leak-free)。

- **hgb→CB**: exp218 の `oof_cb__aug_top50.npz['d_sub1']`(per-point delta, standalone 8.2548)を直接差し込むだけ。
- **pf→exp219 winner**: exp219 は per-well Gram(per_well10.csv)しか持たないので **per-point OOF を再生成**。
  exp213 の `oof_pf_arms.npz` が既に per-point の `{selector_decorr, uk, g_r(gate), winner211}` を持つので、
  **足りない cseg のみ** [build_cseg_oof.py](build_cseg_oof.py) で生成(exp219 seg_engine = exp212 seg_pf njit verbatim, 同一
  seed/500粒子/scale5, ~6分)し、delta 空間の恒等式で winner を組む:

  ```
  exp219_winner_pp = (1-g)·(0.65·selector_decorr_pp + 0.35·cseg_pp) + g·uk_pp    (g = fixed-μσ gate g_r, per-well broadcast)
  ```

### エンジン忠実性(bit-parity)
- cseg standalone pooled = **10.6819**(exp212/exp219 arm8 = 10.6820, EXACT 再現)。
- exp219 winner(fixed-μσ)pooled = **9.3577**(exp219 per-fold gate 9.3519 と整合。fixed-μσ が +0.006 高いのは
  winner211 の fixed-μσ 9.5789 vs per-fold 9.5710 と同じパターン)。n_fire(g_r>0)= **62**。
- pf 3部品(selector_decorr / uk / cseg)の per-well SSE が exp219 `per_well10.csv` の g_7_7 / g_5_5 / g_8_8 と
  max_rel ~4e-4(median 3e-5)で一致 = engine parity 担保(残差の ~7e-5 jitter は per_well10 生成時の numba
  float-associativity 由来で uk/selector_decorr にも同様に乗る=集約で相殺、再構成バグではない)。

## ★★実測 public LB(2026-07-11 提出)= team public LB 最良更新

| variant | 重み(warp/pers) | honest CV+proj(=private 期待) | **public LB** | LB−CV | vs exp213 |
|---|---|---|---|---|---|
| **balanced(public 特化)** | warp0.30/−0.20 | 7.5755 | **★7.074** | −0.502 | −0.274(exp213 7.348) |
| **safe(★本命)** | warp0.165/−0.10 | 7.586 | **7.280** | −0.306 | −0.068(exp213 safe 7.348) |
| **private(best CV)** | warp0.23/−0.15 | **7.540** | 7.433 | −0.107 | +0.080(exp213 private 7.353) |

**★★3変種すべて実測 → 2軸(exp175)の綺麗な実証**:
- **balanced が team public LB 最良(7.074, exp213 7.348 → −0.274)**。warp/pf 厚が **public-favorable draw** で映えた(LB−CV −0.502)。予測「~7.0-7.1」的中。
- **safe = public 7.280**(exp213 safe 7.348 を −0.068, 最頑健 warp0.165 構成で robust に更新)。予測「~7.31」的中。
- **private = public 7.433**(best honest CV 7.540 なのに public は最悪)。exp213 private 7.353 → +0.080 悪化=同一重み・良アームでも 52井 draw が less-favorable にブレた。
- **★public 順位は warp 単調でない**: balanced 7.074(warp0.30)< safe 7.280(warp0.165)< private 7.433(warp0.23)。private は warp が多いのに public 悪い →
  **safe/private の public 差 0.15 は 52井 draw ノイズ**(warp/pf 露出ほぼ同等ゆえ系統効果でない)。balanced の突出のみ warp0.30 の系統的 favorable draw。
- **★balanced(7.074)と private(7.433)の public 差 0.359 は honest CV 差 0.036 の ~10倍**=warp 露出が public draw を大きく動かすが **honest CV(private 期待)はほぼ不変**([[exp135-simple-pf-per-well-distribution]] 軸1、判断軸=honest 773 CV の鉄則)。
- **★最終2枠(private スコア対象)の推奨**: honest CV は private 7.540<balanced 7.5755<safe 7.586 で拮抗(spread 0.046)、差別化は頑健性(warp 依存)。
  **safe = robust(最低 warp)+ good public(7.280)+ CV 拮抗の全部入り→本命**。もう1枠は balanced(public 上振れ狙い, 但し最 warp 依存で private 平均回帰リスク大)か private(best raw CV)。
  balanced の public 優位は 52井 draw ゆえ最終選定の主根拠にしない。

## ★結果 — 最適比率は exp213 から不変、差替の利得は「良アームの drop-in」(SHIP-WITH-CAVEAT)

### ★中心結論
**最適ブレンド比率は exp213 とほぼ不変**。arm を差し替えても混合比は動かず、利得は「**同一 recipe でより良いアーム**」から来る:

| 操作点 | 重み(pf/hgb/cnn/warp/pers)| exp213(旧アーム)| **exp222(新アーム)** | Δ |
|---|---|---|---|---|
| **safe(本命)** | 0.22/0.495/0.22/0.165/−0.10 | 7.640 | **7.586** | **−0.054** |
| **private(積極)** | 0.1725/0.5175/0.23/0.23/−0.15 | 7.5717 | **7.540** | **−0.032** |

(いずれも honest 773 CV + exp094 projection。exp213 の実測 LB は safe 7.348 / private 7.353。)

### 差替の内訳(safe raw-CV, [refine222.py](refine222.py)/[verify222.py](verify222.py))
`exp213 base 7.7376 → pf→exp219 のみ 7.6931(−0.045)→ hgb→CB のみ 7.7237(−0.014)→ both 7.6825`。
- **pf(exp219 cseg-anchor)の差替が利得の ~80%**(−0.045)。CB は cnn/pf と ρ0.75 で冗長ゆえ限界利得 −0.014 と小(exp219 次手の
  「残差近接ゆえ限界利得は縮む」を定量確認)。2差替はほぼ加法的(−0.045 + −0.014 ≈ −0.055)。

### 再最適(re-tune)は不要 — むしろ OOS を悪化させる
- unconstrained affine の in-sample 最適は 7.531 だが、**exp213 の固定重みからの上積みは ≤0.01**(ノイズ域)。
- **nested group 5-fold**(fold ごとに重み再選択→held-out 評価): exp222 OOS = **7.7166 > 固定重み 7.6825** =
  re-tune は fold の group 不均衡に overfit して **OOS を悪化**([[exp210]]/[[exp124]] の CV-selected knob anti-transfer と整合)。
  差替の weight-agnostic 内在利得は nested-OOS で **−0.033**(固定重み −0.054 の一部は exp213 固定重みが ~0.02 suboptimal な slack)。
- → **exp213 の検証済み重みをそのまま採用**(良アームの drop-in 利得を得るのが正解、re-tune はしない)。

### 4-lens 敵対検証WF(5 agent, 全数値を独立再現 → SHIP-WITH-CAVEAT)
別実装(blend/search module 非 import)で全 claim を 4dp 再現、winner211 再構成式 maxabs 2e-12、persistence 15.9099=exp001、
alignment byte 一致。**バグ/リーク/整列ミス無し**。

1. **L1 独立再現 = CONFIRMED**: 5アームを raw source から組み直し、C1-C4 を EXACT 再現。blend(7.6825)は全単一アーム(最良 8.2548)を上回る。
2. **L2 pf 再構成忠実性 = CONFIRMED**: 再構成式は正しく、cseg=10.68195・n_fire=62・per-well SSE が per_well10 と一致。
3. **L3 transfer 枠組 = CONFIRMED**: −0.054 は **deploy configuration そのものの利得**(exp213 は固定重みで LB 7.348、
   差替は overfit 機構なし・両アーム LB-confirmed better standalone)ゆえ honest。KEEP-weights が正しい(re-tune は OOS 悪化)。
4. **L4 thin-tail = WEAKENED**(数値エラーでなく解釈): 利得は **tail 集中**。safe で最良改善 10 井を抜くと Δ符号反転(+0.023)、
   top-10 井が ΔSSE の >100% を担う。改善井は safe 399/773(51.6%)、private は 383/773(49.5%)で median は逆に +0.0045 悪化。
   well-bootstrap P(改善)0.911・p95+0.012(**~9-17% の no-gain 確率**)。但し exp201/212/219 と同じ favorable-draw クラス
   (両差替アームは LB-confirmed)ゆえ NO-GO ではない。

### 層別(pf-well-rmse bin, safe)
易井 <8 は swap-only 4.969 → safe 4.944(改善)/ aggressive 5.226(易harm +0.26)。tail(>30)は aggressive で 30.65→28.57。
= exp213 と同じ「tail 勝ち・易harm トレードオフ」。safe(warp0.165)は易harm を出さない knee。

## 推奨(3枠)と CV/LB 方針

| 枠 | 重み(pf/hgb/cnn/warp/pers) | honest CV+proj | 推定 pubLB(anchored) | warp 純利得(reshape) | 位置づけ |
|---|---|---|---|---|---|
| **safe(本命)** | 0.22/0.495/0.22/0.165/−0.10 | 7.586 | 7.009 | +0.248(最低依存) | private-safe。全軸で exp213 safe を下回り易harm 最小・well-boot P0.91・exp213 検証済み重み |
| **private(積極)** | 0.1725/0.5175/0.23/0.23/−0.15 | **7.540** | 6.932 | +0.313 | best honest CV。利得は warp 依存 + tail 集中 |
| **balanced(public 特化)** | 0.330/0.450/0.120/0.300/−0.20 | 7.5755 | **6.730** | +0.393(最大依存) | 推定 public LB 最良だが warp 最依存=private 平均回帰リスク最大 |

- **判断軸 = honest 773 CV(=private 期待)**。両差替アームは LB−CV favorable(exp219 −1.25 / CB −0.21)。
- **private 最終順位重視なら safe(本命)+ private(積極)**。**★推定 public LB ≈ 7.31(range 7.28-7.35)** vs exp213 7.348 =
  小幅 favorable 更新(利得が薄く public noise 内の可能性あり。差替は既に個別に cash 済みの 2改善スタックゆえ限界増分は thin)。
- **balanced は public 特化枠**: anchored-corr の推定 public LB が全操作点で最良(6.730 → 実測は +0.28 前後で **~7.0-7.1** 見込み)だが、
  これは warp/pf 厚の **public-favorable draw**(exp175 軸2)。honest CV(private 期待)では private に劣り(7.5755 > 7.540、
  bootstrap で private を上回る確率 15.6%)、warp 純利得 +0.393 = **最も warp 依存**(reshape-only で 7.968 まで悪化)ゆえ private 平均回帰リスク最大。
  → **public LB を狙う/mid-competition の順位 hedge 用**。private 本命 2枠は safe/private。3案あれば public を実測してから最終2枠を選べる。

## 提出NB(3案, [build_submission_nb.py](build_submission_nb.py))
exp213 の 4アーム提出NBの **Part1 を exp218 CB NB / Part2 を exp219 cseg NB に差替**(CNN/WARP 据置, Part5 blend は exp213 verbatim)。
- `submission_exp222_safe_nb.ipynb`(★本命 private-safe, w=0.22/0.495/0.22/0.165, pers−0.10)
- `submission_exp222_private_nb.ipynb`(積極=best CV, w=0.1725/0.5175/0.23/0.23, pers−0.15)
- `submission_exp222_balanced_nb.ipynb`(public 特化=推定 pubLB 最良/warp 最依存, w=0.330/0.450/0.120/0.300, pers−0.20)
- 🗂️ **パスは冒頭「パス設定」セル1つに集約**(自動探索なし): `COMP_DIR / TRAIN_PARQUET(=exp202 と同一 aug50 parquet)/
  CNN_WEIGHTS_DIR / WARP_DEPLOY_DIR` の4行を書き換えるだけ。exp218 は `Path(COMP_DIR)`+`TRAIN_PARQUET` を verbatim 消費、
  exp219 は `INPUT_DIR=find_input_dir()→COMP_DIR` に patch。型安全(str を `/` で使う箇所ゼロ)を生成後スキャンで担保。
- **Accelerator=GPU 必須**(CB combo は GPU 学習, U2Net も GPU)。PF(exp219, 4 arm CPU numba)が律速で **★実測 推論時間 ~5h**(≤9h, 2026-07-11 balanced 提出時)。
  逼迫時は exp219 GPU 版 PF(`EXP/exp219/gpu/`, 20分)へ差替可。出力 `submission.csv`。
- ⚠ **CB fidelity 注意**: blend 解析の CB OOF は **CPU 引継ぎparam CB(8.2548)**、deploy は **GPU tuned combo(LB 8.011 / CV 8.2251,
  ~0.03 良)**。ゆえに解析は差替利得を **過小評価**(conservative)。deploy は解析予測より良い側。ratio は CB の 0.03 差に非感応(hgb-only −0.014 bound)。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp222/build_cseg_oof.py --workers 8    # cseg per-point OOF 生成(~6分)
$PY EXP/exp222/build_cseg_oof.py --assemble     # → oof_cseg.npz(+ winner 再構成検算)
$PY EXP/exp222/blend222.py                      # 5アーム assemble + Gram + 相関 + 差替効果
$PY EXP/exp222/search222.py                     # grid/affine/hierarchical/操作点/bootstrap/strata + 図
$PY EXP/exp222/refine222.py                     # 差替の paired bootstrap + swap 内訳 + warp sweep
$PY EXP/exp222/verify222.py                     # 独立再現(L1-L4)
$PY EXP/exp222/make_figs222.py                  # swap 解析図
$PY EXP/exp222/build_submission_nb.py           # 提出NB 2案生成
```

## ファイル
- `build_cseg_oof.py` … cseg per-point OOF 生成(exp219 seg_engine verbatim)+ winner 再構成検算 → `oof_cseg.npz`
- `blend222.py` … 5アーム(pf=exp219 / hgb=CB)assemble + Gram + eval_w(exp213 blend213 の差替版)
- `search222.py` … 比率探索(simple grid / affine / hierarchical / 操作点 / bootstrap / strata)→ `exp222_search.png` / `candidates222.csv` / `final_ops222.csv`
- `refine222.py` … 差替の paired bootstrap(exp222 vs exp213 同一重み)+ swap 内訳 + warp sweep
- `verify222.py` … blend222 非依存の独立再現(L1 Gram / L2 pf 忠実性 / L3 nested-fold / L4 thin-tail)
- `make_figs222.py` … `exp222_swap_analysis.png`
- `build_submission_nb.py` … 提出NB 2案(safe/private)生成
- `oof_cseg.npz` … cseg per-point(10.6819)/ `cseg_arms/` … per-well 中間 npz

## 関連
[[exp213-warp-arm-diversity-blend]](差替元, team 最良 LB 7.348)[[exp218-catboost-swap-within-gain]](CB, LB 8.011)
[[exp219-cseg-into-exp211-anchor]](cseg PF, LB 8.098)[[exp209-exp178-hgb-swap-exp202]] [[exp211-decorr-blend-into-blendc]]
[[exp207-ema-nonlever-and-undertraining]] [[exp210-ema-on-u2net-nonlever]](re-tune anti-transfer)
[[feedback-thin-tail-is-variance-not-zero-expectation]] [[exp175-public-test-two-axis-reconstruction]]
