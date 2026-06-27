# exp139 — CNN-SDF emission × PF decode（設計・解説資料）

**施策**: CNN-SDF（exp042/043）が出す **2D形状文脈の尤度マップ**を粒子フィルタ（PF, exp011）の
**観測尤度（emission）**として差し込み、PF の **運動モデル＋平滑事前＋不確実性伝播＋128 seed集約**で
デコードする。CNN を「予測器」でなく「**尤度を吐く観測モデル**」として使い、デコードは PF に任せる。

> 本ファイルは設計解説資料＋進捗。Phase0/1/2a 完了。**結論=🔴 融合の standalone-accuracy 路線は NO-GO**。
> 実CNN-SDF(exp063 leak-free)の誤差は「真値中心の散らばり(i)」でなく「**persistence相関の系統バイアス(ii,
> R²0.86/corr0.94)**」。measured: PF on CNN emission **15.07≈persist**、GR+CNN混合は deployed **11.01→14.98(+3.97悪化)**。
> ＝CNN emission は PF が既に使う型井GR(11.01)より弱く相関し、混ぜると害。**機構(Phase1: 多峰なら PF が枝選択で−9.67)は
> 真だが、実CNNがその emission を出さないのが律速**。詳細は下記 Phase2a。

---

## 実装状況（2026-06-27）

| ファイル | 役割 | 状態 |
|---|---|---|
| [pf_sdf_core.py](pf_sdf_core.py) | emission差し替え可能PF（log_lik一般化）+ emission各種（OracleExact/Grid/Mixture）+ 劣化emissionビルダー + exp135互換特徴抽出 | ✅ |
| [phase0_sanity.py](phase0_sanity.py) | α=0 bit-exact / 軸・oracle単体テスト | ✅ 全PASS |
| [phase1_degraded.py](phase1_degraded.py) | 劣化oracle感度（PF vs argmin, 平滑バイアス/多峰, 773 honest, chunked） | ✅ 完了 |
| [plot_phase1.py](plot_phase1.py) → [phase1_degraded.png](phase1_degraded.png) | Phase1 4面PNG | ✅ |

### Phase0 結果（配管検証, 全PASS）
- **(A) α=0 が exp135/exp011 と完全ビット一致**（max|Δ|=0.0, 24 (well,seed)ペア）→ 一般化PFは
  deployed PF を厳密再現。pooled **11.0791** / persist **15.9099** が構造的に保証。
- **(B1) 表現フロア**: oracle SDF を exp042 相当グリッド（型井0.5ft/水平12ft/clip±3）で量子化しても
  **argmin-decode RMSE ≈ 0.17ft**。SDFパラメータ化・復号器は無損失。
- **(B2) PFは良いemissionを追従**: 完璧emissionで PF が真TVTを **0.24ft** で復元。

> **Phase0 の含意（重要）**: CNN-SDF standalone の ~15ft は、SDF表現でも復号器でもなく
> **丸ごと「CNNがSDFを当てられない予測誤差」**。かつ clean場では PF も argmin も真値 →
> **PFの価値は「ノイズ/多義な emission に対する頑健性が argmin を上回るか」だけ**にある。
> これが Phase1 の検証対象。

### Phase1 設計（劣化oracle感度）
Phase0 の含意を受け、真SDFに制御ノイズを注入して PF-decode と argmin-decode を比較する2系統:
- **(i) 平滑バイアス（単峰）**: center=true+smooth_noise(std)。CNNの滑らかな層変位誤差の代理。
  argmin=center→RMSE≈std。`std=15` を実CNN(~15ft)の代理点に。
- **(ii) 多峰デコイ**: 真の山+競合デコイ(~25ft, frac割合で優勢)。CNNのGR多義の代理。
  argmin は枝飛び。PF は運動事前で枝整合できるか。

各wellで noise を wid 決定論シードで固定（再開可能・公平）。**留意**: emission は真値中心の
zero-mean 誤差を仮定（route に有利な側）。実CNN誤差が persistence相関の系統バイアスなら PF/argmin とも
真値を回収できない → これは Phase2（実CNN場）で判定する。Phase1 は **上限/条件の bracketing**。

### Phase1 結果（773フル honest, sanity persist=**15.9099** 完全一致）

![phase1](phase1_degraded.png)

| 設定 | PF-decode | argmin-decode | Δ(PF−arg) |
|---|---|---|---|
| oracle_exact（上限/表現フロア） | **0.274** | 0.000 | — |
| 平滑バイアス std15（≈実CNN水準の代理） | **9.991** | 15.121 | **−5.13** |
| 多峰デコイ f0.3（GR多義の代理） | **4.170** | 13.841 | **−9.67** |

- argmin 曲線: 平滑は理論どおり `RMSE≈std`（4→4.03 … 20→20.16）、多峰は frac とともに増大（0.1→8.0 … 0.4→15.98）。
- **per-well median / thin-tail**: 平滑PF median **9.85**≈pooled9.99 で tail5%份 0.38→**0.08**＝**diffuse改善**（[[exp135-simple-pf-per-well-distribution]] が言う転移する型）。多峰PF median **1.39** だが tail20%份0.90＝枝飛び回避の利得は**テール集中**。

#### 解釈（誠実に・過大評価しない）
1. **配管と route 機構は検証済**。clean場でPF=argmin=真値（フロア0.17ft）、ノイズ下では PF-decode が
   greedy argmin を両regimeで上回る。
2. **平滑バイアスの −5.13ft は大半が「汎用の時間平滑/persistence事前」効果**。emission が真値中心の
   zero-mean wander で、評価ゾーン真値がほぼ平坦なので、PFの運動事前（慣性0.998）が低域通過で真値へ
   引き戻すだけ。**Viterbi/平滑スプラインでも同等に取れる**部分＝PF固有でない。かつ **zero-mean前提に依存**。
3. **多峰の −9.67ft が PF固有の差別化**（運動事前で coherent な枝を選ぶ＝[[exp125-pf-cloud-concentration-asymmetric-confidence]]
   の「GR多義→運動事前が枝選択」そのもの）。greedy argmin が枝飛びで壊れる所を PF が救う。**ここが route の本体価値**。
4. **deployed PF 11.08 との比較は同列でない**。ここは合成emission（既知品質）を与えた値。「平滑PF 9.99 < 11.08」は
   route が deployed を超える意味ではなく、「**CNN が zero-mean で情報のある emission を出せれば** PF-decode が ~10ft」
   という条件付き。実CNNがそういう emission を出すかは未知。

#### ★決定打は Phase2（実CNN場→PF）
Phase1 は **route に有利な側（zero-mean・情報あり emission）を bracketing**しただけ。実CNN-SDFの ~15ft が
- **(i) 真値中心の散らばり**（≒Phase1の仮定）なら → PF-decode で大きく改善の可能性。
- **(ii) persistence相関の系統バイアス/退化**なら → PF は persistence(~15.9)を再生するだけで無益。

を判別するのが Phase2。**route を殺しも greenlight もせず、次にやるべき測定を鋭くした**のが Phase1 の成果。

## Phase2a 結果（実CNN-SDF = exp063 leak-free OOF, 全773）— ★route判定

ローカルに **exp063/results-14** の**フル学習済み leak-free 4-fold CNN-SDF**（dGRコストボリューム版,
pooled OOF **15.026**）が全773井分あり（[cnn_oof_exp063.csv](cnn_oof_exp063.csv)）、これを実CNN emission に使用。
（exp042 の `model_fold0.pth` は epoch0・17秒・63ftの**未学習スタブ**で使用不可。）

### char: 実CNN decoded 誤差タイプ（[phase2a_char.py](phase2a_char.py) → [phase2a_char.png](phase2a_char.png)）
sanity pooled CNN **15.026** / persist **15.9099** 一致。
- **★タイプ(ii)確定**: `e_cnn ≈ 0.877·e_per`, **R²=0.862, corr=0.941**。CNN誤差の88%は persistence誤差の
  スケール写し＝**真値中心の散らばり(i)ではない**。per-well系統オフセット |bias| median **6.94ft**
  （[[exp106-geology-surface-estimation-error]]/[[exp002-gr-correlation-negative]] のレベルオフセット問題）。
- **(iii) over-active も実在**: 易井Q1 CNN 6.38 > persist 5.02（**+1.36悪化**, 25.8%しか勝てず=静止点で移動捏造）/
  難井Q5 CNN 20.94 < persist 23.03（−2.09）。[[exp135-simple-pf-per-well-distribution]] のPF型「難易度平坦化」と同型。

### PF測定: CNN emission を PFデコード（[phase2a_pf.py](phase2a_pf.py), 773 honest, 32seed, persist=15.9099一致）

| config | pooled RMSE | per-well median |
|---|---|---|
| persist | 15.910 | 10.665 |
| **deployed PF（型井GR emission）** | **11.011** | 5.673 |
| PF on CNN decode σ8 | 15.071 | 10.646 |
| PF on CNN decode σ15 | 15.088 | 10.672 |
| PF mix（GR + CNN decode, α0.5） | **14.977** | 10.560 |
| CNN decode raw（exp063 OOF） | 15.026 | — |

- **PF on CNN emission ≈ 15.07 ≈ persist**（真値回収できず, median も persist と同等）。
- **mix（GR+CNN α0.5）= 14.98 vs deployed 11.01 → +3.97ft 悪化** → CNN emission を混ぜると良いPFが
  persistence へ引き戻されて壊れる（[[exp098-hgb-motion-pf-gr-hurts-good-prior]] そのもの）。相関判定が measured で確定。

### 判定（Phase2a）
融合が**大勝ちする前提は Phase1 の(i)**（真値中心・情報ある emission → PF低域通過で真値回収 → 9.99ft）。
だが**実CNNは(ii)**＝Phase1で不利側として警告した regime。帰結:
1. **真値中心の散らばりが無い** → PFデコードしても真の地層を回収できず ~persistence/CNN水準(~15ft)再生のみ。
2. **deployed PF は既により良い emission（型井GR→11.08）を使用**。CNN emission は弱く(15.03)・persistence相関94% →
   PFデコード/混合で 11.08 は超えられない（良い事前にノイズ注入＝[[exp098-hgb-motion-pf-gr-hurts-good-prior]]、
   相関94%=直交性ゼロ＝[[exp093-blend-orthogonality-ceiling]]）。exp063 README も「PFと同型失敗だがPFより悪い」
   「stack価値Δ−0.12と限界的・不確実」と一致。
3. 唯一の実レバー = PF慣性が CNN の(iii)over-active（易井の捏造移動）を直す（~+1.36ft/Q1）が、それは CNN を
   persist へ戻すだけで standalone 価値にならない。

→ **🔴 融合の standalone-accuracy 路線は NO-GO（measured 確定）**: PF on CNN emission **15.07≈persist**、
mix で deployed **11.01→14.98（+3.97悪化）**。GR相関ファミリーの床
（[[exp073-gr-match-ceiling]]/[[exp101-gr-pos-is-tvt-relabeled]]）と整合。**Phase1の機構（多峰なら PF が枝選択で−9.67）は
真**だが、実CNNがその多峰・真値中心 emission を出していないのが律速。

### 残された可能性（小）
- **full-field 多峰テスト**: exp063 fold モデルを forward して decode でなく**密SDF/コストボリューム場**を PF へ。
  decode が(ii)でも場が真ブランチを副次モードで保持していれば PF が拾える可能性。ただし decode corr0.94 から
  見込み薄＋deployed GR の方が良い emission、で**期待値低**。やるなら infer.py 統合（重い）。
- **直交confidence**: CNN場の鋭さ→発散検知（[[exp125-pf-cloud-concentration-asymmetric-confidence]] `C` 比較）。
  精度レバーでなく転移するゲート候補だが exp063 のstack価値が既に限界的で優先度低。

---

## 0. 一言で

- PF の弱点 = **近視眼的な1D尤度**（各点で観測GR1個 vs 型井GR、非一意で発散しやすい）。
- CNN-SDF の弱点 = **貪欲・列独立デコード**（各列 `argmin|SDF|`、運動モデル・不確実性なし／
  README自身が「Viterbi連続性制約がpersistenceに寄せる」と明記）。
- **片方の弱点がもう片方の強み** → CNN が emission、PF が transition＋decode という噛み合わせは構造的に自然。
  これは確率版 Viterbi/HMM デコードそのもの（CNN=emission 確率場, PF=遷移＋平滑＋集約）。

---

## 1. 2手法のおさらいと相補性

| | 粒子フィルタ exp011（[predict_min.py](../exp011/predict_min.py)） | CNN-SDF exp042/043（[cnn_sdf_core.py](../exp042/cnn_sdf_core.py)） |
|---|---|---|
| 状態 / 出力 | 状態 `pos = TVT+Z`, `rate = dip`。出力 = 評価ゾーン各点TVT | 出力 = SDF場 `(T,H)=(256,768)` |
| 観測尤度 | **1点1D**: `d=(gr_obs[i]−eg(tvt_p))/gs`, `lk=exp(−0.5·min(d²,600))`（[L122-130](../exp011/predict_min.py#L122-L130)） | （学習目標であって尤度ではない。後述§2で尤度化） |
| デコード / 事前 | **逐次運動モデル＋平滑事前＋不確実性＋128 seed尤度集約**（強み） | 各列 `argmin_i\|SDF[i,j]\|`（[run_inference.py:47-57](../exp042/run_inference.py#L47-L57)）。**貪欲・列独立・運動なし**（弱み） |
| 失敗様式 | seed発散 / wide-prior過剰移動（[[exp096]]/[[exp097]]） | 多義列でゼロ交差の誤対応 |
| 標準スコア | honest pooled **~11.08**（テール膨張, exp135） | CV **~15.04**（≒persistence水準, exp043） |

---

## 2. 中核アイデア：SDF をそのまま emission 尤度にできる（数理）

CNN-SDF の出力場は定義（[cnn_sdf_core.py:329-330](../exp042/cnn_sdf_core.py#L329-L330)）が

```
SDF[i,j] = ( h_tvt[j] − t_tvt[i] ) / 40,   clip(−3, +3)
   i = 型井行（深度, 0.5ft刻み, T軸）
   j = 水平列（測長ブロック ~12ft, H軸）
   h_tvt[j] = 水平位置 j の真TVT,  t_tvt[i] = 型井深度 i のTVT
```

PF の各粒子は候補 `tvt_p = pos − z` を持つ。水平列 j（その評価点に対応）について、
**型井TVT軸を逆引きして `t_tvt[i*] ≈ tvt_p` となる行 i\* を取り、その場所の予測SDFを読む**：

```
s := SDF_pred[ i*(tvt_p), j ]
40·s ≈ h_tvt[j] − t_tvt[i*] = (真TVT_j) − tvt_p   ← 粒子の符号付き誤差そのもの
```

つまり **CNN は「この粒子が真の地層面からどれだけズレているか」を直接吐く**。よって emission 尤度は

```
residual(tvt_p) = 40 · SDF_pred[ i*(tvt_p), j ]
lk_CNN(tvt_p)   = exp( −0.5 · min( (residual/σ)², cap ) )
```

- **ピークは `s=0`**（＝ tvt_p が CNN のゼロ交差に乗る）。これは現状 CNN の `argmin|SDF|` 目標を
  **soft 化し、運動事前と結合した**もの。
- **多峰性を保つ**: SDF列が複数回ゼロを横切る（GR多義）場合、尤度も複数ピーク → **PFの運動事前＋
  seed集約が一貫した枝を選ぶ**。これは「GR多義→運動事前が枝選択」（[[exp125]]）の機序を、生の型井GRでなく
  **学習済み emission** で行う版。
- **`|SDF|` の増え方＝自然な識別可能性**: ゼロ交差が鋭い列＝自信あり（尖った尤度）、平坦/多交差な列＝
  曖昧（緩い尤度）。生1D GR尤度に無かった **学習済みの per-point 不確実性**。これが PF の粒子を締めて
  **発散（PF最大の失敗, [[exp096]]/[[exp097]]）を抑える**期待の出どころ。

### emission の2形態
- **(A) フル列 emission（推奨・本命）**: 上式そのまま。多峰性を保持。実装は SDF場のバイリニア参照。
- **(B) 単峰縮約（軽量ベースライン）**: 列ごとに `μ_CNN[j] = argmin_i|SDF| の t_tvt`、局所傾きから精度 `1/σ_j`
  を取り `lk = N(tvt_p; μ_CNN[j], σ_j)`。多峰は捨てるが安く、(A) の効果切り分け対照になる。

---

## 3. パイプライン（前計算→PFは参照のみ）

水平GR は PS 前後すべて既知（コンペ仕様）なので、**SDF場は坑井ごとに CNN 1回 forward で前計算**でき、
PF ループ内は配列参照だけ＝**現行PFとほぼ同コスト**。

```
                     ┌─────────────── 前計算（坑井ごと1回） ───────────────┐
  型井GR(縦) ──┐     │  3ch画像 (T,H)=(256,768)            CNN-SDF             │
  水平GR(横) ──┼──►  │  [型井GR横複製 / 水平GR縦複製 /  ─►  (leak-freeなfold)  ─► SDF_pred 場 (T,H)
  history(PS前)┘     │   history=PS前のみ, PS以降0]        exp043重み           │
                     └────────────────────────────────────────────────────────┘
                                                              │
                                        ┌─────────────────────▼───────────────────────┐
                                        │  PF decode（exp011 の枠を据え置き）           │
   評価点ごと:  motion(rate=dip慣性, pos伝播)  ─►  tvt_p=pos−z                          │
                emission:  s=SDF_pred[i*(tvt_p), j]                                      │
                           lk = exp(−0.5·(40·s/σ)²)         ← ここだけ差し替え          │
                weight更新 → resample(dip複製) → 読み出し res=w·(pos−z)                  │
                128 seed を 累積log尤度 で集約 (scale=5)                                 │
                                        └──────────────────────────────────────────────┘
```

---

## 4. 何を変え / 何を据え置くか（vs exp011）

| 要素 | exp011 | exp139 |
|---|---|---|
| 状態・運動モデル（MOM/VN/PN） | そのまま | **据え置き** |
| resample（dip複製でdip補正） | そのまま | **据え置き** |
| 読み出し `res=w·(pos−z)` | そのまま | **据え置き** |
| 128 seed 累積log尤度集約（scale=5） | そのまま | **据え置き** |
| **emission 尤度** | 型井GR 1D（`eg=interp(...); d=(gr−eg)/gs`） | **CNN-SDF場 参照に差し替え**（§2） |
| スケール σ | `gs`=既知ゾーンGR残差std clip[10,60] | **SDF残差で較正**（§5） |

> **変えるのは emission だけ**。PF の良い部分（運動・不確実性・集約）は丸ごと残す。

---

## 5. 実装上の論点（実装前に潰しておく）

1. **軸マッピング**: PFはMD/評価行（1ft）空間、CNNは水平列（~12ftブロック）×型井行（0.5ft）。
   - 評価行 → 水平列 j：MD→列のブロック対応で写像（端数はバイリニア）。
   - 連続な `tvt_p` → 型井行 i\*：型井TVT軸（`t_seg_tvt`）を逆引き補間。SDF場を **(i,j) 双方でバイリニア参照**。
2. **σ 較正（leak-free）**: 既知ゾーン（pre-PS の評価行＝真TVT既知）で `residual=40·SDF_pred[i*(true_tvt),j]`
   を計算し、その std を σ に（`gs` と同型）。クリップ域は要調整。**真TVTを使うのは pre-PS の既知ゾーンのみ**。
   - 発展: 列ごと `|SDF|` の鋭さ（局所傾き/ゼロ交差数）を σ や confidence に使う＝§7の直交confidence路線。
3. **被覆 / フォールバック**:
   - SDF が ±3（=±120ft）に飽和した域は emission 平坦（勾配なし）→ 運動事前に委ねる。
   - 型井TVT域外・CNN mask無効域 → 元の型井GR尤度 or 平坦にフォールバック。
   - **混合ノブ** `lk = lk_CNN^α · lk_GR^(1−α)`：`α=0` で exp011 を完全再現（**サニティ＆切り分け軸**）、
     `α=1` で純CNN emission。
4. **リーク対策（最重要・本プロジェクトの常習罠）**:
   - **CNN fold**: honest 773 CV では各坑井を **その typewell-group を学習に含まないfold**の重みで推論する
     （[exp042 cnn_sdf_cv.py](../exp042/cnn_sdf_cv.py) の GroupKFold / [[exp137]] のfold復元リーク教訓）。
     素朴に全坑井へ単一重みを当てると楽観化（[[exp137]] 8.32の罠, [[exp129]] RevINリーク, [[exp119]] 面リーク）。
   - **history channel**: PS以降は 0（[exp042 の history[:,H_H+1:]=0](../exp042/run_inference.py#L40-L44)）。
   - σ較正は **pre-PS既知ゾーンのみ**で真TVTを使う（評価ゾーンの真TVTは触れない）。
5. **どのCNN重みを使うか**: 商用可の exp043（自作UNet, CV15.04）を第一候補。exp042 は SegFormer（非商用）で
   デモ。学習は重いので **既存学習済みSDF場を流用**してまず PF デコードだけ検証（ローカルMPSで軽い）。
6. **集計の鉄則**: 採否判断は **773フル honest** のみ（部分集合は楽観化, [[exp012]]）。サニティ=
   flat persistence pooled **15.9099** 一致、`α=0` で PF pooled **11.0791**（exp011）一致を必ず確認。

---

## 6. 検証計画（安い順・早期見切り重視）

- **Phase 0｜サニティ**: 軸マッピング単体テスト（CNN=真TVTの合成坑井でPFがほぼ完全復元するか）。
  `α=0` が exp011 11.0791 / persist 15.9099 を再現。
- **Phase 1｜オラクル emission 上限**: 真TVTから作った **真SDF** を emission として PF に入れ、
  「完璧なCNN emission の PF」の天井を測る。**学習する前にルートの上限が分かる**最安の見切り。
  ここで11/persistをテール以外で有意に超えないなら、ルートの期待値は早期に確定。
- **Phase 2｜実CNN emission**: leak-free な exp043 SDF場を emission に → 773フル honest。
  `α`（CNN↔GR混合）と σ較正をスイープ。
- **Phase 3｜thin-tail判定＋直交confidence**:
  - 改善が出ても **excl-divergence / per-well median** を必ず確認（本体757井が動かずテール十数井だけなら
    LB非転移確定, [[exp124]]/[[exp132]]/[[exp133]]）。提出前に判定する。
  - CNN場の鋭さが PF発散を **leak-free** で予測できるか（AUC vs [[exp125]] の `C=P_hit3−P_big10`）。
    超えれば §7 の縮約ゲート / seed再重みへ接続。

---

## 7. 期待値と既知の壁（誠実に）

- **天井**: PF も CNN-SDF も同じ **「GR相関ファミリー」**。情報源は水平GR vs 型井GRで共通、GRマッチは
  本質的に非一意（スケール不変な赤色雑音 [[exp090]], dominance≈1.10 [[exp074]]）で、レベルレジストレーションの
  床は **~11.7ft**（[[exp073]]/[[exp101]]）。2D形状文脈を入れても位置情報は broadband 帯に集中（[[exp092]]）。
  → **standalone は11ft近傍で頭打ち、deployed blend 8.4 には届かない**見込み。
- **転移リスク**: 改善が出るとしても **発散テール井の救済に集中**しやすく、本プロジェクトで何度も
  「honest CVで効くがLB非転移」が確認された型（[[exp124]]/[[exp132]]/[[exp133]]）。**Phase 3 のthin-tailチェック必須**。
- **本命の payoff**: 精度の梃子として深追いするより、**CNN場の鋭さを直交 confidence/発散検知**として使い、
  転移実績のある **縮約ゲート（過剰移動の易井→persistへ, exp012 LB8.94実績）／seed再重み**に接続する方が
  期待値が高い（[[exp135]] の「転移するdiffuseレバー」）。emission版でゲインが薄ければ、計装した
  confidence をこちらへ回す。

> まとめ: 設計として最も正当な融合（互いの弱点を正確に埋める）。**Phase 1 のオラクル emission で
> ルート上限を最安で測り**、Phase 2/3 へ進むか・confidence路線へ切り替えるかを早期に決める。

---

## 8. 参照

- PF コア: [EXP/exp011/predict_min.py](../exp011/predict_min.py)（`run_particle_filter` L68-145 / `run_pf_lik_ensemble` L148-162）
- CNN-SDF コア: [EXP/exp042/cnn_sdf_core.py](../exp042/cnn_sdf_core.py)（SDF定義 L329-330 / 画像構築 L154-157）
- SDFデコード: [EXP/exp042/run_inference.py](../exp042/run_inference.py)（`recover_trajectory_tvt` L47-57）
- leak-free CNN CV: [EXP/exp042/cnn_sdf_cv.py](../exp042/cnn_sdf_cv.py)
- CNN-SDF 解説: [EXP/exp042/EXPLAINER.md](../exp042/EXPLAINER.md)
- 学習版（商用可, CV15.04）: [EXP/exp043/](../exp043/)
- 関連メモリ: GR床=[[exp073]]/[[exp101]]、PF発散=[[exp096]]/[[exp097]]、confidence=[[exp125]]、
  thin-tail非転移=[[exp124]]/[[exp132]]/[[exp133]]、分布=[[exp135]]、リーク系譜=[[exp129]]/[[exp137]]/[[exp119]]
