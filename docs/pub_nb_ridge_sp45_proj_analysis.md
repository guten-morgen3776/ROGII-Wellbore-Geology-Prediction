# 公開NB分析 — `rogii-ridge-sp45-proj.ipynb`(現 public LB 最良)の処理解説 + 既存EXP差分

> 対象: [`pub_nb/rogii-ridge-sp45-proj.ipynb`](../pub_nb/rogii-ridge-sp45-proj.ipynb)
> 位置づけ: **現在の public LB が最良の公開ノートブック**。
> このNBは我々が既に分解した**2本のNBを 0.3/0.7 でブレンドし、2つのパッチ(sp45 / proj)を足した融合版**。
> 構成要素の元解説:
> - GBDTスタック側 → [public_notebook_analysis.md](public_notebook_analysis.md)(DWT系 `9-251`)
> - セレクタPF側 → [pub_nb_physical_model_less_overfitting_analysis.md](pub_nb_physical_model_less_overfitting_analysis.md)(`lb8-781-sel15` / exp023)
> - PF重テールの CV↔LB 罠 → [pf_cv_lb_gap_analysis.md](pf_cv_lb_gap_analysis.md), [cv_lb_scores.md](cv_lb_scores.md)

---

## 0. 結論(先出し)

- **このNBは「新規手法」ではなく、我々が解析済みの2エンジンの融合 + 2つのチューニングパッチ**:
  1. **`sub_1` = Ridge版 DWT-GBDTスタック**(= [public_notebook_analysis.md](public_notebook_analysis.md) の `9-251` 系を **hill-climbing → Ridge メタ学習**に置換、DTW を削り NCC スコア加重アンサンブル+セグメント特徴を追加)。
  2. **`sub_2` = セレクタPFヒューリスティック**(= [exp023](../EXP/exp023/) で 773CV=10.37 と実測済のセレクタエンジン。**PF初期spread を 3.0→4.5 に拡大 = `sp45` パッチ**、seed は 128 に復帰)。
  3. **ブレンド: `sub = 0.3·sub_1 + 0.7·sub_2`**(LB有利な**セレクタ側に 0.7 の重み**)。
  4. **`proj` = ロバスト多項式(deg-5, IRLS)による per-well 後処理**(ブレンド後に submission を上書き。我々は**未検証**)。
- **名前の意味**: **ridge**(Ridgeメタ学習) + **sp45**(PF spread 4.5) + **proj**(多項式射影後処理)。
- ★**最重要の注意(過去研究の総意)**: 重み 0.7 を担う**セレクタは PF系の重テール手法**で、その public LB(単体 8.78)は
  **52井小標本の favorable draw による楽観**。private(~148井)では honest CV ~10.37(CI[9.35,11.43])へ回帰する見込み
  ([exp023](../EXP/exp023/) / [pub_nb_physical_model_less_overfitting_analysis.md](pub_nb_physical_model_less_overfitting_analysis.md))。
  → **このNBの「public LB 最良」も、重テール楽観を 0.7 の重みで取り込んだ結果**である可能性が高い。
  **public LB の値だけで最終提出を選ぶな**という [cv_lb_scores.md](cv_lb_scores.md) の鉄則がそのまま当てはまる。
- ただし **「spatial-GBDT × PF のブレンド」という骨格自体は、我々の [exp019](../EXP/exp019/)(PF⊥KNN blend で CV≈LB, gap+0.05)で
  「重テール楽観と spatial CV楽観が逆向きに相殺し堅牢化する」と実証した方向と整合**。0.3/0.7 の配分(PF寄り)が private で吉と出るかは未知数。

---

## 1. 全体パイプライン

```
                ┌─────────────────────── sub_1: Ridge GBDT スタック ───────────────────────┐
build_well で   │ base予測子(PF_ancc/PF_z, beam×7, NCC×3+score-ens, FormationPlaneKNN,      │
各坑井から      │ DenseANCC) → 大量のテンプレ差分特徴 tda/tdbc/tdsc/tdpf                     │
特徴量生成 ───▶ │   ↓ LightGBM×3 + CatBoost×2(坑井GroupKFold 5-fold OOF)                    │
(target=ΔTVT)   │   ↓ Ridge メタ学習(positive=True)  ← hill-climbing から置換             │
                │   ↓ 後処理 apply_pp(ramp×shrink×w_pf=0.09 PFブレンド)+ SavGol平滑       │
                └──────────────────────────────────────────────────────────────────────────┘
                ┌─────────────────────── sub_2: セレクタ PF ヒューリスティック ─────────────┐
test各坑井で ──▶ │ 128-seed 尤度加重 PFアンサンブル(scale 3/5/8/12, init spread=4.5=sp45)   │
                │ + 14-config ビームアンサンブル                                            │
                │ + selector_well_code(n_eval, z_span)で井を6ビン分類→variant出し分け      │
                │   pred=(1-beam_w)·PF + beam_w·beam → (1-hold_w)·pred + hold_w·persistence │
                └──────────────────────────────────────────────────────────────────────────┘
                         ↓
       sub = 0.3·sub_1 + 0.7·sub_2     ← ブレンド(セレクタ重視)
                         ↓
       proj: per-well ロバスト deg-5 多項式フィットで dU=tvt+Z-anchor を平滑 → submission 上書き
```

ターゲットは GBDT側が **ΔTVT = TVT − last_known_tvt**(PS点直前の既知TVTをアンカー)で従来通り。
セレクタ側は TVT を直接出力。

NB のセクション構成(markdownセル):
1. Imports and configs / 2. Data loading and preprocessing(`build_well`) / 3. Training(3.1 LGB, 3.2 CB) /
4. Ensembling with Ridge / 5. Postprocessing / 6. Inference(6.1 Ridge=sub_1, 6.2 Heuristic=sub_2, 6.3 Blending) /
7. Results。**最終 submission を作るのは 6.3 のブレンド + その後の proj セル**。

---

## 2. sub_1 = Ridge版 DWT-GBDTスタック

### 2.1 特徴量 `build_well`(= DWT系の進化版)

[public_notebook_analysis.md §2](public_notebook_analysis.md) の `9-251` と**同じ系統**だが、以下が違う:

| 変更 | DWT系 `9-251` | 本NB | コメント |
|---|---|---|---|
| **DTW 予測子** | あり(`run_dtw_multiscale` / `run_dtw_stochastic`) | **削除** | DTW系を丸ごと落とした |
| **NCC** | `multi_scale_ncc`(窓8/15/25) | **+ スコア加重アンサンブル `sc_ens`** | `sw=softmax(3·score)` で窓を統合する新出力(`sc_ens_d`) |
| **セグメント b_well** | full/early/mid/late/wls | **+ `bw_early` / `bw_mid` を特徴に追加** | 早期/中期セグメントのバイアスを明示特徴化 |
| **PF** | `_pf_ancc` / `_pf_z`(dip回帰) | 同じ(Numba JIT) | 構造同一 |
| **beam** | 7設定(Python) | 7設定(**Numba JIT `_beam_jit`**) | 高速化のみ |
| **空間** | `FormationPlaneKNN`(PLANE_K=10) + `DenseANCCImputer` | 同じ | 主役レバー(オフセット井空間構造)は据え置き |

base予測子の中身は [public_notebook_analysis.md §2.1](public_notebook_analysis.md) の①〜⑥がそのまま該当
(beam=typewell GRマッチ / sc=自己参照 / pf=逐次ベイズ+dip / tvtF=オフセット井平面 / dense=密ANCC補間)。
さらに `tda/tdbc/tdsc/tdpf`(= 水平GR − typewell GR(各基準+offset))のテンプレ差分特徴を多数生成し、
GBDTに「マッチ地形そのもの」を渡す構図も同じ。

> 要点: **特徴設計の本質は [public_notebook_analysis.md](public_notebook_analysis.md) で解説済**。
> 差分は「DTWを捨て、NCC側を厚くし、セグメント特徴を増やした」予測子セットの**入れ替え/整理**であって、新軸の追加ではない。

### 2.2 学習(3章) — LightGBM×3 + CatBoost×2

`koolbox.Trainer`(外部wheel)で 5-fold **坑井 GroupKFold** OOF。GPU学習。

| モデル | 主パラメータ | seed |
|---|---|---|
| lightgbm-1 | num_leaves=255, lr=0.030, n_est=5000 | 123 |
| lightgbm-2 | num_leaves=64, reg_alpha=10.79, reg_lambda=95.75, lr=0.0093, n_est=10000(Optuna済) | 0 |
| lightgbm-3 | 同上 | 29 |
| catboost-1 | depth=7, lr=0.020, iterations=8000 | 7 |
| catboost-2 | depth=7, lr=0.030, iterations=8000 | 123 |

→ `9-251`(LGB×3+CB×3=6本)から **CB を1本減らし計5本**。artifacts があればロードのみ(再学習スキップ)。

### 2.3 Ridge メタ学習(4章) ← **hill-climbing から置換**

5本の OOF を `Ridge(alpha=1.66, positive=True, fit_intercept=True)` で結合(同じ GroupKFold)。
- `positive=True` = 各モデルの重みを非負に制約 → hill-climbing の「非負凸結合」と近い狙いだが、**閉形式の正則化付き線形回帰**で
  重みを連続最適化する。hill-climbing(貪欲な重み探索)より滑らかで、過学習を alpha で抑える。

### 2.4 後処理(5章) — ramp × shrink × PFブレンド + SavGol

```python
d = md*(1-w_pf) + pf*w_pf            # ridge予測 d に raw PF を w_pf=0.09 ブレンド
if tau: d *= (1 - exp(-md_since/tau)) # PS点で deviation=0 のランプ(tau=85)
return d * alpha                      # 全体縮小(alpha=1.0)
→ pred = last_known_tvt + d → sg_smooth(win17, poly3) で坑井ごと平滑
```

`pp_params = {alpha:1.0, tau:85, w_pf:0.09}`。`9-251`(tau=60, w_pf=0.07)から **PFをやや厚く(0.09)・ランプを緩く(85)**。
[pf_cv_lb_gap_analysis.md](pf_cv_lb_gap_analysis.md) / [pub_nb_tvt_physical_model_analysis.md §2.5](pub_nb_tvt_physical_model_analysis.md) の
「スタックは後処理で PF を希釈・persistence へ縮小回帰し dip勝ち筋を捨てる」構図はそのまま(w_pf=0.09 でもごく薄い)。

### 2.5 sub_1 の素性

これ単体は DWT-GBDTスタック系列の値域(773 honest CV ~10.4 / public LB ~9.6, [cv_lb_scores.md](cv_lb_scores.md))に位置する材料。
Ridge化・特徴入替で多少動くが**桁は変わらない**(後述の差分節で考察)。

---

## 3. sub_2 = セレクタ PF ヒューリスティック(+ sp45 パッチ)

[pub_nb_physical_model_less_overfitting_analysis.md §1.5](pub_nb_physical_model_less_overfitting_analysis.md) で解説した
**セレクタエンジンと同一**。test各坑井で:

1. **可視井のみ** `tvt_from_contacts`(物理モデル)= **本物のテストでは発火しない死にコード**(真TVT+train限定列+well id依存)。
2. `selector_well_code(hw)` が `n_eval`(評価点数, 閾値4840)と `z_span`(評価帯Zレンジ, 閾値136.73/185.51)で
   井を6ビンに分類 → 各ビン固定の `variant`(PF scale / beam混合率 / persistence保持率)を割当て。
3. **128-seed** 尤度加重 PFアンサンブル(`run_pf_lik_ensemble_scales`, scales=(3,5,8,12))。
4. 14-config ビームアンサンブル(`run_beam_ensemble`)。
5. `apply_selector_variant`: `pred=(1-beam_w)·pf_scale + beam_w·beam` → `(1-hold_w)·pred + hold_w·last_known_tvt`。

ビン→variant 対応表は [§1.5の表](pub_nb_physical_model_less_overfitting_analysis.md) と完全一致
(code0=`pf_scale_5_hold_0.2` 〜 code5=`pf_scale_12_beam_0.2_hold_0.05`、外れ=`pf_scale_8_hold_0.2`)。

### 3.1 `sp45` パッチ = PF初期spread 4.5

`run_particle_filter` 内の初期化が:
```python
pos = ls + 4.5 * rng.standard_normal(N)   # sp45 patch (sel15 vb best)
```
- v12 = 2.0(`pub_nb_tvt_physical_model`) → sel15-spread3 = 3.0 → **本NB = 4.5**。
- 意味: PS点で TVT が急変する井に備え、粒子の初期散らばりをさらに広げる。
  コメント「sel15 vb best」= 著者の手元検証(validation best)での選定。**我々の honest CV では未検証**(exp023 は spread 3.0/seed 64 で 10.37)。
- seed は **128**(physical-model-less の 64 から復帰)。exp023 で「128 vs 64 は LB Δ0.004=ノイズ内で識別不能」と実測済 → **微レバー**。

### 3.2 sub_2 の素性

= [exp023](../EXP/exp023/) のセレクタ。**773 honest CV = 10.37**(spread3/seed64実測)、**public LB ≈ 8.78**。
LB−CV = −1.59 の**大負ギャップ = PF重テールの罠**。spread 4.5/seed128 で CV/LB がどれだけ動くかは未測定だが、
**重テールの性質(top-10井でSSE 26%)は spread/seed では変わらない**ため、楽観構造は継続するとみてよい。

---

## 4. ブレンド(6.3)と proj 後処理

### 4.1 ブレンド `0.3·sub_1 + 0.7·sub_2`

- **重み 0.7 を LB有利なセレクタ(PF)に置く**配分。
- 直感的妥当性: PF(坑井内・近傍密度非依存)と GBDTスタック(spatial+GR)は**原理が直交**するため、
  ブレンドは [exp019](../EXP/exp019/) の「PF⊥KNN で CV≈LB に堅牢化」と同種の多様性効果を持ちうる。
- ただし 0.3/0.7 は PF寄り → **private では PF成分の回帰(~10.37)を 0.7 の重みで引きずる**リスク。
  exp019 は a≈0.60/b≈0.58(ほぼ均等)で gap が消えた。本NBの 0.7偏重がそのまま堅牢かは別問題。

### 4.2 `proj` = ロバスト多項式射影後処理(**新規・我々は未検証**)

ブレンド後に submission.csv を読み直し、**坑井ごとに**:
```python
s = (MD - PS_MD) / (well_end_MD - PS_MD)      # 評価帯の正規化MD ∈ [0,1]
y = (tvt + Z) - anchor                          # anchor = last_known_TVT + last_Z(地層面の絶対縦位置の偏差)
c = polyfit(s, y, deg=5)                         # deg-5 多項式
for _ in range(4):                              # IRLS 4反復(Cauchy型ロバスト重み)
    r = y - polyval(c, s)
    sc = median(|r|)*1.4826 + 1e-6
    c = polyfit(s, y, deg=5, w=1/(1+(r/(2·sc))^2))
tvt_fit = (anchor + polyval(c, s)) - Z          # 逆変換して TVT に戻す
```
- 効果(コメント主張): 「jitter のデノイズ + wrong-branch 外れ値のダウンウェイト」。
- コメントの自己申告 CV: **「raw PF −0.54 / deployed components −0.33」**。坑井数<7 や非有限値は raw にフォールバック(防御的)。
- **我々の EXP では未検証**。SavGol(sub_1で適用済)に加え deg-5 ロバスト多項式を**全ブレンド結果に重ねがけ**する構図で、
  「per-well で滑らかな低次トレンドへ寄せる」= 重テール井の暴走を均す方向。**この −0.33〜−0.54 の主張は honest 773CV で要再現確認**(下記§6)。

---

## 5. 既存EXP/docs との差分まとめ

| 構成要素 | 既出か | 我々の知見との対応 |
|---|---|---|
| build_well の base予測子(PF/beam/sc/tvtF/dense) | **既出** | [public_notebook_analysis.md](public_notebook_analysis.md)。DTW削除・NCC加重ens・seg特徴追加は**予測子セットの整理**で本質新規でない |
| LGB×3+CB×2 の GBDTスタック | **既出**(本数違い) | DWT系は LGB×3+CB×3。CB 1本減 |
| **Ridge メタ学習(positive=True)** | **新規(置換)** | hill-climbing → Ridge。閉形式・連続重み。利得は小と予想(結合器は仕上げレバー) |
| セレクタエンジン(6ビン variant 出し分け) | **既出** | [exp023](../EXP/exp023/) で 773CV=10.37 と実測済 |
| **sp45(PF spread 4.5)** | **新規(パッチ)** | v12=2.0/sel15=3.0 の延長。著者の手元valで選定、**honest CV未検証**。重テール性質は不変とみる |
| seed 128 復帰 | 既出 | exp023:「128 vs 64 は LB Δ0.004=ノイズ内」。微レバー |
| **0.3 ridge + 0.7 selector ブレンド** | **新規(配分)** | 骨格は exp019(PF×spatial で堅牢化)と同方向。**0.7偏重の堅牢性は未検証** |
| **proj(deg-5 ロバスト多項式後処理)** | **新規・未検証** | 自己申告 CV −0.33〜−0.54。要 honest 773CV 再現 |
| 後処理 pp(ramp×shrink×w_pf) | 既出 | tau 60→85, w_pf 0.07→0.09 の微調整 |
| 物理モデル `tvt_from_contacts`(可視井) | 既出 | 本番では発火しない死にコード([pub_nb_tvt_physical_model_analysis.md](pub_nb_tvt_physical_model_analysis.md)) |

### 5.1 「public LB 最良」をどう解釈するか(最重要)

- このNBの public LB は、**重み 0.7 のセレクタ(PF, public 8.78)が 52井 favorable draw の楽観を強く反映**している可能性が高い。
  [cv_lb_scores.md](cv_lb_scores.md) の系譜(exp011 LB−CV −1.93 / exp012 −1.63 / exp023 −1.59)に連なる。
- **public の順位は private を保証しない**。我々の鉄則(per-well中央値 ≪ pooled の重テール手法は小標本LBを絶対指標にしない)が直撃する構成。
- 一方、**GBDTスタックを 0.3 混ぜている分、純セレクタ単体(8.78)よりは private 頑健**(diversity ヘッジ)。
  exp019 の知見からも「PF×spatial の混合は CV-LB gap を縮める」方向ではある。**0.7偏重が最適配分かは要検証**。

### 5.2 本線(我々の最良)との位置関係

| 手法 | 773 honest CV | public LB | 出所 |
|---|---|---|---|
| PF+KNN stack(exp019, 本線) | **9.51** | 9.559 | [exp019](../EXP/exp019/) |
| cloud-plane(exp007) | 9.98 | 9.587 | [exp007](../EXP/exp007/) |
| DWT スタック(= sub_1 の親系列) | 10.40 | 9.8 | [exp006](../EXP/exp006/) |
| セレクタ(= sub_2, spread3/seed64) | 10.37 | 8.78 | [exp023](../EXP/exp023/) |
| **本NB(0.3 ridge + 0.7 selector + proj)** | **未測定** | **(最良)** | 本書 |

→ **本NBの 773 honest CV はまだ我々の手元で測っていない**。public が最良でも、**CV では本線 stack(9.51)を上回る保証はない**。
proj の −0.33〜−0.54 が本物なら本NBの実力 CV は ~9.8〜10.0 帯の可能性があるが、**それでも exp019(9.51)に届くかは proj とブレンド配分次第**。

---

## 6. 検証提案(honest 773CV で測るべきこと)

[CLAUDE.md の鉄則](../CLAUDE.md)(773フル / flat=15.9099 で集計検算)に従い、次を切り分けると LB の正体が分かる:

1. **proj 後処理の効果を単独で測る**: 既存の materials(セレクタ or stack)に proj を被せ、773 pooled で −0.33〜−0.54 が再現するか。
   重テール井に局在する CV利得(exp024/027の de-damp と同型)なら **LB非転移の罠**を疑う。
2. **sp45(spread 4.5)を exp023 ハーネスで測る**: spread 3.0(10.37)から CV が動くか。動かないなら sp45 も微レバー確定。
3. **ブレンド配分のスイープ**: 0.3/0.7 を honest CV で per-well bootstrap し、PF重テールの大負け井が 0.7 の重みでどれだけ pooled を膨らませるか。
   exp019 流の「PF×spatial が逆相殺するか」を本NBの実材料で確認。
4. **Ridge vs hill-climbing**: 同一 OOF で結合器だけ替えて CV 差を測る(おそらく微差=仕上げレバー)。

> 運用結論: **このNBは public LB 最良だが、その主因(0.7 セレクタ)は重テール楽観の疑いが濃い**。
> 最終提出選択は **773 honest CV + well-bootstrap** で行い、public の値は方向確認に留めること。
> 取り込むなら **proj 後処理(もし honest CV で本物なら本線 stack に移植可能)** が最も筋の良い候補。

---

## 付録: ファイルと参照

- 本体: [`pub_nb/rogii-ridge-sp45-proj.ipynb`](../pub_nb/rogii-ridge-sp45-proj.ipynb)
- 構成元の解説:
  - GBDTスタック側 → [public_notebook_analysis.md](public_notebook_analysis.md)
  - セレクタPF側 → [pub_nb_physical_model_less_overfitting_analysis.md](pub_nb_physical_model_less_overfitting_analysis.md) / 前身 [pub_nb_tvt_physical_model_analysis.md](pub_nb_tvt_physical_model_analysis.md)
  - PF重テール CV↔LB → [pf_cv_lb_gap_analysis.md](pf_cv_lb_gap_analysis.md)
- 検証ハーネス候補: [`EXP/exp023/exp023_cv.py`](../EXP/exp023/exp023_cv.py)(セレクタ忠実移植・リーク排除773CV)、[`EXP/exp019/`](../EXP/exp019/)(PF×spatial ブレンド)
- NB冒頭の参照元(系譜): rogii-sel15-rerun / better-solution(LB9.956) / super-solution(TOP3) / physics-informed-baseline(10.784) / triple-signal-beam-dual-pf-lightgbm / plane-fit-formation-top-knn
