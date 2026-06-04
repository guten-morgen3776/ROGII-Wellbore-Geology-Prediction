# 公開NB分析 — `physical-model-less-overfitting-noise.ipynb` の処理解説

> 対象: [`pub_nb/physical-model-less-overfitting-noise.ipynb`](../pub_nb/physical-model-less-overfitting-noise.ipynb)
> 親NB: [`pub_nb/lb8-781-rogii-sel15-spread3.ipynb`](../pub_nb/lb8-781-rogii-sel15-spread3.ipynb)(同コードで PF seed が 128)
> 検証コード(リーク排除 773井 honest CV): [`EXP/exp023/`](../EXP/exp023/)
> 関連: [pub_nb_tvt_physical_model_analysis.md](pub_nb_tvt_physical_model_analysis.md)(前身 v12 の解説), [cv_lb_scores.md](cv_lb_scores.md), [understanding_qa.md](understanding_qa.md)

---

## 0. 結論(先出し)

- このNBは前身 [v12 物理モデルNB](pub_nb_tvt_physical_model_analysis.md) の **改良版 `lb8-781-rogii-sel15`**。
  v12 から進化した点は2つ: **(A) 隠れ井エンジンが単一スケールPFから「セレクタ機構」に拡張**された
  (井ごとに PF スケール・ビーム混合・persistence 保持を出し分ける)、**(B) PF 初期スプレッドが 2.0→3.0** に拡大。
- **このファイル独自の改変は1点だけ**: 親NB(`lb8-781-...-spread3`)から **PFのseed数を 128→64 に半減**したもの。
  著者の主張は「128 seed はノイズを過学習する。64 の方が良い」。**コード差分は `n_seeds=64` の1行のみ**(初期スプレッド3.0は親と同一)。
- **本番 LB を作るのは 100% 隠れ井エンジン(セレクタ)。** v12 と同様、可視井向けの物理モデル(`tvt_from_contacts`)は
  真の `TVT` 列と train限定マーカー列(EGFDU 等)を読むため、本物の隠しテスト(列 = `MD,X,Y,Z,GR,TVT_input` のみ・
  well id も新規)では **一度も発火しない**。可視井 RMSE ~0.007ft は**リークであってモデルの実力ではない**。
- **リーク排除 773井 honest CV(EXP/exp023, 64-seed, 評価点 3,783,989)**: セレクタエンジン pooled RMSE = **10.3680 ft**
  (flat persistence **15.9099** = exp001 と完全一致でリークなし確証 / 単一スケール pf_scale_8 **11.0018** / beam **15.6972**)。
  → セレクタの井別出し分け(PFスケール選択 + 弱いビーム混合 + persistence への保持)は、
  素のPF単体(pf_scale_8)より pooled で **−0.63 ft** の改善。**位置づけ: 公開DWT baseline(10.40)とほぼ互角(僅差で上)、
  exp012 gated PF(10.57)/exp011 v12単一PF(11.08)に勝つが、本線 cloud-plane(9.98)・PF+KNN stack(9.51)には及ばない。**
  詳細は §3 / [EXP/exp023/README.md](../EXP/exp023/README.md)。

---

## 1. NB は何をしているか(処理の全体像)

メインループ([cell-1 末尾](../pub_nb/physical-model-less-overfitting-noise.ipynb))は test の各 well について次を行う:

```
for wid in TEST_WELLS:
    hw_te, tw_te = load_well(wid, 'test')
    # (1) 可視井なら物理モデル(train限定・本番では発火しない)
    if wid in train_wids:  tvt_phys = tvt_from_contacts(hw_tr, tw_tr)
    # (2) セレクタ: 井の形状で variant を決定
    code, variant = selector_well_code(hw_te)
    # (3) 64-seed 多スケールPFアンサンブル(scale 3/5/8/12 + mean)
    pf_by_scale = run_pf_lik_ensemble_scales(hw_te, tw_ref, n_particles=500, n_seeds=64)
    # (4) 14-config ビームアンサンブル
    tvt_beam = run_beam_ensemble(hw_te, tw_ref)
    # (5) variant に従って PF/beam/persistence をブレンド
    tvt_selector = apply_selector_variant(variant, pf_by_scale, tvt_beam, last_known_tvt)
    # (6) 行ごと代入: 可視井→物理モデル / 隠れ井→セレクタ
```

評価ゾーン = `TVT_input` が NaN の行。提出 id = `{well}_{0始まり行index}`。**本番で効くのは (2)〜(5) のセレクタ経路のみ。**

### 1.1 物理モデル(可視井用・本番では死にコード) — `tvt_from_contacts`

```
TVT ≈ ref_tvt − (Z − hw[EGFDU]) + offset
```

- `ref_tvt` = typewell で Geology==`EGFDU` の TVT 最小値、`hw[EGFDU]` = 各MDでの EGFDU サーフェス予測深度(**train限定列**)、
  `offset` は真の `hw_tr['TVT']` に平均フィット。
- **正解TVTと train限定列の両方を使う幾何恒等式の焼き直し**なので train井では RMSE ~0.007ft = ほぼ正解。
  本物の隠しテストでは列もidも無く**発火しない**。詳細は [前身解説 §1.2/§2.2](pub_nb_tvt_physical_model_analysis.md)。

### 1.2 パーティクルフィルタ(PF) — `run_particle_filter`(本番エンジンの中核)

状態空間で TVT を逐次追跡する。v12 と同一構造:

- **状態**: `pos ≈ 地層面の絶対縦位置(TVT + Z)`、`rate = d(pos)/dMD`(MDあたりの傾き)。
- **初期化**: PS点(最後の既知TVT)中心に `pos ~ N(last_tvt+last_Z, 3.0)`。**`init_spread=3.0`** は PS で TVT が急変する井対策で
  v12 の 2.0 から拡大(`spread3`)。`rate` 初期値 `ir` = 直近30点の傾き中央値。
- **運動モデル**: `MOM=0.998`(高慣性)で rate をほぼ保持しつつ微小ノイズ → **直近の dip を素直に外挿**。
- **観測尤度**: 候補 `tvt_p` で typewell の GR-vs-TVT 曲線を補間 → 実測GRとの差を `gs`(GR残差std, 10–60にclip)で
  正規化したガウス尤度。
- **GRのNaNを事前補間**(`hw['GR'].interpolate(...)`): v12 からの肝。予測帯GRが高NaN率の井(000d7d20 は47% NaN)で
  PF が観測ゼロになるのを防ぐ。
- 逐次伝播→尤度更新→`n_eff < 0.5N` で系統リサンプリング→重み付き平均TVTを出力。**総対数尤度 `log_lik` も返す。**

### 1.3 多スケール尤度加重アンサンブル — `run_pf_lik_ensemble_scales`

**64 seed**(← このファイルの唯一の改変点。親は128)を回し、各 seed の総対数尤度 `log_lik` を得る。
スケール毎に `weight = softmax(log_lik / scale)` で seed を加重平均する:

```
weights = exp((log_lik − max) / scale);  weights /= sum
pf_by_scale[f"pf_scale_{scale}"] = Σ weights · preds
```

- **scale が小さい**(例 3)= 尤度差を強調 → **最も GR が合った少数 seed に集中**(自信を持って dip を追う)。
- **scale が大きい**(例 12)= ほぼ均等平均 → **保守的(persistence 寄り)**。
- `scales=(3,5,8,12)` の4本 + `pf_mean`(均等平均)を一括計算してキャッシュし、セレクタが井ごとに選ぶ。
- 著者の「128→64」変更の狙い: seed を増やしても尤度加重平均はすぐ飽和し、**増分は実質ノイズ**になるので
  半減して計算半減・汎化維持を狙う(リーク排除CVでの実測は §3 / [EXP/exp023](../EXP/exp023/README.md))。

### 1.4 ビームサーチアンサンブル — `beam_search` / `run_beam_ensemble`(14config平均)

typewell の TVT インデックス上を「GRマッチ誤差 + 移動コスト」でビーム探索する(SavGol平滑つき)。
v12 では計算するが提出に**未使用**だったが、**本NBではセレクタの一部 variant が弱く混ぜる**(後述、weight 0.05〜0.2)。
単体性能は弱い(リーク排除CVで pooled ~10、persistence 並)が、**少量混合で PF の暴走を弱く抑える材料**として復活した。

### 1.5 セレクタ機構(`sel15` の本体) — v12 からの最大の進化

**井の形状で予測の出し分けを切り替える**のがこのNBの新規性。`selector_well_code` が2つの特徴で井を分類:

| 特徴 | 意味 | 閾値 |
|---|---|---|
| `n_eval` | 評価点数(予測ゾーンの長さ) | `> 4840` で `n_bin=1` |
| `z_span` | 評価ゾーンの Z レンジ(掘削の縦変動の大きさ) | `(136.73, 185.51)` で `z_bin∈{0,1,2}` |

`code = n_bin + 2*z_bin`(0〜5)で6ビンに分け、各ビンに固定の variant を割当てる:

| code | (n_eval, z_span) のイメージ | variant | 解釈 |
|---|---|---|---|
| 0 | 短い・縦変動小 | `pf_scale_5_hold_0.2` | 中庸PF + persistence 20% 保持 |
| 1 | 長い・縦変動小 | `pf_scale_3_hold_0.15` | **攻めPF(scale3)** + 15% 保持 |
| 2 | 短い・縦変動中 | `pf_scale_12_beam_0.2_hold_0.15` | **保守PF(scale12)** + beam20% + 15%保持 |
| 3 | 長い・縦変動中 | `pf_scale_5_hold_0.15` | 中庸PF + 15%保持 |
| 4 | 短い・縦変動大 | `pf_scale_5_beam_0.05_hold_0.05` | 中庸PF + beam5% + 5%保持 |
| 5 | 長い・縦変動大 | `pf_scale_12_beam_0.2_hold_0.05` | 保守PF + beam20% + 5%保持 |
| (外れ) | — | `pf_scale_8_hold_0.2`(GLOBAL) | フォールバック |

ブレンドは `apply_selector_variant` で2段:

```
pred = (1 − beam_w) · pf_scale + beam_w · tvt_beam        # PFにビームを弱く混合
pred = (1 − hold_w) · pred     + hold_w · last_known_tvt  # persistence(最終既知TVT)へ保持
```

直感:
- **縦変動が小さい井**(z_bin 0)= 地層がほぼ水平 → 攻めのPF(小scale)で dip を素直に追う、ビーム不要。
- **縦変動が大きい井**(z_bin 2)= 掘削が暴れる → persistence 保持を弱め(5%)PF に任せるが、scale12 の保守PF + beam20% で
  暴走を抑える。
- **どのビンも persistence を 5〜20% 必ず混ぜる**(`hold_w>0`)= PF の運動ロック大負け(前身解説 §2.2)に対する保険。

> **注意(リーク的側面)**: セレクタの閾値・ビン→variant 対応は **NB に焼き込まれた固定定数**で、著者が
> whole-well CV(= まさにこの train 773井)で調整した可能性が高い。よってセレクタ経路の CV は**ごく軽い楽観**を含む。
> PF/beam/persistence の各**部品**そのものはリークなし(§3 で部品も併記して切り分ける)。

---

## 2. このファイル独自の改変 = PF seed 128→64

`physical-model-less-overfitting-noise.ipynb` と親 `lb8-781-rogii-sel15-spread3.ipynb` の**コード差分は実質1行**:

```diff
- pf_by_scale = run_pf_lik_ensemble_scales(hw_te, tw_ref, n_particles=500, n_seeds=128)
+ pf_by_scale = run_pf_lik_ensemble_scales(hw_te, tw_ref, n_particles=500, n_seeds=64)
```

(冒頭のmarkdownが docstring に変わった差は処理に無関係。初期スプレッド3.0・セレクタ・ビーム・物理モデルはすべて同一。)

> なお、このNB本体は**呼び出しだけ `n_seeds=64` に変えたが、コメント/print/docstring は親の "128-seed" のまま残置**している
> (`# 128-seed likelihood-weighted PF ensemble`, `print('  PF 128-seed lik-ensemble OK')`)。実行値は 64 が正しく、
> コメントは陳腐化した残骸。**挙動は 64 seed**(検証: [EXP/exp023](../EXP/exp023/) は実行値 64 を忠実移植)。

著者の主張「128 seed はノイズを過学習する。64 で十分」の妥当性:
- 尤度加重平均 `softmax(log_lik/scale)` は**少数の高尤度 seed が支配**するため、seed を倍増しても**有効サンプル数はすぐ飽和**。
  64→128 の追加 seed は低尤度=低重みで入り、平均をほぼ動かさない(=「ノイズ」)。
- ただし PF 自体が確率的なので seed を**減らしすぎる**とアンサンブル分散が増えて逆効果。64 は計算半減と安定のバランス点という主張。
- 前身解説 §2.2 でも「PF 32-seed 9.512 vs 128-seed 9.445」と **seed数依存は小さい**ことを実測済み
  (160井・単一scale)。本NBの「128→64」はこの知見と整合的(大勢に影響しないので軽くする)。

---

## 3. リーク排除 773井 honest CV(EXP/exp023 で実測)

### 3.1 検証設計([EXP/exp023/exp023_cv.py](../EXP/exp023/exp023_cv.py))

**問い**: このNBの**隠れ井エンジン(セレクタ)**は、リークを排した公式同等指標(773井 pooled RMSE)で実際いくつか?

**手段**: NB の PF/beam/selector コードを**そのまま移植**(`n_seeds=64`)し、train 773井を**擬似隠れ井**として採点する。

- 予測器が見るのは `TVT_input`(評価帯NaN)・`Z,MD,GR`・typewell のみ = **本物のTEST列と同じ**。
- 真の `TVT` は**採点だけ**に使う(物理モデル `tvt_from_contacts` は走らせない)。
- セレクタ最終ブレンドに加え、**部品**(各スケールPF・pf_mean・beam・persistence)も併記してリーク切り分けと寄与分析を行う。
- 集計の正しさの検算: flat persistence の pooled が **exp001 の 15.9099 と一致**するかでハーネスの集計が公式773CVと
  同一であることを確認([CLAUDE.md の鉄則](../CLAUDE.md))。

### 3.2 結果(773井フル, 64-seed, 評価点 3,783,989, リーク排除 pooled RMSE)

| 手法 | pooled RMSE | per-well 中央値 | persistence 勝率 | 備考 |
|---|---|---|---|---|
| flat persistence | **15.9099** | 10.665 | — | アンカー。**exp001 と完全一致** → 集計は公式773CVと同一(リークなし確証) |
| **SELECTOR(NB本番エンジン)** | **10.3680** | **5.859** | **78%** | ★本命。95% well-bootstrap CI **[9.348, 11.429]** |
| pf_scale_12(最保守・単一スケール最良) | 10.9487 | — | — | 大scale=ほぼ均等加重=保守。単一では最良 |
| pf_scale_8 | 11.0018 | 5.690 | 75% | NB の `tvt_pf` 既定スケール |
| pf_scale_5 | 11.0649 | — | — | 中庸 |
| pf_scale_3(最攻) | 11.1979 | — | — | 小scale=高尤度seedに集中=攻め=最悪 |
| pf_mean(均等平均) | 11.5221 | — | — | 尤度加重を捨てた均等平均 → 劣化(尤度加重は効く) |
| beam 14-config | 15.6972 | — | — | persistence 並 = 単体ほぼ無価値(セレクタは弱く混ぜるだけ) |

**他施策との位置づけ**(すべて 773井 pooled CV, [cv_lb_scores.md](cv_lb_scores.md)):

| 基準 | 773 CV | exp023 selector(10.3680)との差 |
|---|---|---|
| exp019 PF+KNN stack | 9.5119 | **+0.86**(selector 負け) |
| exp007 cloud-plane | 9.9754 | **+0.39**(selector 負け) |
| **exp023 selector** | **10.3680** | — |
| 公開 DWT baseline | 10.4046 | **−0.04**(ほぼ互角・僅差で上) |
| exp012 gated PF | 10.5688 | **−0.20**(selector 勝ち) |
| exp011 v12 単一スケールPF | 11.0791 | **−0.71**(selector 勝ち) |

(数値は [EXP/exp023/run_773.log](../EXP/exp023/run_773.log) / [README.md](../EXP/exp023/README.md) 確定値。`exp023_cv.py` の PF/beam/selector は NB と**バイト一致のロジック**で移植・リークなしを多エージェント検証済)

### 3.3 読み取り

- **集計はリークなし・公式773CVと同一**: flat persistence pooled が **15.9099 = exp001 と完全一致**
  ([CLAUDE.md の検算](../CLAUDE.md)を満たす)。よって selector 10.3680 は公式 773 CV と同じ土俵の値。
- **セレクタの井別出し分けは本物の改善(−0.6〜−0.7ft)**: 単一スケールPF(pf_scale_8 11.00 / v12 exp011 11.08)に対し
  selector 10.37 は pooled −0.63〜−0.71。単一スケール最良は**保守的な scale_12(10.95)**で、攻めの scale_3(11.20)は最悪
  = **「PFは攻めるほど pooled で損」**。セレクタはそれを**井ごとに**「縦変動大の暴れ井は scale_12+beam混合+5%hold、
  おとなしい井は scale_5/3」と出し分けて、単一最良(10.95)すら −0.58 上回る。ただし selector が pf_scale_8 に
  **per-well で勝つのは53%だけ**(中央値は pf_scale_8 の方が僅かに良い) → セレクタの利得は**勝ち井を増やすのでなく
  大負け井の損失を削る**ことから来る(persistence hold が PF 運動ロック大負け[前身 §2.2]への保険)。
- **重テール = LB が CV より大きく良く出る罠**: per-well 中央値 5.86 ≪ pooled 10.37。**top-10井で全SSEの26.3%・
  top-25井で40.4%**を占め、最悪5/10/25井を除くと pooled は **9.42 / 8.97 / 8.16** へ急落する。これは PF系の
  重テール署名([cv_lb_scores.md](cv_lb_scores.md), exp011 LB−CV −1.93)そのもの。実際このNB(64-seed版)の **public LB
  = 8.777**(LB−CV = **−1.59** の大負ギャップ = PF系重テールの罠の系譜)は **52井小標本が壊滅井を取りこぼした favorable draw**
  で過信禁物 → **private は honest CV ~10.37(CI [9.35, 11.43])へ回帰**する見込み。なお **親NB 128-seed の LB 8.781 と
  64-seed の 8.777 は Δ0.004 = 52井ノイズ(±1.6)内で識別不能** → 著者の「128→64 で過学習減」主張は LB では裏付けられない
  (seed数は微レバー)。総じて selector エンジンは **本線(cloud-plane 9.98 / PF+KNN stack 9.51)には
  及ばず、DWT baseline(10.40)とほぼ互角、gated/raw PF には勝つ**、という second-tier の単一モデル。

---

## 4. あなたの本線への含意

- このNBの隠れ井エンジン(セレクタ)は、前身 v12 の単一スケールPF(773CV ~11.08, [exp011/exp012](pub_nb_tvt_physical_model_analysis.md))
  に対し、**井別の scale 選択 + persistence 保持**で pooled を改善する方向。**persistence 保持(hold_w)** が PF 重テールの
  大負け([[rogii-exp012-pf-gate-blend]] / 前身 §2.2 の運動ロック井)を抑える保険として効くのが要点。
- ただし **PF 系は LB が CV より大きく良く出る重テールの罠**([cv_lb_scores.md](cv_lb_scores.md), exp011 LB−CV −1.93)。
  このNB(64-seed版)の **public LB = 8.777**(LB−CV −1.59)も **52井小標本の favorable draw** を含むため、
  **過信せず 773 honest CV(10.37)で評価**する。親 128-seed の 8.781 とは Δ0.004 = ノイズ内で識別不能。
- 本線(PF+KNN blend [[rogii-exp019-stack]] CV 9.51 / cloud-plane CV 9.98)との比較は §3 の確定 pooled で行う。
  セレクタの **hold/scale 出し分け**が本線スタックの PF 成分に移植可能かが次の検討点。

---

## 付録: ファイル

- 検証ハーネス: [`EXP/exp023/exp023_cv.py`](../EXP/exp023/exp023_cv.py)(リーク排除・セレクタ忠実移植・部品併記・well-bootstrap CI)
- 生ログ / per-well CSV: [`EXP/exp023/run_773.log`](../EXP/exp023/run_773.log) / `EXP/exp023/exp023_cv_results.csv`
- 実行: `EXP/exp008/.venv/bin/python EXP/exp023/exp023_cv.py 773 64 500 9`(arm64 py3.11 venv, 9プロセス並列)
- 前身 v12 の詳細解説: [pub_nb_tvt_physical_model_analysis.md](pub_nb_tvt_physical_model_analysis.md)
