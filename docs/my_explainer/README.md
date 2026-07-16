# 手法概要（チーム共有用）— マルチアーム・ブレンド と PF 高速化

ROGII - Wellbore Geology Prediction における私（aoki）のパイプライン概要です。
最良 CV/LB 近傍の 3 実験（**exp226 / exp234 / exp236**）を軸に、①各アームの概要と CV/LB、
②CV 戦略、③ブレンド方法と比率調整 を説明し、その後 **PF（粒子フィルタ）の大幅高速化** と
base 比の CV/LB 変化・推論時間をまとめます。

> **用語（前提）**
> - **honest 773 CV**: train 773 井を typewell-fold で OOF 予測し、全評価点をプールした RMSE。**公式集計（全予測点プール RMSE）と同一**。集計健全性は毎回 `persistence pooled = 15.9099` で検算する。
> - **public LB**: test 200 井のうち **固定 52 井（26%）** のプール RMSE。private は残り 148 井。
> - **projection**: 予測を「地層に沿う幾何残差 dU 空間」の低次多項式へ robust 射影する後処理（exp094、deg4 / raw_w0.30）。学習不要。
> - **persistence**: PS 点の TVT をそのまま横引きするベースライン（CV 15.91）。

---

## 全体像（1 枚）

**異なる原理のアーム（PF / CB / CNN / WARP / HMM / 幾何 / persistence）を、honest 773 CV 上で
互いの脱相関を確認しながら凸ブレンドする**、というのが手法の骨格です。

- 最終到達点:
  - **private 本命 = `exp234_balanced`（honest CV 7.1774）**
  - **public 最良 = `exp236`（public LB 6.775 = team 最良）**
- すべての判断の土台は **2 軸モデル（exp175）**:
  - `honest CV = private 期待`（148 井、判断の主指標）
  - `public LB = 固定 52 井の別事実`（favorable draw の露出で動く、最終選定の絶対指標にしない）

---

# 第 I 部: マルチアーム・ブレンド

## 1. 各アームの概要と CV/LB

各アームは **原理が異なる**ため、残差が互いに相関しにくく、凸ブレンドで誤差が打ち消し合います。
下表は **standalone（単体）** の値です。

| arm | 手法の概要 | honest CV | standalone LB | LB−CV | ブレンド内の役割 |
|---|---|---:|---:|---:|---|
| **PF** (exp219) | 脱相関 PF。selector_decorr + cseg anchor + gate + 崩壊井 UK 救済（PF 4 本 = base/stiff/combined/cseg） | 9.352 | 8.098 | −1.25 | 主力・重テール（発散井）救済 |
| **CB** (exp218 / exp234 `m23add`) | CatBoost + 幾何ドリフト特徴（`exp195_d` + `m2_d`/`m3_d` を併用） | 8.225 → **8.113** | 8.011 | −0.21 | 単体最強・安定核 |
| **CNN** (exp176) | U2Net（refined-31 特徴・5 段・入力 likpf = exp160 正準 PF） | 9.259 | 9.107 | −0.15 | モデルクラス多様性 |
| **WARP** (exp207) | GR ワープ（`dz/dmd` 積分器・幾何 × GR のシナジー、絶対レベル未使用） | 11.309 | 9.422 | −1.89 | 強脱相関・public 有利 |
| **HMM** (exp224) | 厳密 2 次 Forward-Backward スムーサー（GPU numba.cuda） | 11.050 | 8.604 | −2.44 | 脱相関・public 最有利 |
| **geo** (exp233 M3) | 公開 NB v2 の幾何アーム（局所線形ドリフト場） | 9.358 | 10.359 | **+1.00** | private 専用（public 罰あり） |
| **persistence** | PS 点 TVT の横引き | 15.910 | 15.883 | −0.03 | 負の重みで de-shrink 補正 |

### 各アームの説明

7 つのアームは、原理を **「坑井内トラッカー系（PF/HMM/WARP）」「機械学習系（CB/CNN）」「空間内挿系（geo）」「ベースライン（persistence）」** の 4 系統に大別できます。系統が違うほど残差が相関しにくく、ブレンドで効きます。

#### PF（粒子フィルタ, exp219）— 主力
- **基本原理**: 逐次モンテカルロ。状態 = `(TVT 位置, dip-rate)`。各粒子が「mom = 0.998 の持続 + プロセスノイズ」で
  TVT 軌道を伝播し、各点の坑井 GR を **型井（垂直参照井）GR との一致度で尤度評価** → 重み付け・systematic resample。
  **128 seed × 500 粒子**のアンサンブル。TVT が地層に沿って評価ゾーンでほぼ一定という性質を、GR パターン照合で追う。
- **弱点**: 素の PF は一部の井で **seed が暴走して発散**する（重テール＝ worst 5% の井が SSE の 51% を占める）。
  しかも **seed / 粒子を増やしても改善が飽和**する（exp181: 128→512 seed で CV 不変）。誤差の律速は
  「井別レベル offset」という構造的な壁で、モンテカルロ分解能ではないため。

##### ★ PF 亜種（variants）— 脱相関のためのラインナップ
発散対策の鍵は「同じ PF を平均する」ことではない。**PF 内部の変種は残差相関の床が 0.88**（exp203、共有 nugget が壁）で、
どれだけ混ぜても頭打ちになる。そこで **少しずつ別方向の誤差を持つ亜種**を作り、脱相関ブレンドで発散井を打ち消す。

| 亜種 | 定義（base からの差分） | pooled CV |
|---|---|---:|
| **base** | 正準 PF（mom 0.998 / pn 1.0 / scale 5 / 型井参照 / 128 seed×500 粒子） | 10.72 |
| **stiff** | プロセスノイズを一律 **×0.7** に抑えた版（spread を締める） | 11.08 |
| **combined** | 尤度参照を「**自ビルド × 型井**」の距離合体 ramp に差替（`w = clip(1−d/2400)`） | 10.52 |
| **cseg** | 軌道モデルを per-row の momentum → **区分線形セグメント SMC** に置換（exp212） | 10.68 |
| **selector** | 公開 sel15-spread3: **scale ルーティング + beam 探索 + persistence-hold** で発散を処理 | 10.17 |
| **selector_decorr** | selector の base 成分を `0.65·base + 0.35·stiff` の脱相関ブレンドに置換（exp211） | 10.08 |

- **相関の階層**: PF 内部変種どうしは ρ ≈ 0.88（床）。これに対し **cseg は stiff と ρ 0.72**、
  **HMM は PF と 0.58**、**WARP は PF と 0.46〜0.51** と、外側の手法ほど強く脱相関する。だから
  「PF を厚くする」より「cseg / HMM / WARP を混ぜる」方が効く。

##### ★ exp219 winner の構成
- **anchor（予測の芯）** = `0.65·selector_decorr + 0.35·cseg`。
- **gate** = `dis(selector_decorr, combined)` = 2 本の PF 予測の不一致度で「崩壊しそうな井」を検出（AUC 0.75）。
- **rescue** = **崩壊と判定した井だけ UK（空間クリギング）で救済**（健全井は PF のまま = UK の public 罰を持ち込まない）。
- **効く理由**: cseg は stiff に **冗長でなく additive**（matched-control で cseg −0.219 vs stiff −0.027 = **8 倍**）。
  区分線形セグメント PF が stiff とは別方向の誤差を運ぶため、anchor に混ぜて初めて −0.22 が出る。
- **CV/LB**: honest 9.35 / LB **8.098**（PF 系提出の LB 最良）。ブレンドでは主力＋重テール救済を担う。

#### HMM（exp224）— 坑井内トラッカー系・最強の脱相関軸
- **原理**: 状態 `(TVT 位置, dip-rate)` の隠れマルコフモデル。運動モデル（mom = 0.998 + GR emission）は **PF と同一**だが、
  粒子サンプリングの代わりに **格子上で厳密に marginalize** する。= **「PF の厳密・双方向（forward-backward）版」**。
- **性質**: 単体は 11.04 で PF base（10.72）に負ける（格子 marginalization は過剰決定でない井を **過平滑化**し、
  PF の鋭い定位を鈍らせる）。しかし **PF からの残差相関が 0.58** と、PF 内部変種の相関床 0.88 を大きく下回る
  ＝ **PF 族で初めての、質的に別クラスの脱相関軸**。近傍密度に依存しない純トラッカーゆえ public 最有利（LB−CV −2.44）。
- **CV/LB**: honest 11.05 / LB 8.604。単体では使わず、**脱相関アームとして exp226 に α = 0.16 で追加**。GPU numba.cuda 化で高速。

#### WARP（exp207）★ 自分固有のアーム — 幾何条件付き波形登録の増分積分器
公開手法の移植ではなく **自作の脱相関アーム**。仕組みと「なぜ効くか」を exp214 / exp239 / exp240 / exp241 で徹底的に解剖した。

- **アーキテクチャ**: 小型 1D CNN（**SCA-U2Net 6 段・約 410k params** + **型井 cross-attention** + cumsum ヘッド）。
  各 typewell fold で学習、**100 epoch まで回す**（★最大レバーは epoch 数だった — 40ep 打切りだと undertraining で
  13.16、100ep 収束で 11.31、Δ−1.84。EMA・段数・backbone は wash）。
- **入出力**: 入力 = **15ch**（GR 系 7 = 生 GR・1/2 次微分・包絡・平滑 sm5/sm15・局所 std ＋ 幾何系 8 =
  `z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth`）＋ 型井トークン（型井 GR・型井 TVT 相対）。
  出力 = **per-step の TVT 増分 `inc`** → **cumsum で積分**して TVT 軌道を復元。
- **機序（一言）**: **局所幾何スロープ `dzdmd` の増分積分器**。GR を幾何で **乗算ゲート**して微小増分を作り、
  坑井方向へ積分する。TVT の**絶対レベル（井別 offset）は使わない**。

##### なぜ効くか（機序を exp214/239/240/241 で解析。要点だけ）

- **GR も幾何も単独では弱いが、"GR × 幾何" の相互作用に精度が宿る**（GR だけ・幾何だけで学習すると弱く、両方入れて初めて
  11.31 まで下がる）。WARP は「~12–24ft の窓で GR **波形**を読み、それを幾何で**乗算ゲート**して微小な増分を作り、坑井方向へ
  **積分**する」という 2 段構えで、この相互作用を復号している。
- **絶対レベル（井別 offset）は使っていない**。局所的な幾何スロープを積分して**形（shape）だけ**を復元する。
  → だから **GR を型井に合わせ込む（レベル登録する）PF/UK 系とは誤差の方向が別**になり、**強く脱相関する**（＝ blend 価値の源）。
- **同じ特徴を HGB に入れても出ない**（頭打ち）。「窓で波形を読む × 幾何ゲート × 積分」は 1 点ずつ処理する木では原理的に
  作れず、**敗因は特徴でなくアーキテクチャ**（手作りの系列特徴を足してもほぼ埋まらない）。
- **これ以上は表現力（モデルサイズ）を上げても伸びない（情報律速）**。誤差の約 2/3 は「井ごとの絶対レベルのズレ」で、
  坑井 ID を入力に持たない以上どの手法でも構造的に当てられない（積分定数のようなもの）。残りの「形」の部分は既に限界まで学習済み。

> **一言でいうと**: WARP は「絶対レベルを登録せず、幾何スロープを GR 波形でゲートしながら積分する」ネット。
> 単体は弱い（11.31）が、**"GR レベル登録をしない" 独自の誤差方向**を持つため PF/UK と強く脱相関し、**PF×WARP ブレンドで −1.60** の大利得を生む。

- **CV/LB**: honest 11.31 / LB 9.422。**推論が桁違いに軽い**（200 test 井が数分、5-fold アンサンブルも実質ゼロコスト、410k params）＝
  重い PF に軽い異手法アームを足す runtime 効率が非常に良い（「runtime budget is part of the model」）。

#### CB（CatBoost, exp218 / exp234 `m23add`）— 単体最強・安定核
- **原理**: 勾配ブースティング木（**対称木 + ordered boosting**）。exp034 の 773 井 3.78M 点で学習、typewell 5-fold OOF、
  後処理 `apply_pp`。HGB から CB へ移行して単体最強になった（利得の正体は **within（井内 shape）成分を一貫して −0.12〜0.13 改善**＝
  対称木が shape の過学習を抑える）。
- **特徴（ざっくり、`aug_top50` = 50 列）**:
  - **parquet 系 33 列**（公開 NB 195 特徴を importance で刈り込み）: 型井 GR との**位相ずらし相関**（`tda*`/`tdbc*`/`tdpf*`）、
    **beam 一致度**（`beam_cons_d` 等 = PF beam の合意）、スロープ（`slp_*`）、近傍密度（`dense_*`）、幾何（`dx/dy/dxdmd/md_since`）。
  - **e70 系 14 列**（exp070 近傍幾何/GR）: 近傍井から推定した**空間ドリフト**（`geom_drift_o/c/global`）、近傍距離、strike、
    GR 差分（`dgr*`/`absdgr*`）、型井正規化 GR。
  - **NEW 3 列**: **`exp195_d`**（K16-kNN の幾何ドリフト予測 = 最重要・単独 rank 1）、**`pf_combined_d`**（PF 予測）、
    **`pf_seedstd`**（PF の seed 分散 = 崩壊の目印）。
  - exp234 の `m23add` はこれに **`m2_d`/`m3_d`**（exp233 の**収縮版**ドリフト予測）を併用して 52 列。
    ★生ドリフト（`exp195_d`）を残したまま**併用**するのが正解（差し替えは振幅情報を潰して逆効果）。
- **CV/LB**: honest **8.11**（m23add）/ LB **8.011**。CV → LB がほぼ 1:1 で転移する素直なアーム。ブレンドの安定核。

#### CNN（U2Net, exp176）— モデルクラス多様性
- **原理**: セグメンテーション系の 1D CNN（U2Net、**refined-31 特徴・最深 pool 削除の 5 段構成**、324k params、5-fold アンサンブル）。
  坑井の特徴系列を **31 チャンネル**として与え、評価ゾーンの TVT を回帰する。
- **特徴（ざっくり、`refined-31` = 31ch。公開 56ch から ablation で有害な 25 列を除いた版）**:
  - **GR/幾何系**: `gr, gr_env, dz_dmd, dx_dmd, md_since, frac`
  - **PF 系**: `pf_ancc_d, pf_ens_d, pf_std, likpf_s3/5/8/12`（**likpf 4 本 = exp160 正準 PF の尤度**で最重要）,
    `tdpf_n5`, `beam_cons_d, beam_sm5_d`
  - **DTW 系（型井 GR 整合）**: `dtw_stoch_mean_d, dtw_r50_d, dtw_slope_mean, dtw_vs_beam, dtw_vs_pf, tddtw_n5/0, dtw_stoch_cv`
  - **面/TVT 系**: `form_mean_d, tvtF_ANCC_d, tvtF_BUDA_d, tvt_dense_d, tvt_densew_d, tdbc_n5, sig_std`
- **性質**: 有害な 25 列を除いた refined-31 が **LB 転移する土台**（全特徴 full64 は破滅井を生んで LB 失敗、refined31 が正解）。
  木 / PF とアーキが違うので **脱相関源**。CV → LB が 1:1 転移（harness が LB-faithful）。
- **CV/LB**: honest 9.26 / LB 9.107。

#### geo（exp233 M3）— 純幾何・private 専用
- **原理**: 純幾何 path-integral（**GR 不使用**）。近傍井（ドナー）から空間ドリフト場を推定し、`TVT += κ·(−dZ + ĉ)` で
  経路積分。M2/M3 は **局所線形 ridge** + **√pos 減衰**（ラテラル末端ほど累積誤差が増えるので収縮）+ **θ_loc committee**
  （局所ディップ方位でテール救済）+ dual field。
- **性質**: honest 9.36 と単体は悪くないが、UK/幾何族の **「public 罰」**（CV 改善が public に乗りにくい、LB−CV **+1.00**）を持つ。
  → ブレンドに独立アームとして入れると **private では効くが public は痛める**（exp234 で実証）。**private 専用カード**。
- **CV/LB**: honest 9.36 / LB 10.359。

#### persistence — ベースライン兼 de-shrink 補正
- **原理**: PS 点の TVT をそのまま横引きするだけ（TVT は地層に沿うので評価ゾーンでほぼ一定、という性質を使う最も素朴な予測）。
- **役割**: 単体 CV 15.91 と当然弱いが、ブレンドでは **負の重み**（−0.08〜−0.17）で、他アームが persistence 側へ
  寄りすぎた分（過収縮）を **押し戻す de-shrink 補正項**として使う。

**読みどころ**:
- **CB が単体最強**（CV 8.11 / LB 8.01）。他は単体では CB に劣るが、**脱相関しているのでブレンドに足すと効く**。
- `LB−CV`（= public 有利度）が **アームごとに大きく違う**。HMM −2.44 / WARP −1.89 / PF −1.26 は
  「近傍密度に依存しない坑井内トラッカー」ゆえ spatial CV 楽観を受けず、**固定 52 井で favorable**。
  逆に **geo は +1.00 で public 罰**（幾何族は public-unfavorable、exp175 軸 2）。
- この `LB−CV` の差が、後述の「public 特化（exp236）」と「private 本命（exp234）」を分ける鍵になる。

---

## 2. CV の算出方法

採否はすべて **honest 773 CV** で判断する。その算出方法は以下。

- **honest 773 tw-fold OOF**: train 773 井を typewell-fold に分け、対象 fold を除外して学習した OOF 予測で
  全評価点をプールした RMSE を取る。**これが公式集計（全予測点プール RMSE）と一致**する。
- **必ず 773 フルで測る**: 部分集合は重テール手法（PF 等）で楽観化するので使わない
  （PF を 160 井で測ると 9.45、773 フルでは 11.08 と −1.6ft も楽観）。
- **集計健全性の検算**: 毎回 `persistence pooled = 15.9099`（exp001）と一致するかを確認する（一致しなければ集計バグ）。
- **projection 後処理込みで測る**: ブレンド予測を `dU`（地層に沿う幾何残差、PS 点で 0 アンカー）空間へ
  deg4 robust 射影した後の値で CV を出す（exp094、学習不要）。
- **重みの検証は nested group-5fold OOS**: 重みを fold 内で再フィット → holdout で評価し、転移するかを見る
  （in-sample の CV だけで重みを決めない）。

---

## 3. ブレンド方法と比率調整

### 基本形
- **凸ブレンド + persistence 負重み（Σ = 1）**、最後に projection で仕上げる。
- 例（exp226 safe, 制約付き α_HMM = 0.16）:

```
pred = 0.1848·PF + 0.4158·CB + 0.1848·CNN + 0.1386·WARP − 0.084·pers + 0.16·HMM
     = 0.84 × exp222_safe(PF .22 / CB .495 / CNN .22 / WARP .165 / pers −.10) + HMM 0.16
（この後 projection）
```

### ★ 比率調整の原則: 「制約付き追加（1DOF）」
- **base 重みは動かさない。新しいアームだけ α を足す**（HMM は α = 0.16、geo は α = 0.16〜0.22）。
- 理由（§2 の nested OOS 検証）: full 再最適は in-sample では下がるが OOS では必ず壊れる
  （重み再最適化は anti-transfer）。**「足すが、既存は動かさない」が正解**。

### ★ アームを効かせる 2 経路（加法的）
1. **CB の特徴として併用**（`m23add`）: CB 内部で幾何ドリフトの「収縮量」を学ばせる補正。
   - ⚠ **「差し替え」は逆効果**（exp234: `exp195_d` → M3 置換で +0.050 悪化）。生のドリフト振幅を潰すため。
   - **「併用」が正解**（生 `exp195_d` + 収縮済み `m2_d`/`m3_d` を両方渡す → CV −0.142、P = 0.957）。
2. **独立アームとしてブレンドに混ぜる**: ブレンド段での脱相関。
- この 2 つは **別々に効く**（exp234 の A + B が加法的に −0.18〜0.24）。

### 3 variant 運用（safe / balanced / private）
同じ構成で **WARP/HMM/PF の露出量を変えた 3 種**を用意し、2 軸で使い分ける:

| variant | 性格 | 代表候補 | honest CV（= private 期待） | public LB |
|---|---|---|---:|---:|
| **balanced** | public 露出厚め | exp226 balanced | 7.4179 | **6.897**（当時 team 最良） |
| **safe** | 最頑健 | exp226 safe | 7.4325 | 7.115 |
| **private** | public 露出最小 | exp226 private | **7.3798** | 7.160 |

- ★ **順位が CV と LB で綺麗に反転**する（exp175 の 2 軸）:
  `honest CV: private < balanced < safe` / `public LB: balanced < safe < private`。
- **最終選定則**: **private 本命は honest CV で選ぶ**。public 枠は当たり draw を維持する（2 枠運用）。

---

## 4. exp226 / exp234 / exp236 の位置づけ

3 実験は「同じブレンド骨格の発展形」です。

### exp226 — HMM を 6 本目として制約付き追加
- exp222 の 5 アーム（PF/CB/CNN/WARP/pers）に **HMM を α = 0.16 で追加**。
- HMM は全アームから脱相関（残差 ρ 0.24〜0.51 ≪ PF/CB/CNN 内部の 0.74〜0.77）。
- **★ public LB 6.897（balanced）= 当時 team 最良（初の 7.0 割れ）**。

### exp234 — 幾何アーム（exp233）を 2 経路で統合
- **OPTION A**: CB 特徴に `m23add` 併用（無条件で得、転移リスク 0）。
- **OPTION B**: geo を 7 本目の独立アームに（private は得だが public は罰）。
- **★ private 本命 = `exp234_balanced`（A + B, honest CV 7.1774）** = exp226 balanced から **−0.241**。
- LB 実測で 2 軸が的中: geo アーム追加は **private 改善 / public 悪化**（geo の public 罰 +1.0 が効く）。

| 候補 | 構成 | honest CV | public LB 実測 |
|---|---|---:|---:|
| exp234_balanced | A+B（CB=m23add + geo arm α0.22） | **7.1774** | 7.120 |
| exp234a_safe | A のみ（重み = exp226） | 7.3578 | 7.006 |
| exp234a_balanced | A のみ（重み = exp226） | 7.3582 | 7.037 |

### exp236 — public LB 特化の 1 本
- **鍵**: public LB は **固定 52 井**の値 → 各アームの standalone 実測 LB は「運」でなく**その集合上の事実**。
- そこで **public 有利アーム（HMM/WARP/PF）を厚く、CNN を捨て、geo は入れない**:

```
pf .2875 / CB .2875 / cnn 0 / warp .2875 / hmm .2875 / pers −0.15
```

- **★ 予測 6.767 ± 0.091 → 実測 public LB 6.775（誤差 +0.008 = 0.09σ）= team 最良 public**。
- ⚠ **private 枠には選ばない**（honest CV 7.5488 は exp234_balanced より悪い）。これは public 52 井への設計利得。
- 予測モデル: `model_rmse(w, 観測アーム LB, ρ)`。楽観バイアスが「分散化利得 div」に線形（corr +0.77）と分かり、
  div 補正で LOO bias +0.002 / MAE 0.070。**public は総当たり提出でなく設計して当てにいける**ようになった。

### 最終 2 枠の推奨
| 枠 | 提出 | 根拠 |
|---|---|---|
| **private 本命** | `exp234_balanced`（honest CV 7.1774） | 判断軸 = honest CV = private 期待 |
| **public 枠** | `exp226 balanced`（実測 6.897）を維持 | 当たり draw を捨てる理由がない |

---

# 第 II 部: PF（粒子フィルタ）の大幅高速化

PF は本パイプラインの主力アームだが、素朴実装だと非常に遅い。**答え（スコア分布）を一切変えずに
桁で高速化**したのが以下です。base を **exp160（CPU numba）**、高速化版を **GPU 移植（exp180/181）** とします。

## 5. 高速化の方法

### base = exp160（numba_grid, CPU）
- **律速は per-step の GR 補間**（`np.interp` の二分探索）であって RNG ではない、と特定。
- **O(1) 等間隔グリッド補間**に置換した瞬間に効いた（1.77x → **7.46x**）。`prange` で seed 並列。
- Kaggle は CPU 4 コアで実効（numba njit + prange が動作）。
- ⚠ 落とし穴: numba MT を **連番 seed で seed すると相関**し発散井で誤り（+1.44 悪化）→
  `SeedSequence` で decorrelate して解決。

### 高速化版 = GPU 移植（exp180 numba.cuda fused kernel → exp181 提出）
- **時間ループ全体を 1 回のカーネル起動**で回す（per-step カーネル起動を排除＝ GPU で効かせる肝）。
- `pos/rate/w` を **shared memory 常駐**、systematic resample を Hillis–Steele scan + 二分探索。
- RNG = **xoroshiro128p**（substream を jump-ahead で decorrelate → 連番 seed バグを原理的に回避）。
- **多坑井 batched** でカーネル起動・host 往復を井間償却。
- 安全網: per-well と batched を median|Δ| < 30ft で照合する parity gate（誤値を絶対に出さない）。

### 速度実証（773 井 honest CV, exp180 ベンチ）
| エンジン | 773 総時間 | ms/well | speedup |
|---|---:|---:|---:|
| numba_grid (CPU, exp160) | **9018.6s ≈ 2.5h** | 11667 | 1.00x |
| cuda_f32 per-well (GPU) | 297.1s ≈ 5.0min | 384 | **30.4x** |
| **cuda_f32 batched (GPU)** | **239.7s ≈ 4.0min** | 310 | **37.6x** |

→ **773 井 honest CV を約 4 分**で回せる（従来 2.5h）。PF 系の CV 反復の回転が桁で上がる。

## 6. base 比の CV/LB 変化 = 高速化はスコアを動かさない

| | 実装 | 773 honest CV | public LB | 出典 |
|---|---|---:|---:|---|
| **base** | exp160 numba_grid (CPU) | 10.7248 | **8.929** | exp160 |
| **高速化版** | exp181 cuda_f32 batched 128seed (GPU) | 10.8123 | **9.018** | exp181 実測 |
| **差** | — | **+0.0875** | **+0.089** | — |

- **CV 差 +0.0875 ≈ LB 差 +0.089 が一致** → 差は全て **別 RNG stream（numba MT → xoroshiro128p）の
  seed 実現分散**（±0.2〜0.35ft の帯）。**GPU 化自体はスコアに影響しない**。
- 補強（exp181 seed sweep）: 128/256/512 seed = 10.81 / 11.05 / 10.84 と **非単調**。
  seed 増が系統的に分散を縮めるなら単調収束するはず → 揺れは **重テール draw**（どの発散井が pool を
  支配するか）であり、**seed 増で CV は改善しない**（128 で実質収束）。
- LB−CV ≈ −1.8 は PF 系の重テール favorable-draw の系譜（public 52 井が失敗テールを取りこぼす）。
  **private 148 井は ~10.5-11 へ回帰見込み**（過信禁物）。

## 7. 各手法の 200 井 test 推論時間（横断比較）

「速さ = チームマージ・アーム追加の計算余地」を数字で示します。

| 手法 | エンジン | 200 井 test 推論時間 | 備考 |
|---|---|---:|---|
| **PF standalone（base）** | exp160 CPU numba (4 コア) | **~1h** | LB 8.929（exp160 README / cv_lb 記載値） |
| **PF standalone（高速化）** | exp181 GPU cuda batched | **~4 分** | LB 9.018 |
| PF blend arm | exp219 CPU numba 4 本 | ~3-4h | — |
| PF blend arm（GPU） | exp219 numba.cuda batched | **20 分** | LB 8.143（±RNG） |
| CB arm | exp218（学習 GPU 数分 + テスト特徴 PF = CPU 2 本） | 90-135 分 | ★ 新律速 |
| CB arm（GPU-PF） | exp231 | **NB 全体 12 分** | ただし public +0.185 損 |
| HMM arm | exp224 numba.cuda | 8-15 分 | — |
| CNN arm | exp176（U2Net + likpf PF 1 本） | ~60 分 | — |
| WARP arm | exp207 RNN (CPU) | ~5 分 | — |
| **フルブレンド** | exp226 / exp234（PF = CPU） | **5h** | PF 律速 |
| **フルブレンド 高速版** | exp230（PF アームのみ GPU 化） | **約 3 時間（実測）** | スコアは exp226 と同等 |
| public 特化 | exp236（5 アーム） | 約 4h | — |

**要点**:
- フルブレンド（5h）の律速は「各アームに埋まった CPU PF」（CB の 2 本 ≈ 100 分 + CNN の likpf ≈ 60 分）。
- **PF アームだけ GPU 化（exp230）で 5h → 3h** を達成。スコアは不変（variant で符号割れ = draw ノイズ）。
- ⚠ **CB アームの PF 特徴は GPU 化しない**（exp231: public +0.185 損）。時間逼迫時の保険に留める。

---

## 付録: 参照実験

| exp | 内容 |
|---|---|
| exp226 | HMM を制約付き追加、public LB 6.897（当時 team 最良） |
| exp234 | 幾何アーム統合（A: CB 特徴 / B: 独立アーム）、private 本命 CV 7.1774 |
| exp236 | public LB 特化、実測 6.775（team 最良 public） |
| exp160 | PF の numba_grid CPU 高速化（base） |
| exp180 | PF の GPU（numba.cuda fused kernel）化、773 井 4 分 = 37.6x |
| exp181 | GPU PF の提出・seed sweep（LB 9.018 実測） |
| exp230 | フルブレンドの PF アーム GPU 化（5h → 3h、スコア不変） |
| exp219 / exp218 / exp176 / exp207 / exp224 / exp233 | 各アーム本体 |
