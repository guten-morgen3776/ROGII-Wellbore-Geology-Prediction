# exp274 — GRNoise 転移拡張を WARP(exp207 純GR WARP)へ移植(raw + EMA 同時)

## 施策(ユーザ依頼)

CNN-SDF アーム(wody_wody, [[exp264]])の CV を 10.29→8.0 に押し下げた主レバー **GRNoise 転移拡張**
(他井の GR 残差を移植して合成井を作る純データ拡張)を、**exp207 の純GR WARP(6段, 収束土台)** に移植して A/B する。
raw WARP は損失が不安定([[warp-training-is-chaotic]] / [[warp-ab-variance-floor]])なので、**EMA 版も同時に**測る
(exp207 と同じ dual-checkpoint: raw-best と EMA-best の両 honest OOF を出力)。

- **A/B 相手(拡張なし)= exp207**: raw **11.3089** / EMA **11.4567**(honest OOF, 100ep 収束)。
- **土台の同一性**: exp274 は exp204/exp207 と**同一枠組み**(純GR15ch + typewell cross-attn + dTVT cumsum 積分 +
  同一 recovered_fold + MPS, 6段 WARP_U2Net)。唯一の違いは学習 DataLoader を `WARPDataset → WARPAugDataset` に
  差し替えた点のみ。検証/OOF は**本物特徴のみ**(拡張なし)。

## GRNoise の移植ロジック(CNN-SDF `GRNoiseAugDataset` の忠実移植)

各訓練井 A の **未来(=eval)区間**の GR を
```
h_gr合成(A) = gr_sim(自井A) + gr_noise(他井C)          （履歴は本物のまま = future_only）
  gr_sim(A)   = typewell GR を A の TVT 経路で内挿した「理想 GR」
  gr_noise(C) = savgol(gr_obs(C), win=5, poly=2) − gr_sim(C)   を TVT 軸ソートし A の TVT グリッドへ内挿
```
に差し替えた合成井を **N_SYNTH=4 本**追加(1 epoch = 5倍データ)。donor は既定 `random`(a 以外一様、
`knn`=eval 重心 XY 近傍 K 井 オプションあり)。**幾何と typewell は自井のまま、GR 残差だけ他井から借りる残差転移**
= [[synthetic-data-nogo-both-uses]](ゼロ生成)とは別物。

### WARP 特有の実装ポイント

WARP の特徴は 15ch = **[0:7] GR 由来**(hgr / gr_d1 / gr_d2 / gr_env(roll21max) / gr_sm5 / gr_sm15 /
gr_lstd(roll15std))＋ **[7:15] 幾何**(z_rel / dzdmd / dxdmd / dydmd / md_since / frac / dxy / azimuth)。
GR 系 7ch は「**全井 GR 系列の rolling/diff → eval 区間スライス**」で作られるので、拡張は:

1. 全井 GR 系列 `gr_full` の**未来区間だけ** `gr_sim(A)+noise(C)` に差し替え(履歴は本物)
2. **同一手順**で GR 系 7ch を再計算(`recompute_gr7`)→ 幾何 8ch はキャッシュ値そのまま
3. 履歴境界の rolling 窓は「本物履歴 + 合成未来」が混ざる = CNN-SDF の future_only と同じ

**prebin 高解像度経路は不要**: CNN-SDF は「学習 GR 相関エンコーダ」に生波形を届けるため `h_gr_prebin` も
作り直すが、WARP にはその消費者が無いので省略(WARP の GR は cross-attn ruler + 直接特徴のみ)。

## ★機構の実測所見(donor 種で意味が変わる)— `grnoise_mechanism.png`

TVT は**絶対地質深度(~11000-12000ft、フィールドで大きく異なる)**。転移は絶対TVT整合(CNN-SDF と同一、
[dataset.py:1191](../../wody_wody/ROGII/src/dataset.py) の `h_seg_tvt`=生TVT。センタリング無し)なので:

- **random donor(既定=CNN-SDF)**: A の eval TVT 窓が donor C の TVT レンジ内にある割合の**中央値=0%**
  (別フィールド)→ np.interp が端点 clamp → **転移ノイズ std 中央値=0.00、67.9%が「ほぼ定数オフセット」**。
  → WARP から見た random-GRNoise は実質 **「未来 GR の per-well レベルを定数ジッタする拡張」**。
- **KNN donor(同フィールド=共通データム [[exp112-typewell-group-is-compact-field]])**: TVT が重なる →
  転移ノイズ std 中央値 **7.67**(自井構造 10.5 に近い)、定数化は 28% のみ → **構造ノイズの移植**。

★これは**バグでなく CNN-SDF と同一の忠実な挙動**(原典も絶対TVT・random 既定)。ただし WARP への効き方は
donor 種で変わりうる: random=レベル不変性の正則化(WARP 残差は 66% が per-well レベルオフセット
[[exp228-raw-warp-error-is-level-offset]] なので、それを潰す方向にも育てる方向にも作用しうる) /
KNN=波形マッチの正則化。**両方 A/B する価値がある**(`--donor random` と `--donor knn`)。

**★さらに: random-donor は GR テクスチャも潰す**(井内 std 比の実測、拡張ch/実ch)。転移ノイズが平滑
(TVT縮退で lateral ほぼ一定)なので、合成未来 GR は「レベルは動くが階差が消える」:

| ch | hgr | gr_sm5 | gr_sm15 | gr_env | **gr_d1** | **gr_d2** | **gr_lstd** |
|---|---|---|---|---|---|---|---|
| aug_std/real_std | 90% | 94% | 96% | 93% | **12.7%** | **8.0%** | **62%** |

→ **平滑・レベル系(hgr/sm)は保持、微分・テクスチャ系(d1/d2/lstd)は崩壊**。つまり random-GRNoise が
WARP に見せるのは「未来GRのレベルを揺らし、階差テクスチャを平坦化した合成井」。効くかは WARP が
gr_d1/d2 系にどれだけ依存するか次第(WARP は dzdmd 積分器 + GR 補正 [[exp239-warp-is-dzdmd-integrator]])。
テクスチャを保ちたいなら `--donor knn`(上表の崩壊が起きない)。**この特徴づけは敵対レビューが指摘 → ローカル実測で確認**(非バグ・忠実挙動)。

## ★正当性ゲート(実装検証済)

- **GR7 bit 一致**: `recompute_gr7(本物 gr_full)` が exp204 `features[:, :7]` と **max|Δ|=0.000e+00**(全773井)。
  → 「GR 無置換 = 本物」を保証。拡張は未来 GR を差し替えて同じ関数に通すだけ、と確定。
- **flat=15.9099**(集計健全性✓)、TVT-NaN fallback = 0点(全訓練井 TVT 完備)。
- **拡張 GR は実 GR と同分布**: real hgr mean 86.7 / [22.4, 294.0] → aug hgr mean 87.4 / [19.3, 262.9]、
  [0,300] API 外は **0.05%** のみ(= 生成物が物理的に妥当、分布ズレ小)。
- **real 経路は完全一致**: 本物 idx(0..N-1)は base 正規化特徴と max|Δ|=0.0(拡張は合成 idx のみ)。
- **リーク無し**: donor は**訓練 fold の井のみ**(WARPAugDataset は tr から構築)、検証/OOF は拡張なし、
  gr_sim は訓練井の GT TVT を使うが**訓練限定なので正当**(CNN-SDF note ★6 と同じ)。

### 敵対的コードレビュー(4レンズ × 各finding検証, workflow)

| レンズ | 結論 |
|---|---|
| リーク監査 | **findings=0**(donor=訓練foldのみ / val・OOF非拡張 / gr_sim GT-TVT は訓練限定で正当 / norm非リーク) |
| CNN-SDF 忠実性 | **移植は忠実。5 recipe点すべて一致**(savgol 5/poly2 / TVT整合interp+端clamp / future_only境界mixing / N_SYNTH4・donor random / prebin省略は正当=WARPに消費者無し) |
| GR再計算 数値正当性 | recompute_gr7 の bit一致(0.0)を裏取り。ev_start positional・off-by-one無し・float32/64 casting健全 |
| 再現性/学習配線 | **RNG/EMA dual-ckpt/multi-seed/index math すべてPASS、correctness bug 無し** |

全 finding は検証フェーズで **real=false(非バグ)** と棄却。残った指摘は cosmetic nit のみ:
①n_synth コピー間の donor 重複を非強制(i.i.d.抽選, 衝突<1%=無視可, むしろ多様性↑) ②自己衝突fallback `(c+1)%N` の微小偏り(1/N) ③**per-getitem の pandas rolling が num_workers=0 で MPS とCPU直列**(スループット注意, ただし smoke 実測で MPS forward/backward 支配・aug再計算<1%オーバーヘッド=非ボトルネック)。いずれも採否・正当性に影響なし。

## 実行手順

```bash
cd EXP/exp274
../exp008/.venv/bin/python build_aug_cache.py                       # gr_features_aug_cache.pkl 生成(検証込)
# A/B 本番(100ep 収束土台, multi-seed で分散フロア越え)
../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --n-synth 4 --donor random --seed 0
../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --n-synth 4 --donor random --seed 1
../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --n-synth 4 --donor random --seed 2
```
出力: `res_ns4_random_s{seed}.json`(raw/ema の CV・PF corr・PF×arm blend)、`oof_{raw,ema}_ns4_random_s{seed}.npz`、
`warp_{raw,ema}_fold*_ns4_random_s{seed}.pt`。

## A/B プロトコル(measure の鉄則)

- **100ep 収束土台で測る**: exp207 で 40→100ep が −1.84ft の最大レバーと判明済。40ep 土台の Δ は
  undertraining ノイズに埋もれる([[exp207-ema-nonlever-and-undertraining]])。
- **★multi-seed 必須**: WARP は fold 間 sd≈1.57 の分散フロア([[warp-ab-variance-floor]])。単発 seed の
  CV 差は信用せず、seed 0/1/2 の平均で判定([[multiseed-transfers-to-lb-architecture-noise-does-not]])。
- **判定軸は「脱相関を保ったまま standalone が下がるか」**([[blend-gains-come-from-decorrelation-not-arm-polish]]):
  standalone CV だけでなく **PF corr(現状 raw 0.378)** と **PF×arm blend Δ(現状 raw −1.60)** を併記。
  拡張がアームを強くしても脱相関が消えれば blend 利得は転移しない。

## ★結果(seed0, 100ep, ns4 random。ユーザ方針で単一seed=`ab_seed0.png`)

| variant | standalone OOF | PF corr | PF×arm blend Δ | vs exp207 |
|---|---|---|---|---|
| exp207 raw (拡張なし, 基準) | 11.3089 | 0.378 | −1.60 (9.13) | — |
| exp207 EMA (拡張なし, 基準) | 11.4567 | 0.402 | −1.45 (9.27) | — |
| **exp274 raw ns4 random s0** | **11.2913** | 0.387 | **−1.581** (9.144) | **Δ−0.018** |
| **exp274 EMA ns4 random s0** | **11.4408** | 0.389 | **−1.501** (9.224) | **Δ−0.016** |

**ペアブートストラップ(B=5000, well-resample)**:
- raw: Δ=**−0.0176ft**, 95%CI[**−0.50, +0.45**], P(exp274<exp207)=**0.520**
- ema: Δ=**−0.0159ft**, 95%CI[**−0.53, +0.48**], P=**0.521**

集計健全性 flat=15.9099 ✓ / 4.9h(17518s)/ seed0 のみ(multi-seed はユーザ方針で未実施)。

**per-fold best-val**(参考, pooled でない): fold0 ΔEMA+0.28/ΔRAW+0.58 · fold1 **−1.31/−0.90** · fold2 +0.23/+0.01 · fold3 **−0.93/−0.89** · fold4 +0.99/+0.75。
→ **難fold(1,3=flat 17.6/18.4)を底上げ ⇔ 良fold(0,4)を悪化**、pool で相殺。

## ★結論(seed0)

**GRNoise 転移拡張は WARP では wash**(standalone Δ≈−0.017ft, 95%CI が ±0.5ft で 0 を大きく跨ぐ, P≈0.52)。
CNN-SDF の −2.3ft は **WARP に転移しない**(seed0 実測)。

- **機序**: random-donor GRNoise は TVT絶対深度の非overlapで(a)per-well レベル定数オフセット化 (b)GR微分テクスチャ崩壊
  (gr_d1→12.7%/gr_d2→8.0%)。WARP は dzdmd 積分器+GR補正([[exp239-warp-is-dzdmd-integrator]])で GR-texture 依存が
  CNN-SDF(SDF画像=GR照合が主役)ほど高くないため、この拡張の効きが薄い。per-fold で難fold底上げ⇔良fold悪化と
  出るのは「レベル不変正則化」が難fold(井別level支配 [[exp228-raw-warp-error-is-level-offset]])にだけ効いた痕跡だが、
  pool では相殺=**情報律速側([[exp241-warp-is-info-limited-not-capacity]])を動かせていない**。
- **blend 価値も不変**: PF×arm blend Δ raw −1.58(exp207 −1.60)/ ema −1.50(−1.45)、PF corr 0.387/0.389(0.378/0.402)。
  = アームを強くも脱相関も動かさない([[blend-gains-come-from-decorrelation-not-arm-polish]] の判定軸で不採用)。
- **採否**: **不採用**(seed0 で standalone・blend とも wash)。確定には multi-seed(fold間 sd≈1.57 [[warp-ab-variance-floor]])が
  必要だが、Δ の点推定が ±0.02 で CI が ±0.5 に広がる以上、multi-seed で有意な改善が出る見込みは薄い。
- **もし追試するなら** `--donor knn`(構造ノイズ移植=texture 崩壊しない, README 上表)。random で texture が消える
  のが効かない主因なら、knn は違う結果を出しうる。ただし本命は薄い。

## ファイル

- `aug_dataset.py` … `recompute_gr7` / `build_aug_features` / `WARPAugDataset`(GRNoise 拡張本体)
- `build_aug_cache.py` … exp204 キャッシュに拡張フィールド付与 + GR7 bit 一致検証 → `gr_features_aug_cache.pkl`
- `train_aug.py` … exp207 EMA 枠組み + WARPAugDataset(raw + EMA 同時 OOF)
- `res_*.json` / `oof_*.npz` / `warp_*_fold*.pt` … 学習成果物
