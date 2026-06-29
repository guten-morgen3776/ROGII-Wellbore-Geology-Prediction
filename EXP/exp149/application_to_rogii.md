# PluRaListic論文（KDE学習PF + ランディング比較）の本コンペ適用考察

対象論文整理: [pf_summary.md](pf_summary.md)（Muhammad et al. 2025, SPE Journal）
本書: 論文の**2つの新規性**を熟読し、ROGII Wellbore Geology Prediction への**適用方法**を設計する。

---

## 0. 結論（先に要点）

論文の新規性は次の2点。**どちらも、これまでの本コンペPF研究が突き当たった壁を“正面から狙う”位置にある**ので、
ボツ前提で扱わず、きちんと実装して honest 773 CV で測る価値がある。

1. **KDE学習による提案分布（model dynamics）** … 地層角度変化を `δ(0)×98.4% + KDE×1.6%` の混合で
   データから学習し、PF の遷移分布に使う。
   → 我々のPFの最大の故障 [[exp097]]「**wide prior / over-movement（persistence事前の構造的欠如）**」を
   **直接修正する道具**。現行PFの motion は mean-reversion の無い momentum random walk（[exp011/predict_min.py:116-120](../exp011/predict_min.py)）で、
   dip誤差が累積発散する。98.4%が `δ(0)`＝“動かない”の混合は、まさに **データ較正された persistence 事前**。

2. **ランディング有無による精度比較** … 貯留層の外から入る（landing あり）と GR の曖昧性が下がり MAE≤2 が
   60%→90% に改善し、seed 変動も縮む。
   → 我々の **pre-PS known 区間＝landing**。[[exp104-uk-failure-master-axis]]/[[exp105-good-vs-bad-well-discriminator]]
   「誤差はPSで≈0・PS距離で成長」、[[exp127-beam-keep-easy-select-is-bottleneck]]「発散の leak-free 予測は LOO-AUC0.39 で不可」。
   論文は「**landing-anchor の質が発散/精度を決める**」と言っており、これは exp127 が試した
   “PF内尤度シグナル”とは**別軸の leak-free 特徴候補**（landing 幾何）を示唆する。**新しい**。

**期待値の置き方（正直に）**: standalone PF の天井は GR registration で ~12.8ft（[[gr-registration-standalone-ceiling]]）で、
これ単体が SOTA blend 8.26 / LB 8.64 を塗り替えるものではない。価値の置き所は
(a) **divergence の diffuse な低減**（転移しうる, [[exp135-simple-pf-per-well-distribution]]） /
(b) **likpf系の特徴強化**（[[exp143-likpf-is-the-strong-feature]] は HGB を −0.88ft, 差の79%回収） /
(c) **PF confidence の較正と landing-anchor 特徴**。
SOTA を動かすかは §5 の go/no-go で測る。

---

## 1. 論文PFと我々のPFの対応

| 論文の要素 | 論文の中身 | 本コンペでの対応 | 既存実装 |
|---|---|---|---|
| 状態 $s$ | 深度ごとの境界位置 $b_z$ | TVT（地層追従の縦位置）。実装は `pos = TVT + Z` を粒子で持つ | [exp011/predict_min.py:96-98](../exp011/predict_min.py) |
| 観測 $o$ | ガンマ線 $g_z$ | 水平GR `gr_v[i]` | 同上 |
| 観測オペレータ $f$ | オフセット井から作る $g=f(b)$ | typewell の `GR(TVT)`、または **自ビルド×型井 距離合体参照**（[[exp131-typewell-calibration-from-prePS-no-go]]②/[[exp132-pf-combined-reference-thin-tail]]） | [exp131/dual_ref.py](../exp131/dual_ref.py) |
| **提案分布 $f_{s_t\|s_{t-1}}$** | **KDEで学習（新規性①）** | **本書の主眼。Δrate（dip変化）＋ fault jump をデータから学習** | 現行は手書き momentum RW |
| 尤度 $f_{o_t\|s_t}$ | ガウス $\mathcal N(\mu,\sigma)$ | `lk = exp(-0.5·((gr−eg)/gs)²)` | [exp011/predict_min.py:122-130](../exp011/predict_min.py) |
| 縮退対策 | リサンプリング | 同（RESAMP=0.5 で実装済） | 同上 |
| 初期分布 | 一様（無情報） | last 30 known点から `pos≈ls`, `rate≈ir`（local dip）で初期化 | [exp011/predict_min.py:96-98](../exp011/predict_min.py) |
| 出力 | 上位5粒子＋重み→RL | 重み付き粒子平均 → TVT予測（128-seed lik-ens, scale=5） | [exp011/predict_min.py:141,156-162](../exp011/predict_min.py) |
| 指標 | MAE（接触率） | **pooled RMSE**（eval zone 全点プール） | [exp135/run_pf_dist.py](../exp135/run_pf_dist.py), sanity persist=15.9099 |

**重要な差**: 論文の出力は RL への上位5粒子（geosteering 意思決定）だが、我々の出力は **TVT の点予測の RMSE**。
よって「上位5粒子→RL」部分は不要で、**KDE提案分布と landing 知見だけを移植**する。

---

## 2. 新規性①：KDE学習提案分布の適用

### 2.1 なぜ筋が良いか（exp097 への直撃）

現行 motion（[exp011/predict_min.py:116-120](../exp011/predict_min.py)）:

```python
rate = MOM * rate + VN * rng.standard_normal(N)   # MOM=0.998, VN=0.002
pos  = pos + rate * dm_step + PN * rng.standard_normal(N)  # PN=0.005
```

これは dip rate に対する **momentum random walk**で、平坦（persistence）への mean-reversion が無い。
[[exp097]] は「発散＝**wide prior による過剰移動**、GR多義性ではない（dip誤差 ρ=+0.672 ≫ GR感度 ρ=+0.0195 null）」と特定済み。
論文の混合提案 `P(Δθ) = 0.984·δ(0) + 0.016·KDE(Δθ)` は、**98.4%の確率で角度を変えない＝データ較正された persistence 事前**であり、
exp097 の故障の構造そのものを置き換える。これが本論文を試す**第一の動機**。

### 2.2 データ源：外部GWCは不要、train 773井で自前学習

論文は外部 GWC の 8,989 解釈ファイルから Δθ を学習するが、**我々は train 773井の真 TVT を全区間で持つ**。
よって **train内で leak-free に**経験分布を作れる（CV では学習fold外のwellだけで KDE を作れば厳密にクリーン）。
本コンペ特有の構造（断層ステップ [[data-tvt-contains-fault-steps]]：275箇所/188井=24%, 66%がeval zone, median |throw|=2.32ft）が
そのまま重テールに反映されるのが利点。

### 2.3 学習する量（我々のデータに合わせた精緻化）

論文は faults も角度変化KDEの裾に**畳み込む**が、本コンペの断層は [[exp122-dgr-step-valley-non-unique]]/[[data-tvt-contains-fault-steps]]
の通り **6地層トップが一斉変位する剛体ステップ（pos のレベルジャンプ）**であり、滑らかな dip kink とは別物。
そこで**2つの分布**を別に学習する（論文の単一KDEより我々のデータに適合）:

- **(a) Δrate（dip変化, 滑らか）**: `rate_z = smooth(ΔTVT/ΔMD)`, `Δrate_z = rate_{z+1}−rate_z` を全train井でプール
  → 混合 `δ(≈0)·p0 + (1−p0)·KDE(Δrate)`, bandwidth = Scott/2（論文準拠）。
  現行の `rate = MOM*rate + VN*noise` の増分を、この学習増分のサンプリングで置換。
- **(b) fault jump（pos の剛体ステップ）**: per-step で確率 `λ`（≈ eval点あたり断層率, exp122から推定）で
  `Δpos ~ KDE(throw)`（median 2.32ft, 重テール 7井 ≥10ft）を加算。
  → これがあると、現行PFが苦手な eval zone 内断層（66%）に**確率的に追従**できる。

> 注: 論文の地質制約（厚さ15ft一定 / 断層≤2 / 最大傾斜10° / 変位≤20ft）は GWC ルール由来で、
> 本コンペには**そのまま適用しない**。代わりに上記 (a)(b) を train 773井の実分布から学習＝コンペ固有の制約が自然に入る。

### 2.4 実装（差し替え箇所は1箇所）

honest 773 CV ハーネス [exp135/run_pf_dist.py](../exp135/run_pf_dist.py) の motion step
（exp011 と同一の `rate = MOM*rate + VN*...` 部）を、`sample_delta_rate()` ＋ `sample_fault_jump()` に差し替えるだけ。
PF本体・尤度・readout・集計は据え置き（[[exp125-pf-cloud-concentration-asymmetric-confidence]] で `pf_core` は bit-exact 検証済なので、
差分は提案分布のみに局所化できる）。sanity は `persist pooled = 15.9099` の一致で集計健全性を確認。

---

## 3. 新規性②：ランディング有無の適用

### 3.1 マッピング：pre-PS known区間 = landing

論文の「landing」= 貯留層の外から入る区間で、地層を縦断するため GR 署名が明瞭になり PF が境界を正確に掴める。
本コンペでは **各井の pre-PS known 区間（ビルド/カーブで地層を縦断）が landing に相当**する。
ここで TVT_input が既知＝**強いアンカー**。実際 [[exp104-uk-failure-master-axis]]「誤差はPSで≈0・PS距離で成長」、
[[exp130-own-build-vs-typewell-gr-reference]]「自ビルドGRは近ヒールで型井に勝つ」は、この landing-anchor 効果の別表現。

論文と我々の違い: **本コンペは全井が“landing 済み”でPSに到達**している。よって with/without の二値でなく、
**landing-anchor の質の連続量**として効くはず:
- 既知区間が貯留層トップを**明瞭に縦断**しているか（GRコントラスト/縦断レンジ）
- **PSが landing からどれだけ離れているか**（exp104 の PS距離）
- 既知区間の **GR残差 std `gs`**（小さいほど型井整合が良い）

### 3.2 2つの使い道

**(A) landing-anchor を leak-free 発散予測特徴に**
[[exp127-beam-keep-easy-select-is-bottleneck]] は「どの井が発散するかは PF内尤度では予測できない（LOO-AUC 0.39≈乱択）」と結論した。
だが論文は **landing 幾何**が精度/変動を決めると言う。これは exp127 が試していない**別軸**。
具体特徴: 既知区間の縦断TVTレンジ, トップ横断回数, 既知区間GRの分散/型井整合 `gs`, ヒール→PS距離, ビルド傾斜。
→ これらが per-well 発散（exp135 の `pf_sse/persist_sse`）を leak-free に予測できれば、
[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] の **発散検知→persistence 縮約ゲート**が初めて成立する余地。
（exp124 で gate は thin-tail 非転移の前科があるので、diffuse か否かの判定は §5 で厳格に。）

**(B) landing で PF初期prior をタイトに初期化**
現行は last 30点だけで `pos≈ls, rate≈ir` を作る（[exp011/predict_min.py:96-98](../exp011/predict_min.py)）。
landing 区間（縦断でトップ位置が明瞭な部分）を使って **初期 pos の分散を狭く・rate を高信頼に**初期化すれば、
論文の「landing で seed 変動が縮む」が再現できる可能性。wide prior 発散（exp097）の**初期条件側の抑制**。

---

## 4. 統合アーキテクチャ（KDE提案分布 ⊕ landing-aware初期化）

```
train 773井 真TVT
   ├─ (a) Δrate 経験分布 → 混合KDE  ┐
   └─ (b) fault throw 経験分布 → KDE ┘  …… leak-free(fold外井のみで学習)
                                     │
        landing-anchor 計測（縦断レンジ/PS距離/gs）
                                     │
        ┌──────────── PF実行ループ（exp011/exp135据え置き）────────────┐
        │ 予測:  rate += sample_Δrate();  pos += rate·dm + sample_fault │
        │ 初期:  landing からタイトに pos/rate を初期化 (新規性②B)       │
        │ 更新:  GR尤度（型井 or 自ビルド合体参照 exp131②）            │
        │ 再標本: RESAMP=0.5                                            │
        └──────────────────────────────────────────────────────────────┘
                                     │
            128-seed lik-ens 重み付き平均 → TVT予測（standalone arm）
                                     │
   ＋ landing-anchor 特徴（新規性②A）→ HGB/U2Net への補助特徴 or confidence gate
```

---

## 5. 実験設計と go/no-go（thin-tail を事前に弾く）

| Step | 内容 | 判定 |
|---|---|---|
| S1 | train 773で Δrate / fault throw 分布抽出→混合KDE構築。分布の形（p0≈0.98? 裾にfault?）を `.png` 化 | KDE が persistence+重テールを再現しているか目視 |
| S2 | [exp135/run_pf_dist.py](../exp135/run_pf_dist.py) の motion を差替え honest 773 CV。**sanity persist=15.9099 一致**必須 | pooled RMSE vs 現行PF 11.08 |
| S3 | **between/within 分解**（[[exp143-likpf-is-the-strong-feature]]/[[exp148-mtp-multimodal-paper-no-go-measured]] と同手法）＋**diffuse判定** | ★ここが本丸 |
| S4 | standalone改善 or 直交arm化（[[exp099-pf-gr-correction-to-ml-no-standalone-gain]]: pf_ens 3本目凸armで 8.258→8.202） | blend honest 値 |
| S5 | landing-anchor 特徴の leak-free 発散予測力（LOO-AUC）／likpf系特徴としての −ft | exp127(0.39)を超えるか |

**diffuse判定（転移可否の事前ふるい, S3）** — [[exp135-simple-pf-per-well-distribution]]/[[exp124-blend-search-joint-hgb-gate]] の教訓:
- **median井の改善が負**で、**worst5%除外でも利得が残る** → diffuse → LB転移見込みあり → 提出して LB を読む。
- 利得が**発散16井に集中**（worst5%除外で消える） → thin-tail → [[exp132-pf-combined-reference-thin-tail]]/[[exp133-ramp-on-selector-pf]]
  と同じ非転移パターン → **提出せず**、特徴(S5)/confidence用途に転用。

---

## 6. 正直なリスクと、それでも測る理由

**リスク（事実として置く, ゲートにはしない）**
- 支配誤差は **between-well の per-well レベルオフセット**で GR から irreducible
  （[[exp141-u2net-beats-hgb-real-not-cv-artifact]]）。within は likpf 後すでに飽和（6.16=6.16, [[exp143-likpf-is-the-strong-feature]]）。
  KDE提案は主に dip/within・divergence を触るので、between を直接は下げない。
- 誤差は滑らかで多峰でない（[[exp148-mtp-multimodal-paper-no-go-measured]]）。fault jump 項は eval zone 断層に効きうるが、
  exp148 は「断層を完全解像しても ≈0ft（ステップ誤差は下流の DC オフセット）」とも測っている → fault項の利得は限定的かも。

**それでも測る理由（exp097 との整合）**
- これまでの PF motion は**手書きで over-movement する設計**だった。本論文は唯一、その提案分布を
  **データ較正された persistence 重視分布に置換**する明確な処方。exp097 の診断（wide prior）に対する**初の構造的修正**。
- もし divergence 低減が **diffuse**（多数井を穏やかに縮約）に出れば、それは [[exp135-simple-pf-per-well-distribution]] が
  「転移するレバー」と名指しした性質そのもの。thin-tail なら S3 で弾けるので、**測ってから判断**できる。
- landing-anchor 特徴（②A）は exp127 が試していない leak-free 軸で、**外れても安い**（特徴計算のみ）。

→ **次アクション**: S1（KDE分布の抽出と可視化）から着手。重い 773 honest CV は [exp008 venv](../exp008/) で多コア並列、
PF系で ~70-80分（[[exp135-simple-pf-per-well-distribution]] 実績）。標準鉄則どおり**採否は773フル値**で（[[exp012]] の楽観化罠）。
