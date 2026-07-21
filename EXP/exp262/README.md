# exp262: yiyu ModelB パイプラインの HMM/WARP 構造的対称化【設計計画書】

**状態: 計画段階（未実行）**
**作成: 2026-07-20**

---

## 0. 一行要約

チームメイト(yiyu)の ModelB パイプラインを読解した結果、**HMM が構造的に冷遇されている非対称**を発見した。これを是正する = HMM を WARP と対等の地位に上げる**構造変更**を設計する。

### ★スコープ限定（2026-07-20 ユーザ指示）

**exp249 の重み配分(0.60/0.20/0.20)の調整は本 exp では行わない。**「比率をいじるのは本質ではない」ため（後でやる可能性はあるので §9 に後回し事項として記載）。

したがって §3 の favorability 法則は、**重み調整の根拠としてではなく**、「**HMM の構造的露出を増やすことが public-favorable な賭けであり、[exp248](../exp248/README.md)/[exp250](../exp250/README.md) 的なリスクではない**」ことの根拠として使う。本 exp の中心は §2（構造的非対称）である。

---

## 1. 背景 — 対象パイプライン

対象は [yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py](../../yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py)（1240行, keep24 P01 カーネル, Public LB **6.012** = yiyu パッケージ内で最良の実測値）。

```
exp249 = 0.60·full249 + 0.20·WARP + 0.20·HMM
   │
   ├─① 候補経路を大量生成（live_v2_candidate_generator, 決定論的テンプレート摂動 150-200本）
   ├─② gapクラスタ化 → selector(ET+LGB) で tab_score
   ├─③ vp_score = tab_score + 0.05·member_score の上位24本（KEEP）
   ├─④ segmented posterior（64行セグメント × 型井Geology で FB）
   └─⑤ apply_ramped_move(base=exp249, α=0.64, clip=±12) → sg_prop_d
         ↓
   ⑥ 特徴化: sg_* 18列 + memb_* 29列
         ↓
   ⑦ **生 WARP** アンカーで①〜⑥をもう一周 → warp_sg_* 22列、+ cross 11列
         ↓  （249 + 18 + 29 + 22 + 11 = 329特徴）
   ⑧ ModelB-v3（LGB 5fold）→ drift 予測
         ↓
   ⑨ PairGate: **WARP35** を土台に ModelB-v3 を採用するか井ごとに判定
         ↓
   tvt = last_tvt + drift
```

補足（読解時に確定した事実）:
- ⑦のアンカーは **生 WARP**（`warp_base_d`）。⑨の WARP35 (=0.65·full249+0.35·WARP) とは別物。
- 特徴の大半は「予測値」ではなく **move（原点からのズレ）/ disagree（候補間ばらつき）/ minus（他アームとの差）**。
- PairGate は `margin=0, gap=0, req_wins=1` = **閾値が何も効いておらず素点の argmin**。実測で発火402井 = 素点勝者402井、閾値却下 **0**。
- Scheme2（別カーネル）は5候補 + `margin=0.75` で、素点勝者631井のうち **453井を却下**（発火178/773 = 23.0%）。

---

## 2. 発見した非対称 A — HMM の露出が構造的に薄い

full249 の249特徴を検索した結果、**HMM 系の列は0個**。一方 PF/beam/sc_ens/ext は多数内蔵（`pf_ancc_d`, `pf_z_d`, `beam_mean_d`, `beam_std_d`, `sc_ens_d`, `ext_50/200/all` …）。

| アーム | パイプライン内の露出箇所 |
|---|---|
| **WARP** | exp249 の 0.20 ＋ ⑦の独立 sg pass ＋ `warp_sg_*` 22列 ＋ cross 11列 ＋ ⑨の WARP35 |
| **PF/beam/sc** | full249 の249列に多数内蔵 ＋ 各種 `*_minus_pf_ancc` 等 |
| **HMM** | **exp249 の 0.20 のみ** |

### 根拠: HMM ≡ WARP は測定で成立する

773井 OOF を実測（[exp223/cv773_hmm.npz](../exp223/cv773_hmm.npz), [exp207/oof_raw.npz](../exp207/oof_raw.npz), [exp242 full249](../exp242/artifacts/full/oof_full249.npz)。行数3,783,989・well順・target の一致を確認済）:

```
単体 RMSE                    誤差相関（点ごと）
HMM      11.0444                     HMM    WARP  full249      PF
WARP     11.3089             HMM   1.0000  0.2586   0.4938  0.5789
full249   7.8770             WARP  0.2586  1.0000   0.5047  0.3778
PF       10.7248             f249  0.4938  0.5047   1.0000  0.7358
                             PF    0.5789  0.3778   0.7358  1.0000
```

- **単体精度**: HMM が WARP より 0.26 良い（同水準）
- **full249 との誤差相関**: 0.494 vs 0.505 = ほぼ同一
- **HMM × WARP**: **0.259** — 両者が full249 と持つ相関(0.50)より低い。分散低減がほぼ加法的に効く理想形
- PF は full249 と 0.736 = 冗長（full249 が PF を内蔵しているため）

→ **HMM と WARP を非対称に扱う根拠は存在しない。**

### 付随: WARP35 の擁護は成立しない

yiyu OOF の warp 混合率スイープ（warp20 7.446 / warp35 **7.363** / warp50 7.494）には曲率があり「35%はチューニング済み」に見えるが、これは **HMM を除外した族の中での最適点**にすぎない。族の外の exp249 が 7.238 で普通に上回る。制約付き最適 ≠ 大域最適。

---

## 3. 補強材料 — favorability 法則（露出増が public-favorable であることの根拠）

> **本章の役割**: 重み配分を変える根拠ではない（§0 のスコープ限定）。**§2 の構造変更＝HMM の露出を増やすことが、public gap を悪化させるどころか改善する方向の賭けである**ことを示すために置く。

全アームの CV→LB gap を並べると、**近傍依存度という単一軸**で符号が決まる（[exp175](../exp175/README.md) 軸2 / [exp185](../exp185/README.md) の実証と整合）:

| アーム | 性格 | honest CV | Public LB | gap |
|---|---|---:|---:|---:|
| HMM (exp224) | 井内トラッカー | 11.050 | 8.604 | **−2.44** |
| WARP (exp207 raw) | 井内トラッカー | 11.309 | 9.422 | **−1.89** |
| PF (exp201系) | 井内トラッカー | ~10.7 | 8.604 | ~**−1.9** |
| full249 | GBDT（混合） | 7.877 | ~7.09 | **−0.78** |
| exp195 (K16 kNN) | 近傍参照 | 9.777 | 10.793 | **+1.01** |
| UK (exp021) | 近傍参照 | 10.864 | 12.197 | **+1.33** |
| UK+κ (exp197) | 近傍参照 | 9.409 | 11.367 | **+1.96** |

**井内で完結するトラッカーほど public で得をし、近傍参照に寄るほど損をする。**
（機序は [cv_lb_scores.md:87](../../docs/cv_lb_scores.md) に記録済 = 「HMM は最も純粋な坑井内トラッカー=近傍密度非依存ゆえ」）

### ★ [exp250](../exp250/README.md) の教訓の符号付き適用

「露出量が gap を決める」は符号ごと適用すべき法則である:

```
UK の露出↑ → gap 悪化（実測 +0.39）
UK の露出↓ → gap 改善（実測 −1.05）
HMM/WARP の露出↑ → gap 改善するはず   ← 本 exp の中心仮説
```

exp248/exp250 を「特徴露出はリスク」と読むのは誤り。リスクなのは **unfavorable なアームの露出**であって、favorable なアームの露出は逆方向の賭けになる。

---

## 4. 変更計画

> **exp249 の重みは 0.60/0.20/0.20 のまま固定する**（§0 スコープ限定）。本 exp が触るのは**構造だけ**。

### Step 1 — ⑦b: HMM アンカーの sg pass を追加【本命・本 exp の中心】

⑦ を WARP 単独から WARP + HMM の両建てにする。

```
⑦a  生 WARP アンカーで①〜⑥ → warp_sg_* 22列   （現行維持）
⑦b  生 HMM  アンカーで①〜⑥ → hmm_sg_*  22列   【追加】
⑦c  cross 拡張:
       既存11列（warp_sg × sg/memb/exp249）
     + hmm_sg × sg/memb/exp249            （WARP と対称に）
     + ★★ warp_sg − hmm_sg, |warp_sg − hmm_sg|   ← 最重要
     + hmm_d 生値, hmm_d − exp249, sg_prop − hmm_d
```

- 特徴数 329 → **約365**
- **`warp_sg − hmm_sg` が最重要**。⑦の価値は「別原点から探索した結果の不一致 = 情報不足度の測定」であり、相互相関 0.259 の2本は**最も別の原点**。現行の cross は WARP と exp249 の差しか見ておらず、exp249 は WARP を 0.20 含むため原点として近い
- ⑦a は置き換えず**両建て**。WARP も HMM も favorable かつ相互脱相関のため、片方に寄せる理由がない

**コスト**: 推論時に sg pass が2本→3本（9時間制限に対するリスクは実測要）。ModelB 再学習必須。

---

### Step 2 — `hmm_d` 生値＋差分列（Step 1 に内包可）

HMM は現在 ModelB から**まったく見えていない**（full249 の249列に HMM 系ゼロ、exp249 に溶けているのみ）。PF/beam/sc/WARP は見えている。最低限これを是正する。

Step 1 を実施するなら ⑦c に含めればよく、独立ステップとしては Step 1 を諦めた場合のフォールバック。

---

### Step 3 — ⑨ のアンカーを exp249 系に統一 ＋ 救済を別軸に

WARP35 を廃し、⑨ の土台も exp249（**現行の 0.60/0.20/0.20 のまま**）に統一する。設計として一貫し、WARP35 を残す理由は「P00 と揃える」以外に存在しない。

**ただし PairGate では単体で入れてはいけない。** yiyu の実測（keep60 matrix step8 vs step9）:

| アンカー | Pair | Scheme2 | 発火(Pair) | good_bucket | very_bad_bucket |
|---|---:|---:|---:|---:|---:|
| WARP35 + f3 | **6.408** | 7.118 | 436 | −0.818 | **−2.364** |
| exp249 + f3 | 6.507 | **7.100** | 388 | **−0.912** | −1.712 |

両ゲートで一貫して「**良い井では勝ち(good −0.09)、崩壊井では負け(very_bad +0.65)、発火が減る**」。機序は明快で、**アンカーが強くなると素点勝負でアンカー自身が勝ち、崩壊井への乗り換え=救済を取りこぼす**。

Pair は閾値ゼロの argmin なので、margin を緩めて発火を戻すことはできない（緩める = アンカーが勝った井でも強制乗り換え、でゲートの体を成さない）。したがって:

- **Scheme2 側**: margin に 453井分の余地があるため、アンカー差替 + margin 緩和で取り返せる。実測でも既に微改善(7.118→7.100)
- **Pair 側**: 救済を**アンカーの強さとは別の軸**で明示的に作る必要がある。候補は [exp221](../exp221/README.md) 型（崩壊井だけ別ルールで拾う）/ [exp168](../exp168/README.md) 型（アーム不一致で崩壊を検知, AUC0.98）

**設計上の要点**: 現行アーキテクチャは「予測精度」と「救済発生率」がアンカーの強さという**1つのノブに縛られている**。WARP35 はたまたま弱いアンカーとして後者を肩代わりしていただけ。この2つを分離するのが Step 3 の本質。

---

## 5. 安いアブレーション（Step 1 の前に実施推奨）

**⑦a（WARP sg pass）を外す。**

- 外して CV がほとんど動かない → 「別原点 sg pass」という仕組み自体が効いていない → Step 1 は不要と判定
- 大きく悪化 → Step 1 の期待値が高い

**追加するより削る方が安く効果量が測れる。** Step 1 は推論時間 +50%（sg pass 2→3本）と再学習を伴うため、先にこれで仕組みの有効性を確認する。

---

## 6. リスクと既知の罠

| リスク | 対策 |
|---|---|
| **CV と LB が逆を向きうる** | HMM/WARP は gap −1.9〜−2.4 の favorable アーム。露出増で CV 改善が小さくても LB では大きく出る可能性がある。CV だけで却下しない |
| **9時間制限**（Step 1 で sg pass 3本） | 先に現行カーネルの stage 別 elapsed を実測。`stamp()` が各段の秒数を print する設計になっている |
| **f3 の CV は quarantined** | yiyu の f3 系 CV（6.408 等）は WARP アームが ensemble-replay で非厳密 OOF。絶対値を他手法と横並び比較しない |
| **[WARP A/B の分散フロア](../exp261/README.md)** | fold間 sd 1.57 / 設定間 0.59。単発 run で 0.2 の差は測れない。Step 1 の A/B は seed 複数 or 全 fold で |
| **特徴を +36列足す副作用** | 特徴数 329→365。[exp244](../exp244/README.md)(full249 は gain 上位 K≈40-60 に刈ると改善)の通り、足すだけでなく刈る方向も併せて見る |
| ModelB-v3 の重みが手元に無い | 後述 |

---

## 7. 再現可能性 — 手元の資産

| 工程 | 資産 | 可否 |
|---|---|---|
| ①候補生成 | `live_v2_candidate_generator.py` (996行) | ✅ |
| ②selector | `sg_selector_models/et.joblib`, `sg_selector_lgb/lgb_selector.txt`, member selector LGB | ✅ |
| ④⑤⑥ | `sg_path_online_lib.py` / `member_path_online_lib.py` | ✅ |
| ⑦ WARP | [EXP/exp207/](../exp207/) `deploy_warp.py` + `warp_raw_bundle.pt` | ✅（我々のもの） |
| ⑦ HMM | [EXP/exp224/](../exp224/) CUDA 融合カーネル | ✅（我々のもの） |
| ⑧ ModelB | **v3 の fold 重み** | ❌ **無い**（v2 はあり） |
| ⑨ ゲート | [repro pack](../../yiyu_/rogii_exp1_exp2_full_local_repro_B_20260718/) | ✅✅ **773井 OOF 同梱・1e-5 で再現検証済** |
| 材料 full249 | [yiyu_/full249/models/](../../yiyu_/full249/) fold1-5 | ✅ |

**repro pack の中身（Step 0 / Step 3 の検証に直接使える）**:
- `data/oof_candidates.npz` — 773井 3,783,989行 × 9アーム（full249 / warp20 / warp35 / warp50 / raw_warp / sg_prop / modelb_v2 / upf_level / upf_sg_modelb）
- `data/lowo_candidates.npz` — 同 LOWO 版
- `data/traj_gr_all_candidates.parquet` — ゲートコスト前計算済（8候補分）
- `data/well_caches.pkl` — 773井の `md / dz / gr / last_tvt / tw_tvt / tw_gr_cal / sigma` = **任意のアンカーベクトルのコストを新規計算できる**
- `scripts/reproduce_exp1_exp2.py` — ワンコマンド、CPU 1分

**制約**:
- ModelB-v3 OOF が無いため、ローカル検証の挑戦者は modelb_v2 になる（= yiyu 未測定の新セルになり、これはこれで新情報）
- exp249 を repro pack 上で組むには、我々の exp224 HMM OOF を `targets.parquet` の行順に揃える必要がある（行数・well順は一致確認済）
- 環境: `lightgbm` / `pyarrow` は **python 3.13.0 側にのみ**存在（3.12.8 には無い）

---

## 8. 実行順序（推奨）

```
0. ⑦a 削除アブレーション            … 最も安い。仕組みの有効性判定（§5）
1. Step 1（⑦b HMM sg pass 追加）    … 本 exp の中心
2. Step 3 Scheme2 側（アンカー統一 + margin 緩和）
3. Step 3 Pair 側（救済の別軸化）
```

Step 2（`hmm_d` 生値+差分）は Step 1 に内包するため独立実行しない。Step 1 を諦めた場合のフォールバックとしてのみ残す。

---

## 9. 未解決の論点 / 後回し事項

1. **【後回し・ユーザ判断】exp249 の重み配分。** 「比率をいじるのは本質ではない」との指示で本 exp のスコープ外。ただし材料は揃っている:
   - `exp249 = 0.60·full249 + 0.20·WARP + 0.20·HMM` は、最も unfavorable な成分(full249, gap −0.78)に60%、最も favorable な2本(gap −2.44 / −1.89)に40%という配分
   - [exp249 の記録](../../docs/cv_lb_scores.md)に「重みは探索せず大雑把（**CV最適 0.66/0.15/0.19** と **推定LB最適 warp0.20-0.23** の中間で丸め）」= **LB最適の WARP 重みは CV最適より高い**ことを当時観測済で、favorability 法則と整合
   - やるなら ⑨ のアンカー値だけ差し替える形なら**再学習不要・コストゼロ**。ただし判断軸は LB（CV は悪化する見込み）
   - 実施する場合は [グリッド探索は SLSQP と突合せ](../../docs/) に従い、既知値(0.60/0.20/0.20)の再現ゲートを置くこと
2. **favorability 法則の外挿範囲が不明。** 露出をどこまで増やしても成り立つのか、どこかで折り返すのかは未検証
3. **⑦の sg pass が本当に効いているかは未確認**（§5 のアブレーション待ち）
4. **KEEP=24 vs 60 は本 exp のスコープ外**。yiyu 側で keep60 の LB が PENDING のまま確定していない

---

## 10. 参照

- 対象カーネル: [yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py](../../yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py)
- yiyu テクニカルレポート: [TECH_REPORT_KEEP60_MODELB_F.md](../../yiyu_/documentation_package_20260719_keep60_modelb_f/TECH_REPORT_KEEP60_MODELB_F.md) / [和訳](../../yiyu_/documentation_package_20260719_keep60_modelb_f/TECH_REPORT_KEEP60_MODELB_F.ja.md)
- 関連 exp: [exp249](../exp249/README.md)(3-arm blend) / [exp255](../exp255/README.md)(exp249アンカー×Scheme2) / [exp250](../exp250/README.md)(露出量とgap) / [exp185](../exp185/README.md)(UK=public-unfavorable) / [exp175](../exp175/README.md)(public 2軸) / [exp224](../exp224/README.md)(HMM) / [exp207](../exp207/README.md)(WARP) / [exp242](../exp242/README.md)(full249 移植)

---

## 11. 実装状況・実測結果（2026-07-20 完走 / 2026-07-21 留保解消）

詳細は **[FINDINGS.md](FINDINGS.md)**（実測結果）と **[IMPLEMENTATION.md](IMPLEMENTATION.md)**（実装の現物・所要時間）。
主要結果図: ![留保の解消](artifacts/final/exp262_reservations_resolved.png) / ![Step1 summary](artifacts/final/exp262_step1_summary.png)

★**本 exp は完走し、残っていた留保3件もすべて決着した。**
当初のブロッカー「`Xy.parquet` 未生成で再学習が全面ブロック」は **exp242 が既に同じものを生成済だった**ため消滅
（`build_full249_features.py` は書く必要が無かった）。sidecar 4本（full249/exp249/WARP/HMM）と ModelB 4変種を
**2プロトコル（ES版 + 固定1200版）× 773井フル = 8 run** 完走、150セルのゲート行列まで到達。

### 11.1 ★中心の答え: ⑦b HMM sg pass の効果は**本物**（standalone）

★**2プロトコルの絶対値を混ぜて読むな。**同一プロトコル内でのみ比較すること。

| 変種 | 列数 | アンカー | hmm_sg | **固定1200**（学習量完全一致） | ES版（patience 200） |
|---|---:|---|---|---:|---:|
| ablation_no_warpsg | 296 | exp249 | 無（warp_sg も無） | 8.1369 | 7.6666 |
| v2repro | 329 | full249 | 無 | 7.7896 | 7.7921 |
| v3base | 329 | exp249 | 無 | 7.6293 | 7.5922 |
| **v4** | **368** | exp249 | **有** | **7.2287** | **7.2163** |

- ★**v4 − v3base = −0.4006（固定1200）/ −0.3758（ES版）**。井単位ペア bootstrap n=10000 で
  **両プロトコルとも P=1.000・5/5 fold で改善・95%CI が 0 を除外**（[−0.592, −0.245] / [−0.585, −0.210]）。
  分解すると **level −0.383 / swing −0.176 で利得の 96% は level 側**＝井別 offset を効かせている
- ⑦a WARP sg pass の妥当な評価は **ES版の −0.0745（P=0.951、CI [−0.161, **+0.013**] が 0 を跨ぐ、fold 4/5）**＝**⑦b の 1/5**。
  ★固定1200 の −0.5076 は **ablation 側だけに掛かる +0.470 の過学習ペナルティによる交絡**なので使ってはならない（§11.3）
- v4 の gain でも **hmm_sg 族 3.40%（22列, 最上位9位）は warp_sg 族 1.70%（23列, 最上位19位）の 2.0倍**

→ **§2 の「HMM が構造的に冷遇されている」という本 exp の主張は実測で裏付けられた。**

### 11.2 ★留保1「ModelB-v2 再現ゲート失敗」→ 原因確定・**我々の実装にバグは無かった**

再現ゲート（6.41454）は未達（got 7.7921, Δ+1.378）だったが、**配線バグではない**（アンカー整合3本が `max|Δ|=0.0`、
列数・persistence 一致、ハイパラは yiyu の model dump と **15/15 項目 + per-fold seed + fold 分割行数まで bit 一致**、
差は `num_threads 96 vs 6` のみ）。

**決定的な実測**（773井フル、base を `upf_level` 7.5745 に揃え、α=0.64 / clip=12.0 も揃えた）:

| 条件 | sg_prop RMSE | Δ vs base |
|---|---:|---:|
| yiyu 公称 | 7.4536 | −0.1209 |
| **我々 `ROGII_SURFACE_PRIOR_EXCLUDE_SELF=0`（yiyu 既定＝leak）** | **7.4543** | **−0.1202** |
| 我々 `=1`（honest、現行既定） | 8.2973 | +0.7228 |

★**リーク設定を合わせると残差 0.0007 ft で yiyu を再現する。**候補生成・selector・KEEP・内側ゲート・α/clip はすべて忠実で、
差は環境変数**一点**に帰着した。leak の正体は層トップ prior に自井が混入すること（層トップ MAE: honest 14.25 ft → leak 0.33 ft）。
`EXCLUDE_SELF=1` が deploy 忠実（本番 test 井は train prior に居ない）なので**既定は変更しない**。

★**yiyu の 7.4536 / 6.41454 は採否判断に使ってはならない数字。**今後 yiyu の絶対値と我々の絶対値を並べる比較はすべて無効。

### 11.3 ★留保2「early stopping が不安定」→ **REFUTED（決定的）**

疑わしかった v3base fold2（best_iter=177）を **ES 完全無効・4000本**で走らせると
`global_best_iter=177 / premature_stop_cost=0.0`（厳密にゼロ）で、**177 は真の大域最小**だった。
さらに 4変種を `--n-estimators 1200 --early-stopping 0` で 773井フル再走（全変種で 5/5 fold が 1200 到達＝学習量完全一致）した結果、
主A/B は **−0.4006 と ES版より拡大**。**−0.376 が学習量の差である可能性は消えた。**

⚠ ただし固定1200 は**副A/B に新しい交絡を持ち込む**: ablation だけ ES best_iter が全 fold 1200 未満（295/197/424/453/100）で、
過学習ペナルティが v4 +0.012 / v3base +0.037 に対し **ablation +0.470** と非対称になる。**⑦a は ES版で読むこと。**
本線では固定 n_estimators を採らない（fold 間で必要 best_iter が 30倍開くため両立する固定値が存在しない）。

### 11.4 ★留保3「bootstrap 検定 未実施」→ **実施済**

`significance_fixed.py` で 4比較 × {rmse, level, swing} = 12セル、n=10000・seed=20260721。結果は §11.1 の通り。
★正直な限界: bootstrap は**井のサンプリング分散のみ**を測り、seed / 特徴サブサンプルの学習分散を含まないので
CI は真の不確実性の**下限**。ただし主A/B は独立な2プロトコルで再現しており、この限界は結論を脅かさない。

### 11.5 ★ただしゲート後は WASH — 利得は出力に出ない

真のゲート20セル（PairGate + Scheme2@{0.00,0.10,0.75} × 5アンカー）で v4 − v3base を見ると
**11勝9敗・全セル |Δ| ≤ 0.085 で符号が割れる**。ゲート無し（`none_direct`/`none_capped`）では −0.309〜−0.376 と一貫して大きいのに、である。
honest セルはどの ModelB でも **7.21〜7.28 に収束**する。

| 構成 | RMSE |
|---|---:|
| 現行相当 warp35_leaky + modelb_v2 + S2@0.75 | 7.1017 |
| 現行の honest 対応 warp35_honest/e207 + v2repro + S2@0.75 | 7.6637 |
| **最良 fully-honest セル** exp249_honest/e207 + **v4** + none_capped（選択せず cap のみ） | **7.2110** |
| v4 直出し（ゲート無し, ES版） | 7.2163 |

★**ゲートを外す方が v4 の改善が素通しになる**。§4「選択は無選択に負ける」は v4 でも成立。
ただし**無条件ではない** — 挑戦者がアンカーより弱いとき（v2repro −0.579 / ablation −0.400）はゲートが救済として機能する。

### 11.6 設計書の予想が外れた点（★正直に記録）

- 🔴 **`warp_sg − hmm_sg`（相互相関 0.259 の交差項）が最重要**という §4 の予想は**外れ**。当該列は **104位・gain 0.08%**。
  実際に効いたのは交差項ではなく **HMM アンカーの素の露出**（`hmm_sg_base_d` 9位 / `hmm_sg_prop_d` 13位 / vs exp249 の差分 15位）。
- 🔴 **ModelB-v2 の再現ゲート 6.41454 は恒久的に到達不能**（§11.2）。到達するには leak を入れるしかなく、入れれば我々の CV が汚染される。
  ★**honest 対応値は 7.7921** であり、A/B はこの数字を基準に読むべき。
- 🔴 ~~sg pass はアンカー品質で符号が反転する~~ → **撤回**。yiyu の sg pass の base は full249 ではなく `upf_level` で、
  `max|move| = 7.678152 = α×clip×ramp` の完全一致で同定された。yiyu の真の sg 利得は −0.42 ではなく **−0.121**（§11.2）。
- 🔴 §3「full249 に60%は配りすぎ」は **honest CV では誤り**（CV最適はむしろ 0.657）。LB 側の主張としては未検証。
- ★**sg の内側ゲート `entropy<=1.01 and move<=30.0` は dead code**。`_entropy_norm` が `clip(·,0,1)` なので恒真、
  move も 30 に届かず 773井×4アンカーで `applied=773/773`。**KEEP も `head(24)` ハードコードで、24→60 は −0.012 の WASH**。
- ★**候補生成は健全で、選択が全損失を生んでいる**（30井: oracle 3.78 ≪ anchor 6.58 ≪ 出力 8.33。selector 無効化で +0.016 しか動かない）
  ＝[exp189](../exp189/README.md)・[exp128](../exp128/README.md) の再現。**α は move の純スカラー倍（corr=1.0）で偽レバー**。

### 11.7 ⑨ ゲート実験（Step3 相当。§11.1 とは独立に結論が出ている）

- ★**アンカー統一は支持される**: `--anchor-swap` の `exp249_honest` は **leaky な warp35 と比較していた**ため「届かない」と読めていたが、
  欠けていたセル `warp35_honest` を [honest_anchor_ab.py](honest_anchor_ab.py) で補うと **6条件すべてで exp249 が勝つ**
  （PairGate −0.104〜−0.157 / Scheme2 −0.011〜−0.180、honest 側の方が利得が大きい）。150セル行列でも exp249 が**全セルで** warp35 を上回った。
- ★**margin は単調でない**: warp35 は m=0.10 が最小(7.0506) で現行 m=0.75(7.1017) より −0.051。exp249 は m=0.00 が最小(6.9976)。
- ★**PairGate の選択は無選択に負ける**: 全井強制採用(6.3855) < ゲート経由(6.8531) < アンカー(7.2385)。
- ★**両建ては必須・現行重みはほぼ最適**: 片方を抜くと大幅悪化（WARP抜き 7.9018 / HMM抜き 8.0238 vs exp249 7.4831）。
  CV最適重み 0.657/0.159/0.184 = 7.4697 は現行 0.60/0.20/0.20 と **0.013 差**＝**「比率いじりは本質でない」というスコープ限定は正しかった**。

### 11.8 ★次手と注意

1. **⑦b は採用してよい**（2プロトコルで再現した本 exp で最も確実な効果）が、**現行 Scheme2 に差すだけでは出力がほぼ変わらない**（§11.5）。
   利得を取るならゲート側を変える必要がある。
2. ★**LB は全項目未取得**。本 exp の数値はすべて honest CV。[exp250](../exp250/README.md)（露出量が gap を決める）より
   HMM は gap −2.44 の public-favorable アームなので露出増は順方向の賭けだが、**実測での確認が必要**。
3. **`EXCLUDE_SELF=1` は既定のまま維持**。`--prior-include-self` は診断専用で、学習用 sidecar 生成に使わないこと。
4. sg pass の伸びしろは selector ではなく**候補プールの質**にある（oracle 3.78 の余地はあるが leak-free では掴めない）。
   [exp189](../exp189/README.md) と同じ結論なので、ここへの投下は筋が悪い。
5. ⚠ ablation と v2repro の固定1200 run は**同時実行された**（RAM 16GB に2プロセス、swapout 観測）。
   seed/スレッド固定なのでスコアへの影響は無いはずだが、**単独再走との bit 一致は未検証**。
6. 実測所要は ES版で**全体 約3.5時間**（sidecar 4本 44分 + 学習4変種 各17〜43分 + 統合 11分）、固定1200 の再走が各 35〜38分。
   ★事前推定「学習1構成 6〜12h」は**1桁外れ**ていた。推定が高すぎて着手が遅れることのコストに注意。
