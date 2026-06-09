# exp034 — 「洗練版」PF×KNN の統合(selector-PF(sp45) ⊥ offset-UK-k4)と最適結合器の分析

> 依頼: [exp019](../exp019/) の PF+KNN stack を、両成分を洗練版に差し替えて統合する。
> - PF系 → **selector-PF**(`pub_nb/rogii-ridge-sp45-proj.ipynb` の隠れ井エンジン, sp45 = 初期spread 4.5)
> - KNN系 → **offset-UK-k4**([exp029](../exp029/exp029_offset_uk_k4.py), 残差バリオグラム+1次トレンド Universal Kriging, K=4)
>
> その上で **それら+周辺特徴量をどう結合するのが最適か**(線形結合 / ridge / GBDT スタッキング)を honest CV で分析する。

---

## 0. 結論(先出し)

- **2成分の固定2スカラ線形ブレンド `pred = last + 0.627·(selPF−last) + 0.707·(UK−last)` が最適かつ最堅牢**。
  **honest 773 CV = 8.618(well-fold=typewell-fold, gap +0.0004 = リークなし)**。
  → exp019(raw-PF 11.08 ⊥ offset-plane 12.29 → 9.51)から **honest CV −0.89ft**。両成分の単体精度向上がそのまま乗った。
- ★**提出実測(2026-06-09): public LB = 9.221**。**robust honest-CV stack で LB 最良を更新**(exp019 9.559 / cloud-plane 9.587 を −0.34〜−0.37)。
  CV −0.89 のうち LB に乗ったのは −0.34(転移率 ~38% ≒「LB改善≒CV改善の約半分」目安)。**LB−CV=+0.60** は §5 の予測どおり
  offset-UK の spatial CV楽観が selector-PF の重テール CV悲観を相殺しきれなかった結果(exp019 の gap+0.05 とは非対称)。
- **周辺特徴量(cloud_comb 第3 offset / beam / raw-PF)・regime handoff・per-point GBDT は、いずれも 2スカラ線形を上回らない**:
  - 線形に周辺特徴を足しても **−0.02ft(ノイズ内)**。cloud_comb は offset-UK と冗長(重み ≈ 0)。
  - **per-point GBDT スタッカは✗**: well 9.00 / **tw 9.27(gap +0.26)= 型井過学習**(exp019 と同じ轍を再現)。
  - **regime handoff(md_since で PF↔UK 切替)は global 線形と同値**(8.619)= 大域ブレンドが既に住み分けを内包。
- **唯一の上積みは gated-per-well**(exp019 アーキ: per-well オラクル重みを gate→GBDT→global 縮小): **CV 8.44–8.47**。
  ただし well<tw の微過学習ギャップ(+0.02〜+0.05)+ GBDT 同梱の複雑さ → **本命は線形、gated は CV最良の follow-up**。
- ★**重要な副産物**: **sp45(spread 4.5)は honest CV では spread 3.0 より悪い**(selector 単体 10.586 vs exp023 の 10.368, +0.22)。
  sp45 は著者の手元 val 選定で、honest CV 未検証だった([解析md](../../docs/pub_nb_ridge_sp45_proj_analysis.md) の指摘どおり)→ **spread 3.0 にすれば blend CV も僅かに改善余地**(未検証レバー, §6)。
- ⚠**CV→LB 注意**: 8.618 を LB 値として期待しない。selector-PF は重テールで CV悲観→LB楽観、offset-UK は spatial で CV楽観→LB悲観。
  exp019 と同型の逆相殺で CV≈LB を**期待**するが magnitude は別物 → **実提出で確認必須**([cv_lb_scores.md](../../docs/cv_lb_scores.md))。

---

## 1. 各成分の単体 honest CV(773井 pooled ΔTVT RMSE = 公式指標)

`exp034_compute.py` が両成分の per-point ΔTVT を全773井で leak-free 算出([exp033](../exp033/method_preds.pkl) の正準行順に整列、
**再計算 target との一致 max|Δ|=9e-4 で整列を hard-assert**)。

| 成分 | 773 pooled | 出所 / 備考 |
|---|---|---|
| **selector-PF (sp45)** | **10.586** | sp45=spread4.5/seed64。exp023(spread3/seed64)= **10.368** より **+0.22 悪い**(sp45 は honest CV を悪化) |
| **offset-UK-k4** | **10.641** | exp029 と完全一致(leak-free 再現確認) |
| cloud_comb(exp004 平面, 参考) | 12.292 | 周辺特徴。offset-UK と同系統 |
| beam_mean(参考) | 15.774 | flat 同然 |
| raw-PF(exp011系 pf_ancc, 参考) | 14.820 | ※ exp019 が使った 128-seed lik-ens(11.08)とは別の弱い単発PF |
| flat persistence | 15.910 | exp001 一致(集計=公式773CV の検算) |

> exp019 は **raw-PF(11.08)⊥ offset-plane(12.29)** の組。exp034 は両方を **selector-PF(10.59)⊥ offset-UK(10.64)** に格上げ。

---

## 2. 結合器バイクオフ(`exp034_stack.py`, well-fold / typewell-fold OOF)

材料 = `exp034_components.npz`(sel, uk, sel_seed_std) + `exp033/method_preds.pkl`(cloud_comb / beam / raw-PF + 22ゲート)
+ `exp019/cache_well_stats.csv`(typewell_group 54群)。fold は well 5-fold(主)と typewell_group 5-fold(保守, [[typewell dedup]])。

| combiner | well | tw | gap | 評 |
|---|---|---|---|---|
| **lin2 sel+uk(no-intercept)** | **8.6175** | **8.6179** | **+0.000** | ★**本命**。a=0.627, b=0.707。完全堅牢(well=tw) |
| ridge+ (sel,uk,cloud,beam,rawpf) | 8.5958 | 8.5939 | −0.002 | NB流 positive。lin2 比 −0.02(ノイズ内) |
| NNLS (同上5特徴) | 8.5978 | 8.6013 | +0.004 | cloud/beam 重み≈0, rawpf 0.06 |
| linN (同上5特徴, 符号自由) | 8.6042 | 8.6116 | +0.007 | cloud/beam が微負(冗長) |
| lin3 +cloud_comb | 8.6232 | 8.6226 | −0.001 | cloud 重み −0.015 = **第3 offset は無価値** |
| regime md_since@980 (sel|uk) | 8.6192 | 8.6188 | −0.000 | **lin2 と同値** = 大域ブレンドが住み分け内包 |
| **gated-per-well lam=0.3** | **8.473** | **8.496** | +0.023 | CV最良級・gap小だが GBDT 要・微過学習 |
| **gated-per-well lam=0.5** | **8.441** | **8.486** | +0.045 | 最小 CV だが gap 最大(過学習寄り) |
| GBDT comps+gates(24特徴) | 9.059 | 9.034 | −0.025 | 線形に**負ける**(2成分には GBDT 不要) |
| GBDT comps only | 9.003 | 9.266 | **+0.263** | ✗ **型井過学習**(well≪tw, exp019 警告の再現) |

参考: gated の per-well 線形オラクル天井 = **4.97**(ラベル使用)、lin2 の well-bootstrap 95%CI = **[7.95, 9.32]**(重テールで広い)。
full-773 fit 係数(本番用): **sel=0.62727, uk=0.70731**(no-intercept LS, pooled 8.568)。

### 2.1 分析(なぜ線形2スカラが最適か)

1. **2成分が既に「直交かつ tamed」**。selector-PF(逐次GR状態空間 + 攻守scale出し分け + persistence hold)と
   offset-UK(近傍井の空間構造 + drift-cap + damp)は誤差が直交し、両者とも暴走井を内部で抑え込んでいる。
   → **結合器に求められるのは「2つの良い予測の最適な配合比」だけ**で、非線形ゲートや追加特徴の出番が無い。
   [[rogii-exp033-base-predictor-cv]] の「底上げは結合器の質」「強い base を増やすフェーズは終わり」と完全に整合。
2. **周辺特徴は冗長**。cloud_comb は offset-UK と同じ offset 系統(残差相関高)→ 重み≈0。beam は flat 同然 → 無価値。
   raw-PF は selector-PF の下位互換 → 微小。**realizable な上積み無し**(exp033 の「GR系 realizable −0.06」と同型の結論)。
3. **per-point GBDT は型井リーク+過学習**。well 9.0 / tw 9.27 の gap が leak の証拠(exp019 §3 と同じ機序)。
   3.78M 点で 2成分+ゲートを GBDT に通すと、型井重複([[typewell dedup]])を跨いで暗記する。**アーキテクチャが誤り**。
4. **gated-per-well だけが線形を超える**(−0.13〜0.18ft)。per-well オラクル天井 4.97 への接近を、井単位の弱い GBDT で
   gate→重み回帰→global 縮小、で realizable に取り出す(exp019 の 9.40 を出した正攻法)。ただし well<tw の微 gap が残り、
   GBDT 2本 + gate 計算を Kaggle 推論に同梱する複雑さがある → **本命の線形を先に提出して CV→LB を測り、その後の上積み候補**。

---

## 3. 本番(`predict_stack.py`)

単体動作・Kaggle/ローカル両対応。隠れ井:
```
pred_TVT = last_known + 0.62727·(selector_PF − last_known) + 0.70731·(offset_UK − last_known)
```
- selector-PF = sp45(spread4.5, seed0..63)、offset-UK = exp029 K=4(残差バリオグラムは partA を本ファイルに焼込→ CV 再現)。
- 可視井は物理モデル(本物テストでは全隠れ=不発火, exp019 と同一構造)。
- **検証済**: 本番の selector / UK の eval-zone ΔTVT が `exp034_components.npz`(バイクオフ入力)と一致
  (sel max|Δ|=0.0, uk max|Δ|=2e-6)→ **本番ブレンド = バイクオフ評価そのもの**。ローカル sample test で submission 14151行生成も確認。

---

## 4. exp019(本線)との比較

| 手法 | 773 honest CV (well / tw) | public LB | 出所 |
|---|---|---|---|
| exp019 PF+KNN(raw-PF ⊥ offset-plane) | 9.512 / 9.499 | **9.559** | [exp019](../exp019/) |
| **exp034 selector-PF(sp45) ⊥ offset-UK-k4 (lin2)** | **8.618 / 8.618** | **9.221** | 本exp |
| exp034 gated-per-well lam0.3(CV最良) | 8.473 / 8.496 | 未提出 | 本exp |

→ honest CV では **−0.89ft(lin2)〜−1.04ft(gated)** の大幅改善。両 fold 一致でリークは無い。
**実 LB = 9.221**(exp019 9.559 から −0.34 = robust stack で最良)。CV 改善 −0.89 のうち LB へは −0.34 が転移(~38%)。
absolute な CV→LB 転移は別問題で、その正体が §5(LB−CV=+0.60)。

---

## 5. CV→LB 転移(★提出で確認: LB 9.221, LB−CV=+0.60)

> **実測(2026-06-09)**: lin2 LB=**9.221**(CV 8.618)。下記の「相殺は exp019 ほどきれいに釣り合わない可能性」が**的中**:
> +0.60 の正ギャップ = offset-UK の spatial CV楽観(単体 ×1.13 悲観でも blend では楽観方向に効く)が、
> selector-PF の重テール CV悲観を**相殺しきれなかった**。well=tw 一致で CV 8.618 自体はリークなしの真値であり、
> +0.60 は純粋に「spatial 成分が train 近傍で利得を膨らませた分が test で目減りした」転移性の問題。
> それでも **robust honest-CV stack としては LB 最良**(exp019 9.559 / cloud-plane 9.587 を更新)で、方向性は正しい。


- exp019 の 9.51 が LB 9.559 に**ほぼ等倍転移**したのは、**raw-PF の重テール CV悲観(11.08→LB 9.15)と
  offset-plane の spatial CV楽観(12.29→LB 14.42)が逆向きに相殺**したため([[rogii-exp019-stack]])。
- exp034 は同じ相殺構造を持つが magnitude が違う:
  - **selector-PF**: 単体 honest CV 10.59 / **public LB 8.78(= 52井 favorable draw, 重テールで楽観)** → CV悲観が exp019 の raw-PF より**強い**。
  - **offset-UK-k4**: 単体 honest CV 10.64 / **public LB 12.0(spatial で悲観, 転移率~86%)** → CV楽観が exp019 の plane より**弱い**(plane は ×1.17 楽観、UK は ×1.13 悲観)。
- → 2つの逆符号バイアスの**相殺は exp019 ほどきれいに釣り合わない可能性**がある。honest CV 8.618 は leak-free な真値だが、
  **LB は spatial 楽観/重テール楽観の差し引きで上下しうる**。**8.618 を LB 値として期待せず、必ず実提出で確認**し
  [cv_lb_scores.md](../../docs/cv_lb_scores.md) に追記すること。鉄則「public の1値で最終提出を選ぶな」がそのまま適用される。

---

## 6. 次の一手(優先順)

1. **lin2 を提出して CV→LB 転移を測る**(本命・最小リスク)。`predict_stack.py` → Kaggle Run → LB を cv_lb_scores.md に追記。
2. **spread 3.0 版を測る(cheap win 候補)**: sp45 は honest CV で spread3 に劣る(10.586 vs 10.368)。
   `exp034_compute.py --spread 3.0` で再キャッシュ → bakeoff 再走で blend CV が下がるか(−0.1〜0.2ft 期待)。LB 転移も別途要確認。
3. **gated-per-well lam0.3 の本番化**(CV最良の上積み, 8.47): per-well オラクル重みの GBDT 2本 + 9ゲートの井単位計算を
   `predict_stack.py` に同梱。微過学習 gap(+0.02)を typewell-fold で監視。lin2 の LB が出てから着手。

## ファイル

| file | 役割 |
|---|---|
| [exp034_compute.py](exp034_compute.py) | selector-PF(sp45)+offset-UK-k4 の leak-free per-point ΔTVT を全773井算出→`exp034_components.npz`(整列 hard-assert 付) |
| [exp034_stack.py](exp034_stack.py) | 結合器バイクオフ(線形/ridge/NNLS/GBDT/gated-per-well/regime, well&tw fold)→`stack_results.csv` / `stack.log` |
| [predict_stack.py](predict_stack.py) | **本番**(lin2 global ブレンド submission, 単体動作, cache 再現検証済) |
| exp034_components.npz | 両成分 per-point ΔTVT + sel_seed_std(46MB) |
| stack.log / stack_results.csv / compute.log | 実行ログ・結果 |

## 実行
```bash
# 1) 成分キャッシュ(~17分, 9プロセス)
EXP/exp008/.venv/bin/python EXP/exp034/exp034_compute.py --procs 9 --seeds 64
# 2) 結合器バイクオフ(~10分)
EXP/exp008/.venv/bin/python EXP/exp034/exp034_stack.py | tee EXP/exp034/stack.log
# 3) 本番 submission
EXP/exp008/.venv/bin/python EXP/exp034/predict_stack.py    # -> submission.csv
```
