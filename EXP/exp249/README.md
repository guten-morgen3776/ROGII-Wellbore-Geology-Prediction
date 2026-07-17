# exp249 — full249 × WARP × HMM の 3-arm convex blend(★★実測 public LB **6.558** = team 最良更新)

## ★★結果(2026-07-17 提出)

| 提出 | 重み(full249/warp/hmm) | public LB |
|---|---|---:|
| teammate 2-arm(土台) | 0.65 / 0.35 / — | 6.761 |
| **★exp249 3-arm** | **0.60 / 0.20 / 0.20** | **6.558** |

**team 最良更新**: teammate の 2-arm から **−0.203**、旧 team 最良 [[exp236]] 6.775 からも **−0.217**。

★**HMM 追加の honest CV 利得 −0.223(P=0.989)が、LB −0.203 と ほぼ 1:1 で転移した**。
[[exp242]] の「HMM は full249(ρ_level 0.472)・WARP(ρ 0.220)の双方から全アーム中もっとも独立」
という**脱相関の読みが実測で当たった**。[[exp247]]/[[exp248]] の level 系 CV 改善が public 非転移だったのと
対照的で、**「脱相関アームの追加」は転移し、「level 補正の上塗り」は転移しない**という切り分けが得られた。
重みは探索せず大雑把(0.60/0.20/0.20)のままでこの結果なので、**比率の精密化には伸び代が残っている**。

---

## 経緯: 3-arm convex blend 比率探索(★deploy 整合 = 平均後で探索)

> ユーザ依頼: チームメイトが full249 + WARP の線形ブレンド(0.35 WARP)で **CV 7.363 / LB 6.761** を記録。
> [exp242 の誤差相関図](../exp242/exp242_errcorr_level.png) を見ると **HMM は full249・WARP の双方から脱相関**
> しているので、足せばさらに伸びるはず。**CV を測りつつ最適ブレンド比率を探索する ipynb** を作る。
>
> ★ユーザ指摘(重要): **「5fold 平均で探索しないと意味ない」** — 提出時の WARP は `predict_ensemble` =
> **5 fold モデルの平均**。単一モデルの OOF で重みを最適化したら deploy と条件が違う。→ 本 NB は
> **平均後のアームで探索**する構成に作り直した。

## 成果物

| ファイル | 内容 |
|---|---|
| [blend_search.ipynb](blend_search.ipynb) | ★本体。deploy 整合(平均後)で CV 計測 + 3-arm 比率探索(実行済み・出力入り) |
| [build_nb.py](build_nb.py) | NB のビルダ。**NB を直接編集せずこちらを編集 → 再実行**で再生成 |
| [blend_weights.json](blend_weights.json) | 採用重み(提出スクリプトへ転記する値) |
| [estimate_lb.py](estimate_lb.py) | ★推定 public LB(アンカー方式)。`exp249_lb_estimate.png` / `lb_estimate.json` / `lb_estimate_sweep.csv` |
| `exp249_avg_ladder.png` | ★平均本数 S の梯子(本 exp の核心figure) |
| `exp249_blend_curves.png` / `exp249_blend_ternary.png` / `exp249_blend_bootstrap.png` | 図 |
| [build_submission_nb.py](build_submission_nb.py) | ★3-arm 提出NB のビルダ → `submission_exp249_f249_warp_hmm_nb.ipynb` |
| [rogii-full249-warp-v001.py](rogii-full249-warp-v001.py) | (チームメイト提供)2-arm 提出スクリプト(土台) |

**ローカル実行**(数十秒、学習なし):

```bash
EXP/exp008/.venv/bin/python EXP/exp249/build_nb.py     # NB 生成
EXP/exp008/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    EXP/exp249/blend_search.ipynb --ExecutePreprocessor.timeout=1800
```

## ★「5fold 平均で探索」をどう honest に実現したか

**問題**: `warp_raw_bundle.pt` をそのまま train 井に当てると、各井は**自分を学習に使った 4 本にも
予測される**ので leak する([[exp137-u2net-honest-cv-fold-recovery]] / [[exp210-ema-on-u2net-nonlever]] と同型)。

**解決**: [exp229 idea5](../exp229/idea5/README.md) の **full 5-fold × 3seed multi-seed honest OOF**
(`results-5/oof_multiseed.npz`, 347分の GPU run)を使う。井ごとに**その井を学習に使っていない**モデルを
S 本平均した予測なので、**deploy(5本平均・test 井は全モデルにとって未見)の正しい代理**になる。
S=1→2→3 の梯子で**平均化そのものの効果**も測れる。

★ exp207 oof_raw(11.3089)と exp229 の seed49(11.2498)の差は GPU の RNG stream 差
([[exp186-cap-precision-not-the-shift-rng-is]])。平均化の効果は**同一 run 内の seed49 を S=1 の比較対象**に。

## 手法

3 アームを **drift 空間**(`TVT = last_tvt + drift`)に揃え、canonical(exp178)773 井順で整列。
WARP/HMM は TVT 予測なので `drift = (pred − true) + target` で変換。
**集計の検算**: flat persistence pooled = **15.9099**(exp001 と一致)を assert → 公式 773 CV と同一。

探索は **per-well Gram 分解**で行う。SSE(w) = wᵀGw − 2wᵀc + s を井ごとに前計算しておけば、
5151点グリッド + 井単位 bootstrap(B=2000)+ 重み選択 LOFO が一瞬で回る。

## ★結果1: 平均本数 S の梯子 — 0.35 への経路は無い

| warp variant | standalone | ρ_level(f249) | 3arm RMSE | 最適 w(f249/warp/hmm) | 2arm 最適 w_warp | @0.35 |
|---|---:|---:|---:|---|---:|---:|
| S=1 (seed49) | 11.250 | 0.493 | **7.4699** | 0.65 / 0.16 / 0.19 | 0.17 | 7.892 |
| S=1 (seed1049) | 12.441 | 0.511 | 7.5848 | 0.73 / 0.08 / 0.19 | 0.09 | 8.288 |
| S=1 (seed2049) | 11.281 | 0.531 | 7.5382 | 0.68 / 0.13 / 0.19 | 0.14 | 8.009 |
| S=2 (49+2049) | 10.890 | 0.530 | 7.4930 | 0.66 / 0.16 / 0.18 | 0.17 | 7.887 |
| **S=3 ens(★deploy 代理)** | **10.894** | 0.550 | **7.5173** | **0.66 / 0.15 / 0.19** | 0.16 | 7.931 |
| exp207 単一(参考) | 11.309 | 0.481 | 7.4699 | 0.66 / 0.16 / 0.18 | 0.17 | 7.895 |

**平均化しても最適 warp 重みは 0.15〜0.17 で不動。0.35 にはならない**(`exp249_avg_ladder.png`)。

**機序**: 平均は**独立ノイズだけ**を消すので、残るのは**系統誤差(井別 offset の共通成分)**。
その結果 **standalone は 11.25 → 10.89(−0.36)と改善するのに、full249 との level 相関が
0.493 → 0.550 に上がり**、blend はむしろ悪化(7.470 → 7.517)する。
blend の価値は独立性から来るので、**平均化は standalone の改善ほどには blend に効かない**。
[[exp229-idea5-multiseed-is-real-lever]] が予告していた「corr_PF は上がる」リスクが、
full249 相手では standalone 改善を食い切る形で顕在化した。

さらに **full249 も deploy では 5fold 平均**(こちらの OOF は単一モデル)なので、その分を補正すれば
full249 側がより強くなる = **warp 重みはもっと下がる**。どちらに転んでも 0.35 へ向かう経路は無い。

## ★結果2: 3-arm 最適(deploy 整合, warp = S=3 ens)

| 候補 | 重み(full249/warp/hmm) | honest CV | vs full249 単体 |
|---|---|---:|---:|
| full249 単体 | 1.00 / 0 / 0 | 7.8770 | — |
| teammate 設定 | 0.65 / **0.35** / 0 | **7.9306** | +0.054 |
| 2arm 最適 | 0.84 / 0.16 / 0 | 7.7394 | −0.138 |
| **★3arm 最適** | **0.66 / 0.15 / 0.19** | **7.5173** | **−0.360** |

SLSQP でも [0.666, 0.147, 0.186] → 7.5171 とグリッドに一致(局所解でない)。

### bootstrap(井 resample, B=2000)

| 対比較(Δ = 3arm − 相手) | Δ | 95%CI | P(3arm 良) |
|---|---:|---|---:|
| vs full249 単体 | −0.360 | [−0.570, −0.148] | **1.000** |
| **vs 2arm 最適(warp 0.16)** | **−0.223** | [−0.423, −0.037] | **0.989** |
| vs teammate(warp 0.35) | −0.415 | [−0.674, −0.185] | 1.000 |

**HMM の上積み −0.22 は本物**(P=0.989、CI が 0 を跨がない)。最適重み分布も hmm 0.188[0.11, 0.28]、
**P(hmm 重み>0) = 1.000**。そして **P(最適 warp 重み ≥ 0.35) = 0.000**(2000 回中 0 回)= 0.35 は
サンプリング揺らぎでも説明できない。

### 重み探索自体の過学習チェック(leave-one-fold-out)

4 fold で重みを決めて残り 1 fold で評価 → **OOS pooled と full-fit の差はごく小さく**、
fold 別重みの分散も小さい → **重み探索は過学習していない**(3 パラメータに 773 井なので当然だが
[[exp243-full249-into-exp234-blend]] と同型に検算した)。

## ★留意: 報告 CV 7.363 の出どころ

**単一モデルでも平均後でも、warp=0.35 は honest CV では full249 単体より悪い**(7.89 / 7.93)。
つまり報告値 7.363 は「平均で測っていないから低く出た」では説明できない。

残る有力な仮説は **CV 側 WARP の leak**(bundle を train 井に当てた)。
**確定させるには**: `warp_raw_bundle.pt` を train 井に当てた RMSE と、exp229 の honest S=3(10.894)を
**同一井で対比**すればよい(未実施・要 ~20分)。leak なら前者が大幅に低く出る。

ただし **public LB 6.761 は実測なので本物**。「blend が効く」ことは正しく、**重み 0.35 が honest CV で
裏づけられていない**という話。honest 側の 0.15-0.16 に寄せれば LB はさらに伸びる可能性がある
(ただし public 52井は特定の draw なので [[exp236-public-lb-is-predictable-fixed-52-wells]] の
アームLBアンカーで事前推定するのが安全)。

## ★追加(ユーザ依頼): CV は置いて「推定 LB で 6.7 が再現できるか」— **できる**

> ユーザ指示: CV は相手の算出手順が違うかもしれないので一旦置く。**推定 LB で 6.7 が再現できそうか**を見る。HMM は使わない。

[estimate_lb.py](estimate_lb.py) → `exp249_lb_estimate.png` / `lb_estimate.json` / `lb_estimate_sweep.csv`。
推定器は [[exp236-public-lb-is-predictable-fixed-52-wells]] の**アンカー方式**
(public LB は固定52井の値なので、各アームの**実測 standalone LB** をアンカーに
`model_rmse(w,m,ρ) = sqrt(w'Mw), M_ij = ρ_ij·m_i·m_j`)。exp175 の `est_recon` は warp/hmm を
+1.6〜2.0 大外しするので使わない(exp236 で棄却済)。

| アンカー | 実測 public LB | honest CV | LB−CV |
|---|---:|---:|---:|
| full249 raw | **7.093**(exp247 で確認) | 7.877 | −0.784 |
| warp(exp207 bundle) | **9.422** | 11.309 | **−1.887 ← ★public 有利** |

### ① exp236 の div 依存バイアス補正は full249 族に転移しない(新発見)

| 検定 | 補正後の推定 | 実測 | 誤差 |
|---|---:|---:|---:|
| **[sanity] w=0(full249 単体)** | 7.867 | **7.093**(アンカー自身) | **+0.774** 🔴 |
| [teammate] w=0.35 | 7.320 | 6.761 | +0.559(8.0σ) |

`model_rmse` は定義上 w=e_i でアンカー m_i に厳密一致するのに、**div 補正がそれを壊す**。
補正は我々の 5-7 アーム blend 7点(div 0.75-1.36)で fit したもので、**full249 族は out-of-family**。
→ **補正は捨て、生 model_rmse(アンカー厳密)を使う**。

### ② ★生 model_rmse は実測 6.761 を再現する

| ρ の出所 | ρ(per-point) | 推定 LB @0.35 | 実測 6.761 との差 |
|---|---:|---:|---:|
| **single (exp207)** | 0.505 | **6.890** | **+0.129** |
| S=3 ens(deploy 代理) | 0.567 | 7.027 | +0.266 |

**やや悲観側に +0.13**(exp236 系推定器の残差 sd ~0.09-0.10 と同オーダー)。
div 補正版の +0.56 と比べて桁違いに良い。→ **推定 LB で 6.7 台は再現できる**。

### ③ ★LB 最適な warp 重みは ~0.20-0.23(CV 最適 0.16 とも teammate 0.35 とも違う)

実測1点(6.761 @0.35)でオフセット校正して掃引:

| w_warp | 推定 LB(ρ=single) | 推定 LB(ρ=S=3) | honest CV |
|---:|---:|---:|---:|
| 0.00 | 6.964 | 6.827 | 7.877 |
| 0.16(CV 最適) | 6.714 | 6.659 | 7.690 |
| **0.20** | 6.693 | **6.653 ★** | 7.695 |
| **0.23** | **6.688 ★** | 6.659 | 7.712 |
| 0.30 | 6.712 | 6.703 | 7.797 |
| **0.35(teammate)** | **6.761**(実測) | **6.761**(実測) | 7.895 |

**両 ρ で一致: LB 最適 warp 重み ≈ 0.20-0.23、teammate 0.35 からの改善は −0.07〜−0.11**
(推定 LB **6.65-6.69**)。

### ★これで CV と LB の食い違いが説明できる

**warp は public 有利(LB−CV = −1.89)**。だから **public LB 上の最適 warp 重み(0.20-0.23)は
honest CV 上の最適(0.15-0.16)より高い**。teammate の 0.35 は **CV 基準では過大だが LB 基準では
ほぼ妥当**(最適から +0.07 程度の損)。**「0.35 は honest 裏づけ無し」は CV についてのみ正しく、
LB については 0.35 はさほど外していない**。exp236 の「public を狙うなら warp を厚く」と同じ構図。

### 判断

- **6.7 の再現: ✅ できる**(生 model_rmse が実測を +0.13 で再現。アンカー厳密)。
- **上積み: 薄い**。0.35 → 0.22 で **推定 −0.07〜−0.11**、推定器の残差 sd(~0.09-0.10)と同オーダー
  = **有意とは言えない**。提出枠を1つ使う価値があるかは微妙。
- ⚠ オフセット校正は**実測1点**に合わせたもの(level は独立な証拠ではない)。信じているのは
  **model_rmse の形(shape)だけ**。独立検証は「full249 単体 7.093 が既にアンカー」しかない。

## ★成果物: 3-arm 提出NB(ユーザ指示「比率は適当でいい。full249/warp/HMM を大雑把にブレンド」)

[build_submission_nb.py](build_submission_nb.py) → **[submission_exp249_f249_warp_hmm_nb.ipynb](submission_exp249_f249_warp_hmm_nb.ipynb)**

土台はチームメイトの [rogii-full249-warp-v001.py](rogii-full249-warp-v001.py)(full249 + WARP = 実測 LB 6.761)。
そこに **HMM を3本目**として追加した。

| 重み | 値 | 根拠 |
|---|---:|---|
| full249 | **0.60** | — |
| warp | **0.20** | honest CV 最適 0.15 と 推定 LB 最適 0.20-0.23 の中間 |
| hmm | **0.20** | honest CV 最適 0.19 |

**探索はしていない(指示どおり大雑把)**。変えるなら config セルの `W_F249/W_WARP/W_HMM` の1行だけ。

### 構成(6セル)

1. md: アタッチ表 / 実行要件
2. **🗂️ パス設定セル**(★ここだけ直せば済む。自動探索なし、存在チェック付き)+ 重み + 環境変数
3. アーム1 full249(LGB 5fold 平均)+ アーム2 WARP(bundle 5fold 平均, **CPU 強制**)= 土台スクリプトの論理
4. HMM 実装 inline([exp224](../exp224/) `hmm2_gpu.py` + `hmm2_cuda.py`)
5. アーム3 HMM ドライバ(bucket 化 → `run_batch_cuda` → `drift_hmm = TVT_hmm − last_tvt`)
6. 3-arm convex blend → `submission.csv`(**id 照合**、順序貼り付けはしない)

**Accelerator = GPU (T4)** 必須(HMM の numba.cuda)。WARP は土台の判断どおり CPU。

**アタッチ**:

| 用途 | Kaggle パス |
|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` |
| full249(source + `models/fold{1..5}.txt` + feature_columns/manifest) | `/kaggle/input/datasets/taka3776toshi/full249yiyu/full249` |
| WARP(`deploy_warp.py` + `warp_raw_bundle.pt`) | `/kaggle/input/rogii-warp-arm-v001` |
| HMM | **不要**(自己完結・NBに inline) |

★ `full249yiyu` は**ローカル `yiyu_/full249` と同一構造**なので、fold は `BASE_ASSET/"models"` を
`FOLD_DIR` として config セルで直指定(zip 展開・glob 探索は**削除**した)。

### ビルド時の自動検証(build_submission_nb.py 内の assert)

- `cache=True` 混入なし(ノートのセルは source file を持たないため njit cache は落ちる)
- `from hmm2_gpu import` の cross-import 除去済み
- 🔴 **[[exp235-hmm-sweep-and-batched-rates-bug]] の batched 初期rate事前バグ修正が入っていること**
  (`S["rates"]` を井ごとに使う)を assert
- パス変数が `Path` 型(文字列だと `/` 演算子で TypeError)/ 自動探索の持ち込みなし

### ローカル配線検証(CUDA 不要な範囲, `input/test` の3井サンプル)

- **HMM 側**: `_prep` が全井成功 / eval 14,151行 / **sample_submission の id 被覆 100%** / blend+merge 後 NaN 0。
- **full249 側**: ローカル `yiyu_/full249`(= Kaggle `full249yiyu` と同一構造)で NB と同じ経路の
  `predict_lgb` を実行 → **fold1..5 を sorted 順に発見・5fold 平均 predict 成功**、
  各 booster の期待特徴数が `feature_columns.json` の **249 と一致**。
id 形式は full249 の `test_df["id"]`(`{well}_{行index}`, 例 `000d7d20_1442`)と HMM の
`ev_index`(= hw 行 index)が**一致**することを確認済(exp224 の単体NBが LB 8.604 を出した規約と同じ)。

⚠ **未検証**: full249 の特徴生成 + LGB 予測 + WARP 推論は Kaggle 上でしか通せない(土台スクリプトの
verbatim 移植なので、実測 6.761 を出した実績のあるコード)。HMM の CUDA カーネルもローカル検証不可
([[cudasim-shared-array-aliases-by-source-line]])。**初回は Kaggle で Run して実行ログを確認すること**。

## 結論

1. **HMM 追加は GO**。deploy 整合の 3-arm 最適 **full249 0.66 / warp 0.15 / hmm 0.19 → honest CV 7.5173**、
   2arm 最適から **−0.223(P=0.989)**、teammate 設定(7.931)から **−0.413**。
2. **「5fold 平均で探索」の答え: 最適 warp 重みは動かない(0.16 → 0.15)**。平均化は standalone を
   −0.36 改善するが full249 との level 相関を +0.06 上げるので blend では相殺。**P(w_warp≥0.35)=0.000**。
3. **上積みの源泉は warp–hmm の level 誤差相関 0.22**(全ペア最小)。HMM は full249 とも 0.47 で独立性が高い。
4. **次手**: 提出への反映には **test 側 HMM 推論**が必要。[[exp224-hmm-gpu-port-feasible-launch-bound]] の
   GPU HMM(numba.cuda 融合カーネル、CV 等価 11.0503)を `rogii-full249-warp-v001.py` に足すのが最短。
   [[exp235-hmm-sweep-and-batched-rates-bug]] の batched 初期 rate 事前バグ修正済み版を使うこと。
   WARP 側は現行どおり bundle(5fold 平均)のままでよい — 本 NB の重みはその状態で最適化してある。
