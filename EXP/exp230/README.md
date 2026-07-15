# exp230 — exp226(team 最良)の **推論高速化版**(PF アームを GPU 版に差替)

## 目的(ユーザ依頼 2026-07-13)
[[exp226]] で最高 CV / LB(public **6.897** balanced / 7.115 safe / 7.160 private)を達成したが、**チームマージを見据えると
推論速度も重要**。現状 200 井のテストに **5〜6 時間**かかるので縮めたい。

## ★実装した変更 = **1 点だけ**

| アーム | exp226 | **exp230** | 効果 |
|---|---|---|---|
| **PF(exp219)** | CPU numba 4本(base/stiff/combined/cseg)= **3-4 時間** | **GPU 版**([EXP/exp219/gpu/](../exp219/gpu/), numba.cuda batched, λ=0.40)| **20 分**(実測)= **−2.7〜3.7 時間** |
| CB(exp218)/ HMM(exp224)/ CNN(exp176)/ WARP(exp207)/ blend | | **据置(byte 一致)** | — |

**モデル・ブレンド数式・重みは exp226 と同一**(重みの再チューニングは anti-transfer なのでやらない)。

### 経緯: 「CB を学習済みモデルのアタッチにする」案は **不採用**(ユーザ判断)
初版では依頼どおり CB(exp218)を「事前学習 → bundle をアタッチして推論のみ」にしたが、事前調査で:

> **★CB アームのコストは CatBoost の学習ではない。** 学習は GPU で数分にすぎず、コストの実体は
> **テスト特徴生成** = exp218 提出NB **cell14 の per-well ループが 128-seed×500-particle の PF を
> 「base」「combined」の2本、CPU numba で回している**(≈ **90-100 分 / 200井**)。
> → **事前学習化で浮くのは 4〜10 分だけ**。

と判明。**利得 4-10 分に対して「モデル書き出し → Dataset 化 → attach」の運用管理コストが増える**ため、
**ユーザ判断でその場学習(exp226 verbatim)に戻した**。→ アタッチは **exp226 と完全に同じ4つ**。

## 推論時間

| Part | exp226(現状) | **exp230** |
|---|---|---|
| HMM(exp224, numba.cuda)| 8-15 分 | 8-15 分 |
| **CB(exp218)**(学習 数分 + **テスト特徴の CPU PF 2本**)| 90-135 分 | 90-135 分(**★新律速**)|
| **PF(exp219)** | **3-4 時間**(CPU numba 4本)| **20 分**(GPU 実測)|
| CNN(exp176, 内部に likpf 1本)| ~60 分 | ~60 分 |
| WARP(exp207)| ~5 分 | ~5 分 |
| blend | ~2 分 | ~2 分 |
| **合計** | **~5-6 時間** | **≈ 3.0-3.5 時間** |

**残る律速は「他アームの中に埋まっている CPU PF」**(CB の 2本 ≈100分 + CNN likpf ≈60分 = 全体の 6〜7割)。

### 次の高速化候補(今回は見送り, ユーザ判断)
GPU PF アームは同じ隠し井に対し `combined`(scale 5.0)を**既に計算しており**、CB の `pf_combined_d` は
**追加計算ゼロで流用可能**、`pf_seedstd` も `pf_gpu_engine.py` の 1 行追記(per-seed preds を返す)で得られる
→ **さらに −100 分**(exp230 ≈1.7h)。**ただし CatBoost は numba-MT 実現値の特徴で学習済み**で、GPU は xoroshiro128p
([[exp186]] の ±0.09 RNG draw)ゆえ**学習/推論の特徴実現値がズレる**(未検証リスク)。同様に CNN の likpf
(U2Net の入力チャネル)も再学習なしでは整合しない。→ **両方とも今回はやらない**(やるなら train 特徴も GPU で
作り直して CB を再学習するのが筋)。

## PF GPU 版について(★exp226 と「同一」ではない点)
[EXP/exp219/gpu/submission_exp219_gpu_cseg_anchor_nb.ipynb](../exp219/gpu/submission_exp219_gpu_cseg_anchor_nb.ipynb)
の 9 code セルを**丸ごと**インライン(patch は `INPUT_DIR = find_input_dir()` → `INPUT_DIR = COMP_DIR` の **1 行のみ**)。

- blend 機構(selector_decorr / cseg anchor / gate / 崩壊井 UK 救済)は numba 版と**完全同一**、PF エンジンだけ numba.cuda batched。
- **λ = 0.40**(GPU 実現 773 CV の argmin。numba 版は 0.35 だが plateau 0.375-0.425 が重複)
  = **実際に public LB 8.143 を出した GPU NB そのものの設定**。
- ★RNG が xoroshiro128p(CPU numba は MT)ゆえ **PF アームの実現値は変わる**: standalone LB は CPU **8.098** → GPU **8.143**(+0.045)。
  [[exp186]]「numba↔GPU 差はほぼ全部 RNG stream 実現差=制御不能な draw」の範囲内で、**GPU 化自体はスコア非影響**。
- ∴ **exp230 = 「exp226 と同一モデルの高速版」だが、PF アームだけは同一手法の別実現**(RNG + λ)。
  ブレンド内の PF 重みは 0.14-0.28 ゆえ影響は希釈される。**honest CV(=private 期待)は exp226 と同値**として扱い、
  LB は exp226 ± PF の RNG draw(±0.05 程度)を見込む。
  → **実測: balanced +0.074 / safe −0.099 = 予想どおり ±0.1 の draw で符号も割れた**(下の「提出実測」参照)。

## ★★提出実測(2026-07-13)= **目的達成: 同等スコアを約半分の時間で**

| variant | honest CV+proj | public LB | LB−CV | exp226 との差 |
|---|---|---|---|---|
| **balanced** | 7.4179(exp226 と同値)| **6.971** | −0.45 | exp226 6.897 → **+0.074**(悪化)|
| **safe** | 7.4325(exp226 と同値)| **7.016** | −0.42 | exp226 7.115 → **−0.099**(★safe variant の LB 最良更新)|
| private | 7.3798 | (未提出)| | exp226 7.160 |

**★推論時間: 5-6h → 実測 約3時間**(事前予測 3.0-3.5h が的中)。

### 解釈: **PF の GPU 化はスコア非影響**(予想どおり)
- **variant で符号が割れた**(balanced +0.074 悪化 / safe **−0.099 改善**)= 系統的な劣化ではなく **PF アームの実現差
  (RNG stream xoroshiro vs MT + λ 0.35→0.40)による public draw ノイズ**。
  [[exp186]]「numba↔GPU 差はほぼ全部 RNG stream 実現差=制御不能な draw、GPU 化自体はスコア非影響」の**ブレンド版での確認**。
- **honest CV(=private 期待)は不変**(blend/重み/他アームは byte 一致、PF は同一手法の別実現)。
  ∴ **private 期待は exp226 と同等**。public の ±0.1 は 52井 draw([[exp175]] 軸2 / [[exp222]]「public は honest CV 差の ~10倍動く」)。
- **team 最良 public は exp226 balanced 6.897 のまま**(exp230 balanced 6.971 は次点)。
  ただし **safe は 7.115 → 7.016 で更新**。**最終 private 選定は従来どおり honest CV**(private < balanced < safe)。
- **⚠CB アームの PF 特徴を GPU 化してはいけない**: 別途 [[exp231]] で実測したところ **public LB が +0.185 悪化**
  (Δ_CV は +0.016 の wash なのに public だけ大きく損する)。exp230 は **CB のテスト特徴 PF を CPU のまま**にしており、それが正しい。

### 本来の目的
**アーム追加・チームマージの計算余地を確保**(3h なら 9h 上限に対し ~6h の余裕)。

## ★敵対検証WF(5レンズ × 各2 skeptic で refute, 20 agent)= 実バグ 2件検出 → 修正済

| 深刻度 | 内容 | 対処 |
|---|---|---|
| **major** | **GPU が無いまま走ると「静かに劣化した submission」が出る**: HMM は except → **persistence にフォールバック**(= `d_hmm − last_tvt = 0` で **重み 0.16 が実質ゼロ化**)、PF は CPU numba(3-4h)に落ちる。**実 exec で再現確認**。 | **CONFIG セルに preflight assert 追加**(4パスのアタッチ + `numba.cuda`/`torch.cuda` の両方)。**冒頭 5 秒で停止**するので 3 時間を無駄にしない。 |
| minor | **GPU 衛生セルの API 誤り**: device 確保の解放キューは **context ではなく memory manager 側**(`current_context().deallocations` はほぼ常に空)→ 何も解放しない no-op だった。 | `memory_manager.deallocations` を clear(旧属性へも fallback, try/except で絶対に落ちない)。 |

> ※初版(CB 事前学習方式)で見つかった「CB bundle のファイル未検査」は、**その場学習に戻したので消滅**。
> refuted(誤検知)3件: probe npz の object 配列 / export NB の中途半端 bundle / PF GPU の numba フォールバック(意図的な安全網)。

## 検証(ローカルでできる範囲は全て PASS — [verify230.py](verify230.py), **80 checks**)
- **A.** 3 variant すべてで **blend セルが exp226 と byte 一致**(数式・重み・projection)。**CB(学習/予測)・HMM・CNN・WARP も byte 一致**。
  exp226 から消えたセルは **PF(numba)+ CONFIG のみ**(想定外ゼロ)。
- **B.** exp230 の code セルは全て素性が判明(exp226 由来 / exp219-GPU 由来 / CONFIG / 衛生)= **素性不明セル ゼロ**。
- **C.** PF は exp219 **GPU** NB の 9 セル中 8 セルが byte 一致、patch は env の `INPUT_DIR` 1 箇所のみ。`LAM_CSEG=0.4` 確認。
  **numba 版固有セル(env/blendC/deploy)の残存ゼロ**(engine/stiff/seg は GPU NB も CPU フォールバック用に持つので共有)。
- **D.** 全 34 code セル × 3 variant が compile OK。
- **E.** パス型スキャン(CLAUDE.md の `str / str` TypeError 罠)クリア。
- **F.** 名前衝突: **exp230 で新規に発生した「同名・別定義」はゼロ**(exp226 と同じ 28 件のみ=出荷実績あり)。
- **G.** CB アームが exp218 の全セル byte 一致 = **NB 内で学習**(parquet 読み + fit が残存, bundle 依存なし)。
- **H.** preflight が実発火(GPU 非搭載の本 Mac で CONFIG を実 exec → 期待どおり AssertionError)。

## Kaggle 実行手順
1. `submission_exp230_{safe,private,balanced}_nb.ipynb` の**冒頭 CONFIG セルの4パス**(exp226 と同じ)を実アタッチ先に合わせる:
   `COMP_DIR` / `TRAIN_PARQUET`(exp202_train_aug50.parquet, 594MB)/ `CNN_WEIGHTS_DIR` / `WARP_DEPLOY_DIR`。
2. **Accelerator=GPU(T4)** で Run All。★CONFIG の **preflight** がアタッチ漏れ・GPU 無しを冒頭で assert する。
3. 推定 **~3.0-3.5 時間**(9h 上限に余裕。CB のテスト特徴 PF が律速)。

## 提出方針(exp226 と同じ)
- **private 本命は honest CV**: private(7.3798)< balanced(7.4179)< safe(7.4325)。
- **public LB 最良は balanced**(6.897)だが 52 井 draw ゆえ最終選定根拠にしない([[exp226]] の2軸反転)。

## 生成物
- [build_submission_nb.py](build_submission_nb.py) → `submission_exp230_{safe,private,balanced}_nb.ipynb`(48 セル)
- [verify230.py](verify230.py)(A-H の検証, 80 checks ALL PASS)
