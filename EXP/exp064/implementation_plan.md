# exp064 — 実装計画：CNN(SDF)版 PF風ビームデコーダ

ベース = [exp063](../exp063/README.md)（CNN+SDF, CV≈15.0）の **学習済み4 fold 重みを固定したまま**、
推論（デコード）だけを [inference_redesign.md](inference_redesign.md) のPF風ビームに差し替える。
**再学習コストゼロ**で「PF(11.08, 井別勝率76%)に近づく/超えるか」を honest 773 CV で測り、本方向の Go/No-go を判断する。

> **確定した方針（ユーザ承認 2026-06-15）**：
> - 最終出力の主軸 = **weighted-mean**（§3.2 本命。best/median は比較対照として併走）。
> - SDF場 forward（キャッシュ生成）= **ローカル実行**（`EXP/exp008/.venv`, §2）。

---

## 0. exp063 / exp064 確認サマリ

- **exp063 の像**（[RESULTS14_ANALYSIS.md](../exp063/RESULTS14_ANALYSIS.md)）= 「persistence一様」ではなく**勝ち負け混在**。
  pooled 15.03 ≈ pers 15.91 は **改善井40%(中央+3.5ft) と 壊滅井36%(中央−3.7ft) の相殺**。
  モデルは能動的に動く(79%)が、**静止井(wanderLO)で移動を捏造して自壊**（CNN 8.7-9.0 > pers 7.4-7.5, 壊滅率44-48%）。
  wanderHI では微改善だが PF(9.2-14.9)に遠い。**= PFと同型の失敗だが PFより悪い**（PFは慣性背骨で静止井を守る／CNNは背骨が無く過剰移動）。
- **exp064 の狙い** = CNN の優れた GR 尤度（post-CNN の SDF 場）を保ったまま、PF のロバスト機構
  （**強い運動モデル＝慣性 + ソフト尤度 + 分布保持**）をデコーダに移植 → 静止井の自壊を止め、PF級の背骨を与える。

---

## 1. ★コード確認で判明した最重要事項（設計doc を実装前に補正）

### 1.1 軸が設計docと逆（必読・実装の前提）

inference_redesign.md §1 は **T(型井深度256)=逐次軸 / W(MD 768)=状態** と書いているが、
**実コード（[infer.py](../exp063/_build/infer.py) `viterbi_decode_future`）は逆**：

| | 実コードの軸 |
|---|---|
| **逐次次元** | **MD（H=768 bin, 評価ゾーンは h=H_H..767 の 704 bin）** |
| **各ステップの状態** | **型井深度インデックス t（0..255）** → `t_seg_tvt[t]` で TVT[ft] に写像 |
| emission | `cost[t,h] = |SDF[t,h]|`（SDF=(h_TVT−t_TVT)/40, ゼロ等高線が軌跡 → |SDF|最小の t が正解列）|
| 現行の遷移コスト | `0.10·|t_i − t_j|`（隣接MD bin間, **1次のみ・rate無し**）|
| 現行アンカー | `dp[anchor_t_idx, H_H−1]` を強制（**開始点はハード制約**, anchor_t_idx=T_H−1=127=PSのTVT）|

⇒ **本実装の状態は `(t, rate)`**（rate = dt/dh = MDが1 bin進む間の型井indexの変化）。
これは PF の **dTVT/dMD モメンタムそのもの**（t_seg_tvt は 0.5ft刻み昇順なので t の変化 ∝ TVT の変化）。
設計docの (W, rate) を **(t, rate) に読み替えて実装する**。図のT/Wラベルに引きずられないこと。

### 1.2 設計doc §9「未確定事項」をコードで解決

1. **現行Viterbiは状態 t のみ（1次）か rate を持つか** → **1次のみ**（rate無し, 遷移=0.10·|Δt|）。
   → rate追加は**新規実装**（§7-1 は式変更でなく新規）。
2. **PSアンカーはハード制約として効いているか** → **開始点だけハード**。
   ★**評価ゾーンは全て未来(TVT=NaN)で、途中アンカーは存在しない** → 設計doc §4.5「途中ビームの観測culling」は**N/A**。
   観測更新は開始点1回のみ（既にハード）。→ デコーダは「開始から未来へ尤度+運動だけで進む」純デコード。**実装が単純化される**。
3. **128シードの効きが初期位置の曖昧性か全行程多峰か** → ★**開始 t 位置は既知(PSのTVT)で固定**。
   よって**多シード = 初期 rate（傾き）の分散**として入れる（位置の多峰ではない）。
   dead-reckoning 勾配（dataset の `h_tvt_pred`, history からの線形外挿）が中心 rate を与える → その周りに K本を散らす。
   設計doc §4.2「単一開始にしない」は本タスクでは**初期傾きの多峰化**に翻訳される。

### 1.3 モメンタム係数の粒度補正（設計doc の "0.998" は誤った粒度）

PF の MOM=0.998 は **MD 1ft 刻み**。本デコードの MD bin は **H_S=16ft**（`H_S = 64//NN_SCALE = 16`）。
→ 同じ慣性なら **per-bin MOM ≈ 0.998^16 ≈ 0.968**。**初期値は 0.95–0.97 から**振る（0.998をそのまま使わない）。

### 1.4 遷移ペナルティ2項（κ1, κ2）は縮退する（無駄なsweepを避ける）

設計doc §3 は `tr = κ1·(t−center)² + κ2·(Δrate)²`。だが momentum 更新 `rate_new=MOM·rate_prev+(1−MOM)(t−t_prev)` の下で
`Δrate = (1−MOM)·(t−center)` なので **両項は (t−center)² に比例＝縮退**。
⇒ **平滑ペナルティは単一項 κ·(t−center)² に統合**し、慣性の強さは **MOM 1本**で制御する（κ1/κ2 の2軸sweepは不要）。

---

## 2. アーキテクチャ：ローカル SDF 場キャッシュ harness

**CNN forward（重い）は1回だけ走らせ SDF 場をディスクにキャッシュ → デコーダ（軽い）だけ高速反復**する。
これにより「同じ SDF を様々なデコーダで試す」を秒単位で回せる。学習は一切しない。

- 実行環境：`EXP/exp008/.venv`（arm64 py3.11, **torch 2.12.0** 確認済）。MPS優先・CPUフォールバック。
- OOF の honest 性：各井は**hold-out fold のモデル**でデコードする。`GroupKFold(4).split(well_files, groups=typewell_groups)`
  は**決定的**（[train.py](../exp063/_build/train.py) `dump_oof_predictions` と同一）→ val-fold/井 を完全再現できる。
- パスは CLAUDE.md 準拠でローカル吸収：`TRAIN_DIR → input/train/`、groups CSV → `EDA/typewell_groups.csv`（存在確認済, 773井）。

**キャッシュ内容（井ごと .npz、計 ~310MB 見込み）**：
`sdf[T,H] float16` / `t_seg_tvt[256]` / `h_seg_tvt[768]` / `history_mask[768]` / `eval_mask[768]` /
`h_tvt_pred[768]`（初期rate用 dead-reckoning） / `orig_tvt[o_len]`（採点用） / `orig_len, h_ps, anchor_t_idx, fold, well`。

> SDF 場の生成は [dump_oof_predictions](../exp063/_build/train.py#L284) の forward 部分（`model(batch)["sdf"]`）を流用し、
> decode の代わりに sdf_np と上記メタを保存するだけ。emission は **SDF（post-CNN 精製済）= 主 emission**（設計doc §2 推奨）。
> GR cost volume(`match_logits`)は現状 dump されない（infer は sdf のみ出力）→ §6 のオプション拡張で扱う。

---

## 3. ビームデコーダ本体（実軸版）

`results-14/fold_*_best.pth` は固定。`viterbi_decode_future` を置換する新関数 `beam_decode_future` を実装。

```
入力: cost[T,H]=|SDF|, anchor_t(=127), H_H(=64), h_tvt_pred(初期rate源), パラメータ群
状態 = (t: float, rate: float, score: float, path: list)   # score はコスト累積（小さいほど良）

# --- 初期化（h = H_H-1, 開始点）---
rate_dr = 直近 history の dt/dh（h_tvt_pred の傾きを t-index/bin に換算）
seeds   = { (t=anchor_t, rate=r) : r in linspace(rate_dr-Δ, rate_dr+Δ, K_seed) }  # ★初期rateの多峰
各 seed の score = cost[anchor_t, H_H-1]

# --- 前進（h = H_H .. H-1）---
for h in range(H_H, H):
    cand = []
    for beam (t_prev, rate_prev, score, path):
        center = t_prev + rate_prev                      # 慣性で予測中心
        for t in round(center) + [-win .. +win]:         # 局所窓のみ（768全探索しない）
            if t∉[0,T-1] or t_mask無効: continue
            e  = min(cost[t, h], COST_CAP)               # ★床＝コスト上限（gs床/d²cap相当, 1点で殺さない）
            sm = KAPPA * (t - center)**2                 # ★平滑（1次・2次は§1.4で統合）
            new_score = score + ALPHA*e + sm
            new_rate  = MOM*rate_prev + (1-MOM)*(t - t_prev)   # ★慣性背骨（MOM≈0.95-0.97, §1.3）
            cand.append((t, new_rate, new_score, path+[t]))
    beams = prune_topK_with_diversity(cand, K, div_bucket)   # §3.1
    # 評価ゾーンに途中アンカー無し → 観測culling は無し（§1.2-2）

# --- 出力（§3.2）---
return aggregate(beams)   # weighted-mean / best / median を切替
```

### 3.1 多様性付き枝刈り（最重要・collapse対策）

素朴な top-K は K本が同一パスに collapse → 実質単一シード = persistence 逆戻り（設計doc §4.3）。
⇒ score 昇順に貪欲採択、ただし**同じ t バケット（`round(t/div_bucket)`）は最大 m 本まで**（残りはスキップ）。
PF の粒子多様性維持に相当。`div_bucket`(例 2–4 t-index), `m`(例 K//8) を tunable に。

### 3.2 最終出力（PF 粒子加重平均）

K本の完走パスから、設計doc §5 の3案を切替実装し honest CV で比較：
- **weighted-mean（本命）**：`w_k = softmax(−cost_k / temp)`, `pred[h] = Σ_k w_k · interp(t_seg_tvt, t_k[h])`。
  分布を保つ価値（序盤に正解枝を切らず後で浮上）を体現。**ゴースト注意**：パスは運動制約で滑らか＆**経路全体**の加重なので
  soft-argmin ゴースト(exp045/036)とは別物だが、対称エイリアス井での「層間中間」化は要監視（best/median と比較で検出）。
- **best**：最小コストの1本（≈ Viterbi 寄り、慣性付き）。
- **median**：パス集合の点別中央値（重テールに頑健）。

採点 downstream は現行と同一：history 上書き → `map_h_to_original` → 評価ゾーン slice → RMSE。

### 3.3 パラメータ初期値と sweep 計画

| 記号 | 意味 | 初期 | sweep |
|---|---|---|---|
| K | ビーム幅 | 32 | 16 / 32 / 64 |
| K_seed, Δ | 初期rate多峰の本数・幅 | 8, rate_dr基準±数σ | 後段で微調整 |
| MOM | 慣性（per-bin, §1.3） | 0.96 | 0.93 / 0.96 / 0.98 |
| KAPPA | 平滑ペナルティ | 要校正 | 対数グリッド |
| ALPHA | emission重み | 1.0固定 | （KAPPA/ALPHA比で代表）|
| win | 探索半径(t-index) | 16 | 8 / 16 / 32 |
| COST_CAP | \|SDF\|上限（床） | 1.0 | 0.5 / 1.0 / 1.5 / ∞ |
| temp | 出力加重温度 | 要校正 | — |
| 出力 | 集約法 | weighted-mean | best / median |

段階的に：**(MOM, KAPPA, 出力) を粗くグリッド → K と win → COST_CAP/temp 微調整**。各点 honest 773 CV。

---

## 4. 実装ステップ

すべて `EXP/exp064/` 内。`_build` の `config.py / dataset.py / model.py / cost_volume_sdf.py` を import 再利用（学習側は無改変）。

- **Step 0｜harness 雛形**：`gen_sdf_cache.py`（fold split 再現 → forward → SDF+メタを `cache/` に保存）。
- **Step 1｜Gate A 再現**：`decode.py` に現行 `viterbi_decode_future` を移植し、キャッシュSDFからデコード →
  **`oof_per_well_rmse.csv`（pooled 15.026 / 各fold 13.94/14.85/16.50/14.73）をビット近傍で再現**。
  ★これが通らなければキャッシュ/軸/採点のどこかにバグ → 先へ進まない（CLAUDE.md 検算鉄則）。
  併せて flat persistence pooled = **15.9099** も再現（集計の正しさの公式照合）。
- **Step 2｜ビーム実装**：`beam_decode_future`（§3）。単体 smoke（少数井で path 形状・collapse 有無・finite を目視）。
- **Step 3｜honest 773 CV**：全井 OOF を beam でデコード → pooled / 井別 RMSE。§3.3 の粗グリッド sweep。
- **Step 4｜診断**：exp063 の `quadrant_analysis.py` 流用で **wanderLO 自壊が止まったか**（CNN 8.7-9.0 → pers 7.4-7.5 へ近づくか）、
  静止点での誤移動率(59%)が下がるか、wanderHI 利得を保てるか。改善図を `.png`（japanize-matplotlib）出力。
- **Step 5｜採否ゲート**：exp060 `oof_orthogonality.py` 流用で **lin2(selPF+UK, 8.5676) への増分**。
  exp063 単体は corr0.51 / 3アーム refit Δ−0.12(w_cnn0.25)。beam で残差直交性・増分が改善するか。
- **Step 6（オプション）｜GR cost volume 併用**：`match_logits` を model 出力に足して再 forward（学習不要）→
  `emission += β·costvolume`（設計doc §2, β小=運動9:GR1）。SDF-only で効いた後にのみ着手。

---

## 5. Go/No-go 判断軸と正直な事前予想

**判定の階層**（上から順に必要条件）：
1. **Gate A 再現**（15.026） … 通過必須（バグ検出）。
2. **15.026 を明確に下回る** … beam が現行 hard-decode より良い（デコーダ改善の証拠）。
3. **PF 11.08 に近づく/超える**（設計doc §8 のバー）＋ **wanderLO 自壊の解消**（Step4）。
4. **honest stack 増分**（Step5）が exp063 の −0.12 を超え、第2提出ヘッジに足る直交性を持つか。

**正直な事前予想（プロジェクト蓄積知識から）**：
- GR相関ファミリー（PF/CNN/dGR）の**天井は GR aliasing**で、PF 11.08 / 横不均質ノイズ床~4GR / WHICH-WAY 運用コイン
  （[[rogii-exp031-pf-hardness]] [[rogii-exp050-gr-change-viz]] [[rogii-exp037-cheat-gr-transform]]）。
  beam デコーダは**「CNN に欠けていた慣性背骨と分布保持」を回復**して exp063 の自壊を止め **PF 級に届かせる**のが現実的な上限で、
  **天井そのものは破らない**見込み。
- honest stack 増分は exp041 系で **−0.12〜−0.22 で飽和**（結合器不変性／aliasing）。beam で残差が selPF と少し直交化すれば
  改善余地はあるが、**「明確勝ち」より「第2提出のモデルクラス多様性ヘッジ」**（cf. [[rogii-exp059-dualpipeline-sub1-blend]]）が落とし所の可能性が高い。
- それでも本案は **(a) 再学習コストゼロ (b) decoder律速か emission律速かを綺麗に切り分け（doc §8）(c) PF級背骨の回復自体が
  exp063 の自壊を説明・治療** という価値があり、着手の費用対効果は高い。

**分岐後**：
- beam ≪15 ＆ PF級 ＆ 自壊解消 → 学習側整合（exp065 で emission を decoder 前提に合わせ伸ばす）。
- beam ≈ PF だが stack 増分が限界的 → 第2提出ヘッジとして記録、本命は依然オフセット井空間（[[rogii-key-lever-offset-well]]）。
- beam が 15 を破れない → 律速は emission 質（学習側）＝ doc §8-4 の切り分け確定。

---

## 6. 成果物（予定）

- `gen_sdf_cache.py` … fold split 再現 + SDF場キャッシュ生成。
- `decode.py` … `viterbi_decode_future`（Gate A 用）+ `beam_decode_future`（本体, §3）。
- `run_cv.py` … キャッシュ→デコード→honest 773 CV + sweep ドライバ。
- `out/` … 再現ログ、sweep 表、quadrant 図(.png)、oof_orthogonality 増分。
- `README.md` … 施策・結果・採否（実装着手時に作成 → `docs/all_exps.md` に1行追記）。

## 付記：依拠したコード根拠
- 軸/状態/アンカー：[infer.py L14-51](../exp063/_build/infer.py#L14)（`viterbi_decode_future`）。
- OOF/fold再現：[train.py L284-345](../exp063/_build/train.py#L284)（`dump_oof_predictions`, `GroupKFold`）。
- SDF定義：[dataset.py L347](../exp063/_build/dataset.py)（`sdf=(h_seg_tvt-t_seg_tvt)/40`）, 初期rate源 `h_tvt_pred`（L367-385）。
- 軸定数：[config.py L31-35](../exp063/_build/config.py)（T_H/T_F=128, H_S=16, H_H=64, H_F=704）。
- emission/出力：[model.py L272-273](../exp063/_build/model.py)（`sdf=tanh*3`, [-3,3]）。
