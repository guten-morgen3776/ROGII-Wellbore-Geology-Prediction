# exp238: exp233 M2(公開NB v2 幾何アーム)の改善スイープ — 純幾何 drift-integrator を素早く回す

## 施策（ユーザ依頼）

[exp233](../exp233/README.md) の **M2**（局所線形 + √pos + gate + θ_loc committee、honest CV **9.3354**）の
改善案を練り、実装・評価する。この方法は **numpy のみ・773 honest CV が ~18秒** で回るため、
改善案を大量に素早く試せる。同一 nested-LOO κ ハーネス（exp233 と bit 一致を確認）で全案を測る。

## パラメトライズド・エンジン（[exp238_engine.py](exp238_engine.py)）

exp233 の設計を**忠実に保ったまま**、field 側（重い＝場 D̂ の再計算、config でキャッシュ）と
design 側（軽い＝κ 回帰の列、瞬時）のノブを切替可能にした。**baseline（iso/h500/α1.0/K16 + hard gate/√pos/既定bins）で
M1=9.7576 / M2=9.3354 / M3=9.3580 / persistence=15.9099 を全て Δ<5e-4 で再現**（[verify_baseline.py](verify_baseline.py)）。

| ノブ | 内容 | 試した値 |
|---|---|---|
| **field** kernel | iso / **aniso**（THETA0 方向に回転し along-dip/along-strike で別帯域） | iso, aniso 8通り |
| field h | ガウス帯域 | 300/400/500/700/1000 |
| field ll_k | 局所線形ドナー数 | 30/50/80/120 |
| **field ll_alpha** | slope ridge（傾き項の正則化） | 0.05〜10 |
| field robust | Huber IRLS で外れドナー down-weight | c=1.0/1.5 |
| field order | linear / quad（局所2次） | 両方 |
| field K | セグメント数（著者 16 固定） | 12/16/20/24 |
| **design** gate | hard（\|proj\|<t→flat）/ soft（なだらか信頼度） | width 0.1/0.15/0.2 |
| design shrink | √pos 収縮列の形 | pos, pos², √pos+√pos², √pos×far |
| design kbins | 距離ビン / smooth（連続 κ(d)） | 既定, 粗, smooth 3通り |

## 改善案カタログと結果（773 honest CV, M2, Δ vs 9.3354）

### 🔴 ほとんどの案は neutral〜悪化 = 著者の構造選択は既にほぼ最適

| 案 | 意図 | best Δ | 判定 |
|---|---|---|---|
| **anisotropic 場**（dip方向に回転） | 走向方向は dip がなだらか→帯域を伸ばす | +0.14〜+0.71 | 🔴 **両方向とも大悪化**。等方が最適 |
| soft gate | near-strike を hard 切替でなく blend | +0.003〜+0.036 | 🔴 hard が良い |
| shrink を pos / pos² 単独 | √pos 以外の収縮形 | +0.034 | 🔴 √pos が良い |
| smooth κ(d)（連続基底） | ビン境界の不連続を消す | +0.05〜+0.10 | 🔴 ビンが良い（自由度確保） |
| ビン再設定 | ドナー距離ビンの切り直し | +0.24 | 🔴 既定ビンが良く調整済 |
| robust（Huber）場 | 断層等の外れドナーを除く | +0.017〜+0.052 | 🔴 分散を足すだけ |
| local-quadratic | 遠ドナーの曲率バイアス除去 | +0.006 | ⚪ wash |
| K（セグ数）12/20/24 | dip 解像度 | +0.05〜+0.19 | 🔴 **K=16 が最適** |
| kernel-mean+local-linear fusion（add_knn） | 距離で推定器を κ に選ばせる | −0.02 | 🟡 単独では弱く、adaptive-α に上乗せ無し |

### 🟢 唯一の実レバー = 局所線形の **slope ridge（ll_alpha）**

`ll_alpha` は局所線形フィットの傾き項 `[dx,dy]` の正則化。著者は **α=1.0**。これを下げると
場の勾配をより信じて **切片（=D̂）のバイアスをより除去**する。U字最適で **α=0.2** が最良:

| config | CV | Δ vs M2 |
|---|---|---|
| M2 exp233（α=1.0） | 9.3354 | — |
| α=0.2 uniform | 9.2923 | **−0.043** |
| **adaptive-α**（600-2000ft→α=0.2, 他→α=1.0） | 9.2812 | **−0.054** |
| **★M2+ = adaptive-α + √pos+√pos²** | **9.2738** | **−0.062** |

**なぜ distance-adaptive か**（round2 の stratified が独立に示した交差点）:
低 α は**中距離ドナー(600-2000ft)＝場に勾配がある**帯で効き（−0.05〜−0.10）、
**近ドナー(<600ft, 密で勾配不要)と超遠(>2000ft, 外挿が暴れる)では逆に悪化**（+0.04, +0.11）。
そこで中距離だけ低 α（bias 除去）、近/超遠は α=1.0（=kernel-mean 相当、分散を足さない）に切替える。
crossover 600/2000 は stratified の交差点そのもので、CV最良の値(700/1800)を cherry-pick していない。

![結果](exp238_results.png)

## ★M2+ の有意性（well-level bootstrap, B=5000, 6 seed）

| | Δmean | 95%CI | P(improve) |
|---|---|---|---|
| **M2+ vs M2 exp233** | **−0.061** | [−0.141, +0.012] | **0.94〜0.95**（seed安定） |
| （参考）α=0.2 uniform + √pos² | −0.047 | [−0.151, +0.047] | 0.82（thin-tail） |

M2+ は **P(improve)≈0.94、95%CI は上端が +0.01 で 0 をかろうじて跨ぐ**＝ほぼ有意。
per-well では改善 394 / 悪化 379 井で、median の動きは小さく、**利得は中距離ドナー井の bias 除去から素直に出ている**
（テール救済でも thin-tail でもない）。add_knn(fusion)を足すと点推定はほぼ同じ(9.2716)だが列が増えて
bootstrap 分散が上がり P が 0.94→0.83 に下がるので**足さない**。

## 結論

1. **exp233 M2 の構造選択（h=500 / K=16 / 等方 / hard gate / √pos / 既定ビン）は全て near-optimal**。
   スイープした 9 軸のうち **8 軸は neutral〜悪化**で、著者のチューニングを追認した。
2. **唯一の実レバーは局所線形の slope ridge**。α=1.0→0.2（理想は距離適応）で **honest CV −0.062（P≈0.94）**。
   正体は「**場の勾配を信じてドリフト D̂ のバイアスをより除去する**」＝ exp233 ablation で
   「局所線形は −0.06 のみ・近ドナーでは逆効果」と出た項目を、**距離適応で近/超遠の逆効果を消して純利得化**したもの。
3. これは exp233 の総括「drift 場は情報の床に近い」を **定量的に裏づけた**（大きなレバーは無く、
   残るのは per-well level offset の nugget = 純幾何では irreducible）。それでも **−0.062 は positive-expectation で
   ほぼ有意**なので、下流（exp234 の CB 特徴 / アーム）に流す価値はある。

## 下流への含意（次手の提案）

- exp233/exp234 の知見: **√pos 由来の収縮は CB が位置特徴から自前で学べる（二重取り）**。一方
  **M2+ の新規性（slope-ridge 距離適応 = 場 D̂ の質向上）は CB が持たない情報**なので、
  CB 特徴 `m2plus_d` として渡すと **√pos 部分より素直に propagate する見込み**。
- 提案する次手（重いので Kaggle / 別 exp）:
  1. M2+ の **honest per-point OOF**（exp034 canonical 点順）を dump → exp234 の `m23add` を
     `exp195_d + m2_d + m2plus_d` にして CB を再学習し、−0.062 が propagate するか実測。
  2. 独立アームとしての M2+ を exp234 の blend に入れ、ρ_resid と blend 上積みを測る
     （幾何族の public 罰 +1.0 は持ち込むので private 狙い枠）。
- standalone 提出は非推奨: 幾何族の public 罰（exp233: M2 CV 9.335 → LB 10.442）で LB は
  **~10.38 前後**と予想され、本線 blend の 6.9 には遠い。価値は**あくまで上流アームの質向上**。

## 提出NB（M2+, LB 実測用）★作成済

[build_submission_nb.py](build_submission_nb.py)（単一ソース）が **自己完結の M2+ 提出NB** を生成する。

| NB | モデル | κ列 | honest CV |
|---|---|---|---|
| [submission_exp238_m2plus.ipynb](submission_exp238_m2plus.ipynb) | **M2+**（距離適応α + √pos+√pos²） | 8 | **9.2738** |

- **アタッチ不要**（コンペデータのみ / CPU / numpy・pandas だけ）。パスは冒頭「🗂️ パス設定」1セルに集約
  （自動探索なし、CLAUDE.md 準拠）。出力 `/kaggle/working/submission.csv`。実行 1〜2分。
- **距離適応αの実装**: 局所線形の WLS は order/weight が α 非依存なので、**同一 WLS の ridge 対角だけ
  差し替えて α=1.0 と α=0.2 の切片を2つ解き**、design 段でドナー距離により per-segment 選択する。
  = exp238 engine の「α=1.0 場と α=0.2 場を距離で mix」と**数学的に厳密一致**。
- NB 内で honest CV（nested-LOO κ）を毎回表示 → **ローカル dryrun で M2+ = 9.2738 / persistence = 15.9099 を
  完全一致で確認済**（`python build_submission_nb.py --dryrun`）。Kaggle 実行ログがこの値と一致すれば環境健全。
- ★サンプル test 3井のドナー距離は 479〜906ft = **近ドナー regime**（gate 0/16, committee 不発火）なので、
  距離適応αは大半が α=1.0 側に落ち、M2 との差は小さい（改善の主戦場は private の中距離ドナー井）。

### ★LB 実測（2026-07-15）: public LB **10.461**（honest CV 9.2738, gap +1.187）

| モデル | honest CV | public LB | gap | vs M2 (CV) | vs M2 (LB) |
|---|---|---|---|---|---|
| M2（exp233） | 9.3354 | 10.442 | +1.107 | — | — |
| **M2+（exp238, 本NB）** | **9.2738** | **10.461** | +1.187 | **−0.062** | **+0.019** |

🔴 **CV −0.062 は public LB に転移せず**（M2 10.442 → M2+ 10.461 = +0.019 悪化）。**但し CV改善を否定しない**:
1. 改善の主レバー（中距離ドナー 600-2000ft の bias 除去）は **sample/public 井が近ドナー regime（479-906ft）ため
   距離適応αが大半 α=1.0 側に落ち、public では M2 とほぼ同一** → +0.019 は 52井 public draw ノイズ内
   （exp234a の CB 特徴 CV −0.142 が public wash だったのと同型）。
2. 幾何族の public 罰は gap +1.187（M1 +1.035 / M2 +1.107 / M3 +1.001 とほぼ定数、[exp175](../exp175/README.md) 軸2）。
3. → **判断軸 honest CV（=private 期待）では M2+ が −0.062 で最良**。standalone LB を追う手ではないことを再確認。
   価値は下流（exp234 の CB 特徴 `m2plus_d` / アーム）での **private 側の上流アーム質向上**にある。

## ファイル

- [build_submission_nb.py](build_submission_nb.py) … 提出NB生成（単一ソース、`--dryrun` で honest CV=9.2738 を検証）
- [submission_exp238_m2plus.ipynb](submission_exp238_m2plus.ipynb) … 提出用NB（M2+）
- [exp238_engine.py](exp238_engine.py) … パラメトライズド・エンジン（field/design のノブ、nested-LOO κ、キャッシュ）
- [verify_baseline.py](verify_baseline.py) … exp233 baseline 再現テスト（M1/M2/M3/persistence 全て Δ<5e-4）
- [exp238_run.py](exp238_run.py) / [exp238_sweep_results.csv](exp238_sweep_results.csv) … round1 全軸スイープ
- [exp238_round2.py](exp238_round2.py) / [exp238_round2_results.csv](exp238_round2_results.csv) … α 精緻化 + 組合せ + bootstrap + stratified
- [exp238_round3.py](exp238_round3.py) / [exp238_round3_results.csv](exp238_round3_results.csv) … distance-adaptive α + fusion
- [exp238_ksweep.py](exp238_ksweep.py) / [exp238_ksweep_results.csv](exp238_ksweep_results.csv) … セグメント数 K スイープ
- [exp238_finalize.py](exp238_finalize.py) … 推奨 M2+ 確定 + ablation + 図
- [exp238_results.png](exp238_results.png) … 結果図（ラダー / α U字 / stratified / per-well）
- [exp238_per_well.csv](exp238_per_well.csv) / [exp238_ladder.csv](exp238_ladder.csv) … 井別 RMSE / ラダー
- `cache/` … wells / 場 / theta_loc の pickle キャッシュ（再実行を瞬時化）
