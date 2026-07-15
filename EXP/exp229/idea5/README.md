# exp229 idea5 — multi-seed deep ensemble の fold0 プローブ

[[exp229]] 案5 の安価ゲート。独立seed の WARP を平均する案5が [[exp203-seed-decorrelation-nonlever]]
(PF seed decorrelation 非レバー, seed corr0.966)の再来か否かを、**fold0 だけ別seedで追加学習**して
seed間残差相関 ρ で判定した。`probe_fold0.py`(exp207 `train_ema.train_fold` をそのまま import、
seed だけ差替=損失RMSE/100ep/batch8/lmax2560/lr1e-3/decay0.999 完全同一の clean sibling)。

- seed49 = 既存 `exp207/warp_raw_fold0.pt`(現行deploy, fold0 val CV 9.3834)を再利用。
- seed1049 / seed2049 = fold0 のみ新規学習(各 ~14分, MPS)。raw-best checkpoint 採用(baseline と同基準)。

## ★結論: 🟢 GO(ρ=0.768 ≪ 0.95、exp203 とは別クラス)

| seed | fold0 val CV | corr_PF |
|---|---|---|
| 49(現行deploy)| 9.3834 | 0.3743 |
| 1049 | 10.5387 | 0.3728 |
| 2049 | 9.3994 | 0.4126 |
| **S=2 ens(49+1049)** | **9.4856** | — |
| **S=3 ens(all)** | **8.9939** | 0.4198 |

- **seed間残差相関 ρ = 0.768**(49-1049=0.811 / 49-2049=0.766 / 1049-2049=0.727 の平均)**≪ 0.95**
  = **exp203(PF seed corr 0.966, RNG寄与3.4%)とは全く別物**。WARP のseedは本物に脱相関している。
- **S=3 ens 8.9939 は現行deploy(seed49 9.3834)を −0.389、単seed平均(9.7739)を −0.780 下回り、
  単seed 3本すべてより低い** = 脱相関アンサンブルが効いている直接証拠。
- **理論(等相関 √ρ 近似)と実測が一致**(measured S=3/単seed=0.9202 vs theory 0.9195)。
  → S→∞ 床 = √ρ×単seed ≈ 0.877×9.77 = **fold0 で ~8.57ft** まで逓減的に下がる余地(S=3 で大半を回収)。
- **井別offset の seed std = 2.62ft / 点seed std = 3.06ft** = offset(誤差の66%)の run-noise 成分が大きく、
  seed平均が直接削れる([[exp228-raw-warp-error-is-level-offset]] の offset を"分散側"から攻める初の有効手)。
- seed1049 が 10.54 と外れ気味なのは early-stop × raw-val 選択の不安定さだが、**アンサンブルが吸収して 8.99**
  に着地=外れ draw に頑健=まさに案5の狙いどおり。

## 判断と次手

- **判定基準クリア**: プローブの gate は「ρ>0.95 なら中止」。実測 ρ=0.768 で明確に GO。案3(側枝アンサンブル,
  [[exp229-idea3-fuse-sides-ensemble-nogo]] で corr_PF 不変・wash)で「上積みは独立run/seed側」と切り分けた予想を、
  独立seedが実際に ρ0.77 で脱相関し −0.39 効くことで裏付け。
- **corr_PF は上がる**(単seed 0.387 → S=3 0.420)=案5 で予告済のリスク。ただし standalone −0.39 が大きいため
  blend Δ は概ね純益の見込み(要 full 実測。judge軸は standalone でなく blend Δ)。
- ★**注意([[exp145]] 単一fold罠)**: これは fold0 169井のみ。**採否は full 5-fold × S=3 の honest 773 CV で**行う
  (fold0 の −0.39 がそのまま pooled に転移する保証はない)。プローブの役割は「full を回す価値があるか」の判定=YES。
- **次手**: full 5-fold × seed_root∈{49,1049,2049}(既存 seed49 5本 + 新規1049/2049 各5本)→ 井ごと3seed平均を
  OOF に → exp216/226 ハーネスで pooled CV + corr_PF + blend Δ + 帯別。deploy は S×5=15重み(推論コスト微小)。
  コスト: MPS なら +2seed×5fold ≈ +2.5h(fold0除く)、または exp227 GPU NB に seed_root 追加で T4。

図: `fig_idea5_probe.png`((a)単seed vs ens CV /(b)seed残差散布 ρ /(c)判定サマリ)。
出力: `probe_results.json` / `seed_preds.npz`(3seed×fold0予測)/ `warp_raw_fold0_seed{1049,2049}.pt`。

## full 5-fold × S=3 の Kaggle 実行(GPU NB)

exp227 の CUDA 対応 lib を土台に multi-seed 化した Kaggle 用ノートを用意:
- **`train_warp_multiseed_gpu.ipynb`**(自己完結・アタッチはコンペデータのみ)。
  - `warp_cv_lib_ms.py` = exp227 `warp_cv_lib.py` + **seed_root 対応**(`seed = seed_root + fold*1000`)+
    **`run_multiseed`**(seed_root ごとに 5-fold raw OOF → 井ごと seed 平均、per-seed CV・累積 ens CV・seed間 ρ を出力、
    9h 保護の `max_hours` time-guard つき)。`wid_fold.json`(773井 fold)埋め込み。`build_ms_nb.py` で生成。
  - **設定は冒頭「パス設定」セル1つ**: `SEED_ROOTS=[49,1049,2049]`(時間不安なら `[49,1049]`)/ `MAX_HOURS=8.5` /
    `CFG`(exp207 一致, **patience=100=早期終了なし=probe の seed1049 外れを回避**)。
  - **Accelerator = GPU(T4)**。所要 T4: 1 seed ≈1.5〜2.5h → **3 seed ≈4.5〜7.5h(9h 内)**。
  - 出力 `/kaggle/working/`: `oof_multiseed.npz`(per-seed & **ensemble** OOF)/ `multiseed_result.json` /
    `warp_multiseed_bundle.pt`(S×5 重み, deploy 用)。
  - ★ローカル ↔ Kaggle スモーク済(15井 subset・build→3seed→ens→保存 端から端まで動作確認)。CUDA は RNG stream 差で
    値は ~±0.1 ズレるが方法論同一(exp227/exp186 と同種)。
- **この後(ローカル)**: `oof_multiseed.npz` の `ensemble` を持ち帰り、PF(exp201)との corr / **PF×WARP blend Δ**
  (現行 −1.60)+ 帯別を算出 → 採否判定。★[[exp145]] 単一fold罠回避で pooled 773 で判断。

---

# ★★ full 結果(Kaggle T4, 5-fold × S=3, 5.8h)— standalone 有意勝ち / blend は wash

`results-5/`(Kaggle 出力)+ `analyze_multiseed.py` → `analysis.json` / `fig_idea5_full.png`。
gate: flat=15.9099✓ / exp207 base=11.3089 再現✓ / PF=10.7248✓ / wid順 3ファイル完全一致✓。

## standalone(773 honest CV): 🟢 有意な勝ち

| arm | CV | corr_PF | PF×WARP blend Δ |
|---|---|---|---|
| exp207 base(現行deploy, MPS単seed)| 11.3089 | 0.3778 | −1.5956(9.1293)|
| CUDA seed49(同device単seed=clean対照)| 11.2498 | 0.3786 | −1.6068(9.1180)|
| seed1049 / seed2049 | 12.4405 / 11.2805 | — | — |
| 単seed平均 | 11.6569 | — | — |
| **★S=3 ensemble** | **10.8941** | **0.4205** | **−1.6109(9.1140)** |

- **standalone Δ vs exp207 base = −0.4148**(bootstrap CI[−0.76,−0.07], **P(改善)=0.991**)
- **同device clean A/B(vs CUDA seed49)= −0.3557**(CI[−0.67,−0.04], P=0.987)= **seed平均そのものの実力**
- 累積 ens: S=1 11.2498 → S=2 11.1566 → **S=3 10.8941**(逓減的に効く)。seed間 ρ=0.812(probe fold0 0.768 と整合)。

## ★判断軸(blend Δ)は wash — corr_PF 上昇が standalone 利得を食う

- **blend Δ: −1.5956(base)→ −1.6109(ens)= 実質 −0.015 だけ**。bootstrap `blend_vs_base` mean **−0.0147**
  CI[−0.165,+0.134] **P(改善)=0.568 = wash**。ブレンド後 RMSE は 9.1293 → 9.1140 しか動かない。
- 原因: **corr_PF が 0.3778 → 0.4205(+0.043)に上昇**。2アーム凸ブレンドの最小分散は
  `σp²σw²(1−ρ²)/(σp²+σw²−2ρσpσw)` で、σw 減(11.31→10.89)と ρ 増(+0.043)がほぼ相殺する
  (実測 9.129 vs 9.114 は式と一致)。`fig_idea5_full.png` (b) で 2曲線が最適 w_pf 付近でほぼ重なるのが可視化。

## 機序: 「易井のノイズ」を消す代わりに「難井の縮み」が増える

帯別(ens vs base):

| 帯(flat rmse)| 井数 | base | ens | Δ |
|---|---|---|---|---|
| [0,8) | 242 | 8.837 | 7.529 | **−1.309** |
| [8,12) | 212 | 9.133 | 7.748 | **−1.385** |
| [12,18) | 173 | 10.240 | 10.078 | −0.162 |
| [18+) | 146 | 17.227 | 17.898 | **+0.671(悪化)** |

- **易・中帯は劇的に改善**(架空ステップ等の run-noise が平均で消える, [[exp228]] fig5③ の病理を直接解消)。
- **最難帯は悪化**: 平均は縮約演算子なので**大変位への commit が薄まり under-warp が強まる**([[exp228]] の主軸)。
  per-fold で見ると **seed1049 が fold3 で破滅(18.27 vs s49 13.36 / s2049 13.00)**、その1本を平均に入れた
  fold3 ens=13.53 は良seed2本より悪い=テール悪化の主因。
- **corr_PF は全帯で上昇**(+0.03〜+0.09)。特に最難帯は base 0.482→0.508 = **PF と WARP が同じ方向に under-shoot する
  共有誤差が増えた**。→ アームは「強くなったが PF と補完的でなくなった」。

## 診断(★OOF選択=楽観バイアス、採用推奨ではない)

| 組合せ | CV | corr_PF | blend Δ |
|---|---|---|---|
| S=3 all | 10.8941 | 0.4205 | −1.6109 |
| {49,2049}(破滅seed除外)| 10.8895 | 0.4109 | −1.6438 |
| S=3 median(頑健集約)| 10.8659 | 0.4216 | −1.6190 |

破滅 seed を抜いても blend Δ は −1.64 止まり(base −1.596 から −0.048)。**=「悪い1本のせい」ではなく、
分散削減→corr 上昇という構造的な相殺が本体**。

## 結論と次手

- **standalone アームとしては本物の改善**(−0.41, P=0.99)。[[exp229-idea3-fuse-sides-ensemble-nogo]] で
  「上積みは独立 run/seed 側」と切り分けた読みは正しかった。
- **ただし 2アーム proxy の blend Δ は wash**。★重要な一般則: **アームの分散削減は blend 改善を意味しない**
  — 独立ノイズを消すと σw は下がるが corr が上がり、凸ブレンドでは相殺しうる。
- deploy 用重み `warp_multiseed_bundle.pt`(S×5=15本, 推論コスト微小)は保存済。

---

# ★★★ 決着: 本線6アーム drop-in → 🔴 **deploy NO-GO**(`blend_dropin.py`)

WARP アームの実価値は**スタック全体からの脱相関**なので、本線 [[exp226]](pf/hgb/cnn/warp/pers/hmm)の
**deploy 重みを固定したまま warp アームだけ差し替え**(=[[exp222]] の「良アーム drop-in」、重み再最適はしない
=[[exp222]]/[[exp210]] で anti-transfer 確認済)。gate: 3変種すべて baseline を ref 値に完全再現 ✅。

| 変種 | baseline(warp=exp207)| multiseed warp | Δ |
|---|---|---|---|
| **safe**(本命)| **7.4325** ✅ref | 7.4661 | **+0.0336(悪化)** |
| **private**(honest CV最良=private期待)| **7.3798** ✅ref | 7.3977 | **+0.0179(悪化)** |
| balanced(warp厚)| **7.4179** ✅ref | 7.4106 | −0.0073(誤差内)|

**bootstrap(safe, B=3000): Δ mean +0.0354, CI[−0.004,+0.076], P(改善)=0.039** = 高い確信で悪化。

## 原因: warp の「スタックからの脱相関」が崩壊(全アームで ρ 上昇)

| warp vs | baseline | multiseed | Δρ |
|---|---|---|---|
| pf | 0.480 | 0.555 | +0.075 |
| hgb | 0.525 | 0.594 | +0.069 |
| cnn | 0.460 | 0.517 | +0.057 |
| **pers** | 0.613 | **0.743** | **+0.130** |
| hmm | 0.259 | 0.292 | +0.033 |

★機序: **seed 平均 = 縮約演算子 → アームが prior である persistence へ回帰する**(ρ_pers +0.13 が最大)。
- standalone は良くなる(run-noise が消える)= 10.894(−0.41, P=0.99)。
- **しかしスタックへの寄与は消える**: persistence 成分は既に pers アームが持っており、WARP が担っていたのは
  「独立でノイジーだが**自分の意見を commit する**誤差」だった。seed 平均はそれを狙い撃ちで殺す。

## ★★結論(プロジェクト全体に効く教訓)

- **案5 = standalone 有意勝ち(−0.41, P=0.99)だが deploy NO-GO**(本線 safe +0.034, P(改善)0.039)。
  本線は **exp226 のまま(warp=exp207)据え置きが最善**。
- ★**アームの分散削減はブレンド改善を意味しない — どころか有害でありうる**。「単体で強いアーム=ブレンドに
  良いアーム」の明確な反例。WARP アームの本線での価値は**精度でなく「独立してコミットする誤差」**。
- ★**以後、アーム改善は必ず本線 drop-in で検証する**(2アーム proxy でも不十分だった: proxy は wash と出たが
  本線では明確に悪化)。
- 図: `fig_idea5_full.png`(standalone/blend/帯別)、`fig_dropin.png`(本線 drop-in / ρ / bootstrap)。
  出力: `analysis.json` / `dropin.json`。
