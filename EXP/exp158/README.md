# exp158: AMCL augmentation（w_fast/w_slow 駆動のランダム粒子注入）を deployed PF に組込み — honest 773 検証

## 施策
縮退対策の一手として **AMCL augmentation（Augmented Monte Carlo Localization, Thrun/Burgard/Fox
"Probabilistic Robotics" Table 8.3）** を deployed PF（[exp011]/[exp135] の128-seed lik-PF）に実装。

測定尤度 `w_avg` の短期EMA `w_fast` と長期EMA `w_slow` を保持し、リサンプル時に各粒子を確率

    p_inject = max(0, 1 − w_fast/w_slow)

で**状態空間全体からの一様ランダム標本**に置き換える。直近尤度が長期平均を下回る（＝フィルタが
真の地層を見失って漂流中）と p_inject>0 となり、ランダム粒子が再配置されて回復を狙う。

**動機**: この機構は本コンペで実証済みのPF発散機序に理論的に噛み合う —
[[exp126-pf-divergence-rescue-selection-vs-gr]]（発散は早すぎる枝刈り、onset時点で真は雲内95%）/
[[exp151-nonfault-divergence-is-underdetermination-plus-motion]]（無断層発散＝過少決定＋一方向漂流）。
「真を雲に戻す」AMCL再配置がこの失敗に効くかを honest 773 で実測。

## 実装
- [amcl_pf_core.py](amcl_pf_core.py) — `run_pf_baseline`（exp135逐語＝サニティ錨）＋ `run_pf_amcl`（AMCL拡張）＋seedアンサンブル
- [run_amcl_cv.py](run_amcl_cv.py) — honest 773ハーネス（exp149構造踏襲・6並列・between/within＋**thin-tailスクリーン内蔵**）
- [test_bitexact.py](test_bitexact.py) / [sweep_smoke.py](sweep_smoke.py) / [analyze_plot.py](analyze_plot.py)
- 再現: `NWELLS=0 NSEEDS=64 ./run_cv.sh` → `analyze_plot.py`

### 本コンペPFへの移植で確定した設計
1. **状態空間の一様標本** = 型井TVT域 `[tw_tvt[0], tw_tvt[-1]]` 上の一様TVT → `pos=tvt+Z[i]`（位置＝失われた次元、
   dipはbuild拘束済 [[exp116-tvt-egfdl-z-identity]] → 注入rate `N(ir, inj_sigma_rate)`）。
2. **w_avg** = 既存 `avg_lk=(w·lk).sum()`（正規化前の平均重要度重み＝標準の増分エビデンス因子）。
3. EMAは毎step更新／注入はリサンプル時。`inj_thresh` で持続崩壊時のみ注入（GR雑音で `w_fast<w_slow` は約半数の
   ステップで成立するため）。2系統: `at`=n_eff発火時のみ（文字通り）/ `fc`=強制リサンプル併用（回復faithful）。

### 実装中に確定した2つの本質的修正（敵対的検証で発見）
- **(A) 読み出し汚染**: `res[i]` を注入後に計算 → 型井全域に一様注入したばかりの粒子（重み1/N）が即座に重み付き
  平均を汚染し good well まで `3.9→184ft` 破滅。**読み出しをリサンプル後・注入前に移動**（注入はpos/rateを次step以降の
  伝播にのみ反映＝AMCL本来のセマンティクス）。
- **(B) GR尤度の非一意性による悪注入の生存**【★核心】: ロボティクスではランダム姿勢はレーザースキャンと一致せず即死。
  本コンペは**GRが scale-free で多義**（[[exp090-gr-spectrum-is-scale-free-redbnoise]]/[[exp122-dgr-step-valley-non-unique]]）で、
  型井上のランダムTVTは**局所GRに偶然マッチして生き残り**、間違った地層へ事後分布を引きずる。
  さらに lik-アンサンブルが誤地層seedを**選好**（誤地層も高尤度を出す＝[[exp126-pf-divergence-rescue-selection-vs-gr]]/
  [[exp128-selection-capped-by-reference-blend-is-ceiling]]のGR選好問題）→ 注入は信号でなく**競合decoyの蘇生**。

### 検証（敵対的5レンズworkflow、全OK）
- **bit-exact**: `run_pf_amcl(inject=False)` ≡ `run_pf_baseline`、48ペアで **max|Δ|=0.000e+00**（disabled時にrng draw
  ゼロの厳密上位集合 → 測定Δは注入そのもの）。✅
- AMCL正準性(Table 8.3) / 読み出し修正 / leak-free（真値ev.TVTは採点のみ・坑井内オンライン・fold構造なし） /
  集計式（between²+within²=pooled²、thin-tailスクリーンをexp149既知データkde_heavyで反証検証） — **全OK**。✅

## 結果（honest 773, 64 seeds, same-split, sanity persist=15.9099✓ / baseline=11.008 ≈[[exp135]]11.079）

| motion | pooled | between | within | vs base | 発火井 | #改善/#悪化 |
|---|---|---|---|---|---|---|
| baseline | **11.008** | 8.379 | 7.139 | +0.000 | — | — |
| amcl_at05（n_eff時のみ, t0.5） | 34.336 | 22.78 | 25.69 | **+23.33** | 146 | 5 / 69 |
| amcl_fc05（強制, t0.5） | 33.135 | 20.31 | 26.18 | **+22.13** | 157 | 3 / 80 |
| amcl_fc03（強制, t0.3） | 60.672 | 41.22 | 44.52 | **+49.66** | 260 | 8 / 177 |

図: [amcl_result.png](amcl_result.png)。**パネルDが決定的** — 注入発火井（赤）は全て対角線の上＝悪化、
`base 5–10ft → amcl 100–400ft`、対角線の下（改善）は皆無。

### 機序の定量化（per-well, amcl_at05 例）
- **非発火井 627/773 は max|Δ|=0.0000**（＝完全にbaseline、bit-exact再確認）→ 全効果は発火146井に集中。
- **発火井は元々易井/中位**（base RMSE中央値 7.33ft、52井が<5ft）。注入は「正常井の一時的尤度低下」で発火。
- **注入がそれらを破滅させる**（AMCL RMSE中央値13.6→平均39.8、最大339ft、38井が>50ft）。
- **29井が `base<15ft → amcl>30ft` の純新規破滅**（fc03 では104井）。改善は5井・中央値1.5ftで既存難井のみ。
- ＝thin-tail（テール救済）ですらなく、**正常井に新規破滅をばら撒く全面破壊**（%gain@w5%=13% も「損害が元の
  worst5%でなく新規発生」を示す）。[[exp144-kitchen-sink-u2net-860]] の「汎化しない要素が新規破滅井を生む」と同型。

## 結論：🔴 score採用は強い NO-GO（thin-tailでなく全面破壊）

- **AMCLの一様注入は本コンペでは原理的に有害**。律速は [[exp135-simple-pf-per-well-distribution]] のような
  「縮退による多様性喪失」ではなく **観測(GR)の非一意性**。型井全域への大域再配置は、GR尤度が棄却できない
  **誤地層decoyを蘇生**し、lik-アンサンブルがそれを選好して正常井を破滅させる。ロボティクス（ランダム姿勢は
  低尤度で即死）と真逆の振る舞いで、AMCLの前提（観測が大域位置を一意に絞る）が本問題で成立しない。
- これは過去知見の収束点: [[exp126-pf-divergence-rescue-selection-vs-gr]]（救済可能でも62%はGR選好問題＝真を
  残しても尤度が選べない）/ [[exp128-selection-capped-by-reference-blend-is-ceiling]]（後から選ぶ価値関数NO-GO）/
  [[exp149-kde-proposal-pf-thin-tail]]（提案分布いじりは発散救出だがthin-tail非転移）。**PFの発散は「真が雲に
  無い」問題でなく「尤度が真を選べない」問題**ゆえ、雲を広げる系（注入・KDE提案・wide prior）は効かない。
- **「安全なAMCLは＝AMCLを切る（baseline）」**: 非発火井は完全にbaseline（max|Δ|=0）で、どの発火も net-harmful
  （at05 で悪化69 vs 改善5）。よって閾値を上げるほど発火が減り **baseline に上から漸近**するのみで、純改善する
  閾値帯は構造的に存在しない（sweep_smoke で t0.0→t0.7 を確認、t0.7≈base）。EMAパラメータをどう振っても「いつ
  発火するか」が変わるだけで、機序（decoy蘇生）は不変。

### 縮退対策として有効なもの／無効なものの整理
- 本PFは既に標準の縮退対策を内蔵（adaptiveリサンプル n_eff<0.5N / systematic / roughening RP,RR / 過程雑音）。
  これらは**局所**の多様性注入で安全。AMCLが足すのは**大域**一様注入で、非一意GR下では有害。
- 教訓: 縮退対策＝「多様性を足す」一般則は、観測が状態を一意識別できる問題でのみ正。本コンペは観測非一意ゆえ、
  多様性を足すほど誤同定が増える。レバーは依然 **直交特徴 likpf**（[[exp143-likpf-is-the-strong-feature]]）/
  直交blend（[[exp093-blend-orthogonality-ceiling]]）側で、PF standalone の改造ではない。

## 採否
🔴 **score NO-GO（強い: 全面破壊 +22〜+50ft）／ 機序は実証**。AMCL augmentation は honest 773 で baseline
11.008→34〜61 と破滅。本命（[[exp152-u2net-stack-diversity-blend]] stack⊕refined31 blend / U2Net arm）は不変。
副次の確定知見＝**観測非一意の問題では大域ランダム注入は縮退対策にならず有害**（PFの壁は多様性でなく尤度の選別力）。
