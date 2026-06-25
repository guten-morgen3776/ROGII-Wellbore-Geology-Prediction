# exp127 — 救済可能性の leak-free 事前判定 + 常時ビームの「残す/選ぶ」検証

## 動機(ユーザ依頼)

exp126 で PF の大外しは2種に分かれた: **救済可能(=選択/selection 問題, ~38%)** と
**救済不能(=GRが別地層を選好, ~62%)**。本 exp は:

1. **Part A**: 「救済可能か」を **leak-free に事前判定**できそうか検証。
   → できれば救済可能な井だけビームを厚くする(選択的ビーム)。
2. **Part B(できない場合=常時ビーム)**: 真の経路を
   - **(keep) どう候補に残すか** … 競合GRモードを保持する beam で真モードを残せるか
   - **(select) どう後から選ぶか** … 残した候補から真の経路を leak-free な価値関数で選べるか

## 方法

- `beam.py`:
  - `run_seeds()` = seed-ensemble をビームと見なす(各seed=保持された候補経路)。best-of-K(保持の天井)と
    各 leak-free 選択器(尤度加重 / 最大尤度 / 最滑らか / 最小逸脱 / consensus 等)。
  - `run_beam()` = モードキープ島ビュー(競合GRモードへ respawn)。※素朴版は粒子不足で追従劣化、
    本検証は実装非依存な GR-mode-rank(下記)で keep 可行性を測る。
- `analyze_keep_select.py`: exp126 ラベル付き big-miss 井で
  - **keep 可行性**: 発散後の各stepで真TVT近傍±25ft の GR尤度モードを列挙し **真の rank**(尤度順位)。
    rank=1=真が最強モード(MAP追従可) / rank=2-3=真は競合(beamで残せるが尤度選択は外す) / 真モード無し=GR選好で残せない。
  - **select 可行性**: best-of-K vs 各選択器(pooled RMSE)。
  - **Part A**: leak-free 特徴(GR競合 dominance/雲幅/loglik/seed不一致)で rescuable を LOO-CV 予測 → AUC。

## 結果(exp126 ラベル付き big-miss 73井; rescuable 28 / GR-pref 45)

### Part A — 救済可能性は leak-free に事前判定できない(fig d)
leak-free 特徴(seed間予測spread / 雲幅 / loglik平均・分散 / 逸脱 / persistence距離)で rescuable を予測:
- 単体特徴の in-sample AUC は全て **0.52–0.61**(最良 ll_std 0.61 / persist_dev 0.60)= ほぼ無情報。
- **LOO-CV AUC = logistic 0.39 / GBDT 0.49 ≈ ランダム**。rescuable と GR-pref は leak-free 特徴で重なる(fig d)。
- → **「ここは救えるからビームを厚く」という選択的判定は不可**。[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]
  /[[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]]/[[exp125-pf-cloud-concentration-asymmetric-confidence]]
  の「発散・救済は事前に読めない」と整合。**∴ 常時ビームが前提**。

### Part B-keep — 真パスを残すのは原理的に可能(fig b/c)
- **真TVT近傍(±25ft)で真は局所GR最強モード**: med dominance(最強局所モード尤度/真モード尤度)= **1.00, 100%の井**。
  → 真を別仮説として残せば**局所GR尤度では枝刈りされない**(枝を保護すれば生き残れる)。
- 独立seed(=現行アンサンブルの多様性)での保持は**部分的**: best-of-16-seed RMSE 中央 **11.8**(ensemble 20.8)、
  pooled mean **13.8 vs 21.4** = headroom ~7ft。多くの井で候補内に ensemble より良い経路が在る(fig b)。
  ※素朴な島ビーム(`run_beam`)は粒子不足で追従劣化=保持機構は専用MHT実装が要る(本検証は実装非依存に上記で示す)。

### Part B-select — ★これがボトルネック(fig a)
保持した候補(seed)から真に近い経路を **leak-free 価値関数で選べない**:

| 選択器(pooled mean RMSE) | RMSE |
|---|---|
| best-of-16(oracle上界=保持の天井) | **13.8** |
| 尤度加重(現行) | 21.4 |
| 最大尤度 seed | 21.7 |
| 最小逸脱 / 中央軌道 / 最滑らか | 21.4 / 25.1 / 28.2 |

- **どの leak-free 選択器も best-of-K(13.8)に遠く、現行尤度加重(21.4)並み**。
- 機序: **発散した経路は別地層のGRに良く合うので総尤度が高い** → 最大尤度選択は発散経路を選ぶ。
  滑らかさ・persistence近接・consensus も真と相関せず(発散seedが多数派になり中央/consensusも引っ張られる)。

## 結論

1. **Part A: 救済可能性の leak-free 事前判定は不可(AUC≈0.4–0.5)→ 常時ビームが必要**。
2. **Part B-keep(残す)は可能**: 真は局所GR最強モード(dominance≈1, 100%)で、**保護された別仮説として残せば
   局所GRで枝刈りされない**。候補内に良い経路は実在(best-of-K≪ensemble)。ただし独立seedだけでは部分的で、
   真モードを能動的に保護する**専用ビーム(MHT)実装**が要る。
3. **Part B-select(選ぶ)が真のボトルネック**: 残した候補から真経路を選ぶ **leak-free 価値関数が無い**。
   **総GR尤度は発散経路を選好**(別地層に良く合う)し、滑らかさ/persistence/consensus も効かない
   (best-of-K 13.8 に対し全選択器 21+)。
4. **次の研究対象=選択の価値関数**。要件: (a)総GR尤度を素直に使わない(発散経路を選ぶ罠), (b)外部・横断情報で
   真経路を識別 — 近傍井幾何([[exp075-feature-pruning-improves-rmse]])との整合 / level一貫性([[exp101-gr-pos-is-tvt-relabeled]]) /
   [[exp125-pf-cloud-concentration-asymmetric-confidence]] の confidence。これは PF単独・経路内尤度では届かない
   ([[exp126-pf-divergence-rescue-selection-vs-gr]] の「62%はGR選好」と同じ壁=likelihoodの外に出る必要)。

> 検証規模/注意: N=73(exp126ラベル)。best-of-K は独立16seed・200粒子(保持の下界近似)。dominance は真±25ft帯の
> 局所最強モード比(遠方の発散モードは帯外=「局所では真が強い/総尤度では発散が強い」が両立)。GR-mode rank は
> GRさざ波で汚れるため keep 判定は rank でなく dominance を採用([[exp090-gr-spectrum-is-scale-free-redbnoise]])。
