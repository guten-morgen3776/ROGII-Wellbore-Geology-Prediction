# exp015 — PF信頼度指標の発掘 & typewell近似の粗さ⇄スコア悪化の関係

> 問い(ユーザ): exp012 の `seed_std_mean` 以外に PF 信頼度として使える指標はあるか。
> 特に (A) raw gs(クリップ前)の分布、(B) known帯gs vs eval帯実残差の校正ドリフト、
> そして「typewell観測モデルの近似の粗さ」と「PFのスコア悪化」の関係を honest CV で検証する。

すべて **773井フル honest**(CLAUDE.md 鉄則)。集計確証: pooled PF=**11.0791**(memory 11.08一致)、
pooled PERS=**15.9099**(exp001 完全一致=公式CV同一)。

## ファイル
| file | 役割 |
|---|---|
| [build_coarseness.py](build_coarseness.py) | 各井の粗さ measures を計装し [diagnostics_s128_full.csv](../exp012/diagnostics_s128_full.csv) の PF/persistence スコアにマージ → `coarseness_master.csv` |
| [analyze.py](analyze.py) | オラクル上限・単一/2特徴ゲート・偏相関 |
| [harness.py](harness.py) | **honest ヤードスティック**(3分割×両方向 cross-applied gate)。`evaluate_feature` / `evaluate_combo` |
| `coarseness_master.csv` | 773井 × 全特徴(中間生成物) |
| feat_a1..a5.py / *_table.csv | workflow 発掘エージェントの特徴ビルダーと結果 |

## 主要結論

### 1. typewell近似の粗さは PF 信頼度として使えない(ユーザ問いへの直接回答)
- **(A) gs 分布**: PFが実際に使う `gs` は known帯GR欠損の `fillna(0)` で重度汚染(中央 **38.6**)。
  NaN除外の honest `gs_clean` 中央は **13.9**(<10 excellent 92井 / 10-18 大半 / >25 はわずか6井)。
  → PFは尤度を過剰フラット化(GRを必要以上に信用していない)。**だが pooled PF は gs 帯を跨いでほぼ平坦**
  (good 11.50 ≒ poor 11.65)→ マッチ良好度は PF 性能を分離しない。
- **(B) 校正ドリフト**: r(known gs_clean, eval_resid_std)=**0.42**(中程度)。`drift_std`=eval−known 中央 **−3.14**
  = typewell は eval帯(ラテラル)の方が known帯(ビルド区間)より**むしろ tight**。known→eval 悪化は **4%(31井)** の尾のみ。
  → 「known で校正したgsを eval に当てるのは危険」という懸念は概ね**棄却**。しかも drift は degradation を予測せず
  (Spearman 0.07/0.19)。
- **粗さ⇄悪化**: gs/eval_resid/drift の Spearman vs pf_loss ≈ 0、ゲート gain = **0.000**。
  支配因子は **`true_drift_max`(井が実際に動く量, Spearman pf_loss −0.61)**。
  PFが負けるのは「粗い井」でなく「**平坦な井**」(flat Q1: PERS 5.84 が PF 8.95 を圧倒、PFが運動ノイズを注入)。
  ただし true_drift_max は test時に観測不能(=予測したい答えそのもの)。

### 2. ゲートの天井は小さく、seed_std_max でほぼ飽和
- **オラクル上限**: pf-loses 187井を全て persistence に回しても pooled **8.98**(回復可能 **2.10ft のみ**)。
  超集中(上位10井で41%、50井で78%)。最大破綻井 `70e1788b` は rmse_pf=38 vs pers=7 だが **seed_std=0.89(低)**
  = **自信満々に誤る** → 信頼度指標では原理的に捕捉不能。これが gate 頭打ちの根因。
- **honest ゲート(hard-routing, 3分割)**:
  - `seed_std_max` honest **+0.18**(全分割正, min +0.158) / `seed_std_mean` honest **−0.055**
  - 粗さ系・2特徴ORゲートは全て honest ≤0(OR は過学習で増悪)
  - ⚠**この +0.18/−0.055 は raw PF への hard-routing の数値**。基準が誤り(raw 11.08)で、到達点 10.87 は
    exp012 の **global 縮小 10.55 に負ける**。正しい機構(shrinkage)での mean/max 厳密比較は **[exp016](../exp016/)** へ。
    exp012 は seed_std を採用しておらず(global 縮小 c=0.78 のみ)、shrinkage 機構なら max が mean を僅かに上回り
    両者とも global に honest +0.04〜0.07ft 上乗せ(微小・worst-fold で負)。

### 3. 新指標の発掘(workflow `pf-confidence-indicator-hunt`, 5families × 80+特徴)
**クリーン・ネガティブ: incumbent(seed_std_max +0.18)を超える/上乗せする観測指標はゼロ。**
| family | 最良単一 | in-sample | honest_mean | 判定 |
|---|---|---|---|---|
| known残差 時系列/品質 | a1_* | 0.00 | 0.00 | 全滅(in-sample正は過学習, honest_min −0.6〜−1.0) |
| TVT_input 運動学 | kin_dip_last | 0.054 | +0.055 | 6井の縁artifact(flat landing), 非一般化 |
| typewell 情報量 | tw_mean_local | 0.160 | +0.073 | honest_min −0.002 で不合格 |
| eval帯 GR/幾何 レジーム変化 | ev_gr_iqr | 0.157 | 0.00 | combo increment +0.05 だが min −0.01 で脆弱 |
| **PF診断 比/runaway** | **a5_margin** | 0.167 | **+0.114** | **2番手だが seed_std_max と冗長**(ρ−0.61, routed 68%重複, combo −0.27) |

`a5_margin = (dev_max − 2.5·(seed_std_max+post_std_mean))/last_tvt`(LOW=自信なく彷徨う→distrust)は
最も惜しいが、seed_std_max の弱い言い換えで上乗せ無し。

## 含意 / 次の一手
- **PF自己信頼度の発掘は打ち止め**: 天井 ~0.18ft、seed_std_max で飽和。粗さ系は死亡。
- 残る 2.10ft の大半は「自信満々に誤る」破綻井(低seed_std)に集中 → 自己信頼度では届かない。
- **本筋**: PF より独立に強い **空間オフセット井モデル(cloud-plane stack CV 9.98 [[rogii-exp007-nb-cloudplane]] vs PF 11.08)**
  へ回すこと。必要な信号は「PFが自分に自信があるか」でなく「**PF と独立予測器(spatial)の不一致**」。
  → 次exp: spatial の per-well 予測を本ハーネスに入れ、`|PF − spatial|` を disagreement gate として honest 検証。
- 小改善: exp012 の純 global 縮小(c=0.78, 10.55)に `seed_std_max` の shrink-ramp を足すと honest ~10.49
  (+0.068ft, 5/6 fold; mean は +0.042)。利得は微小で worst-fold 負なので勝ち井害と併せ採否判断。詳細 [exp016](../exp016/)。
