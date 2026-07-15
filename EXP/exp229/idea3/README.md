# exp229 idea3 — fuse⊕sides マルチスケール推論アンサンブル(再学習ゼロ)

[[exp229]] 案3 の実施。exp207 raw WARP(15ch, `warp_raw_fold*.pt`)は deep supervision で
fuse と 6つの side を同一ターゲット(積分後 delta)に学習済みだが、推論は d_fuse しか使っていない
([warp_model.py](../../exp204/warp_model.py) の forward は d_sides も返すのに [predict_well](../../exp204/train_warp.py#L69) が捨てている)。
**既存重みのまま** fuse と sides の固定重み平均を推論時に取り、honest OOF CV と **PF残差相関の変化**を測る
(学習・特徴・機構は一切不変)。`eval_fuse_sides.py` 一発、MPS で全773井×5fold ≈9分。

## ★結論: 🔴 NO-GO(wash〜微負)。PF残差相関は動かない

- **ハーネス健全性ゲート合格**: fuse 単体 CV=**11.3089**(exp207 oof_raw と bit一致 maxΔ=9.6e-4=MPS backend差)、flat=15.9099✓。
- **side は全て fuse より僅かに悪く、相互に高相関**。fuse への平均は「わずかに悪い高相関メンバー」との平均=微劣化。
- **PF残差相関は実質不変**(0.3778 → primary 0.3781, Δ+0.0003)= **side は fuse が持つ以上の脱相関を一切運ばない**。
  → blend 価値も上がらない(blend Δ −1.586 vs baseline −1.596, 僅かに悪)。

### 各メンバー単体(CV / corr_PF)

| メンバー | CV | corr_PF |
|---|---|---|
| **fuse**(基準)| **11.3089** | 0.3778 |
| side1(最細)| 11.4187 | 0.3781 |
| side2 | 11.4119 | 0.3729 |
| side3 | 11.4515 | 0.3800 |
| side4 | 11.4934 | 0.3791 |
| side5 | 11.4645 | 0.3736 |
| side6(最粗)| 11.4646 | 0.3752 |

★ side は全て 11.41〜11.49(解像度勾配なし、finest も coarsest も同程度)で fuse より 0.1〜0.18 悪く、
corr_PF は全メンバー 0.373〜0.380 ≒ fuse と同一。= **側枝は fuse(=outconv による学習済み1×1結合)の構成要素そのもの**で、
新しい情報も脱相関も持たない。

### 固定重み combo(事前宣言)

| combo | CV | Δ vs fuse | corr_PF | Δcorr | PF×combo blend Δ |
|---|---|---|---|---|---|
| C0 fuse only(baseline)| 11.3089 | — | 0.3778 | — | −1.596 |
| **C1 mean{fuse,s1,s2}**(★primary)| 11.3218 | **+0.013** | 0.3781 | **+0.0003** | −1.586 |
| C2 mean{fuse,s1,s2,s3} | 11.3316 | +0.023 | 0.3794 | +0.0016 | −1.578 |
| C3 0.5·fuse+0.5·mean(sides)| 11.3264 | +0.018 | 0.3788 | +0.0010 | −1.582 |
| C4 mean(all 7)| 11.3459 | +0.037 | 0.3794 | +0.0016 | −1.571 |

**全 combo が fuse より悪化**(混ぜるほど悪い)、corr は全て +0.0016 以内でほぼ不動、blend も全て baseline 未満。

- **bootstrap** (primary vs fuse, B=3000): Δstandalone mean **+0.013** CI[−0.046,+0.074] **P(改善)0.339**(wash〜微負)、
  Δblend mean +0.010 CI[−0.017,+0.038] P0.257(wash〜微負)。
- **帯別**(primary vs fuse): 平坦寄り帯を僅かに改善([0,8) −0.085 / [8,12) −0.073)するが動く帯を悪化([12,18) +0.096 / [18+) +0.100)。
  案3が期待した「粗 side が平坦井の架空ステップを薄める」は**方向としては実在**(易帯 −0.08)だが微小で、動く帯の劣化に相殺される。

## なぜ効かないか

fuse = `outconv(cat[side1..side6])` = **6つの side 増分の学習済み1×1結合**。学習で最適化済みの結合(fuse)に対し、
個々の side は各々わずかに悪く・同一 U-Net trunk 由来で相互高相関。これらを平均しても「わずかに悪い高相関メンバーへの
平均回帰」であって、脱相関アンサンブルにならない。exp228/exp216 と同じ「易 vs 動くの帯別再配分」パターンだが、
本件は再配分すら微小(易帯 −0.08)。

## 含意

- 案3は**再学習ゼロで確定的にクローズ**(pooled 微負・corr 不変・blend 微負)。
- ★重要: **WARP のアンサンブル上積みは model 内部のマルチスケール側枝からは取れない**(fuse が既に汲み尽くしている)。
  分散削減の upside は独立 run/seed 側にある([[exp229]] 案5 multi-seed / 案4 snapshot)へ回すべき、という切り分けが得られた。
- 判断軸だった corr は 0.378 で不変=このアームの脱相関価値(blend −1.60)は side 合成では動かせない。

図: `fig_idea3.png`((a)メンバー単体CV /(b)combo CV×corr /(c)blend sweep /(d)帯別Δ)。
出力: `results.json` / `members_oof.npz`(7メンバー×773井OOF)/ `oof_primary.npz`。
