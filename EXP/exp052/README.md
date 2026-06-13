# exp052 — PF の予測精度とエイリアス性の関係

> 対象PF: [`EXP/exp023`](../exp023/README.md) / 前段: [`exp051`](../exp051/README.md)(エイリアス区間の定義・検出)
> 実装: [`analyze_relationship.py`](analyze_relationship.py)・[`figures.py`](figures.py)(5図)

## 問い

**PF の予測精度とエイリアス性の関係を調査する。** exp051 で「静的エイリアス区間指標は rmse_pf と非分離・seed_std だけが効く」と分かった。本 exp052 はその *関係そのもの* を 773井で正面から解剖する(全 leak-free, 真TVT は採点のみ)。

## 結論(verdict 🔬 機序解明・スコアレバー無)

**PF精度とエイリアスの関係を担うのは「静的多値度」ではなく「動的非識別性 seed_std」。エイリアスは*移動と組んで初めて*誤差に化け、その化けたものが seed_std。** 2つの直交軸で説明できる:

| 軸 | 変数 | rmse_pf(PF誤差) | gain(PF価値加算) | 役割 |
|---|---|---|---|---|
| **機会** | 正味移動 net_disp | +0.067(無関係) | **+0.407** | 移動が大=持続が外す=PFが取りに行ける余地 |
| **ハザード** | seed_std(動的非識別) | **+0.555** | −0.210 | 非識別が大=PFが取れない/誤る |
| (非ハザード) | alias_modes(静的多値) | −0.103 | +0.097 | **多値度自体は危険でない**(むしろ僅か逆) |
| (forward) | avg_loglik(GR適合) | −0.070 | −0.021 | **GR適合は精度と直交=逆問題がエイリアス** |

全て well-bootstrap 95%CI で符号確定(下記検証)。**static は危険でなく(CIで負 or 0跨ぎ)、dynamic だけが効く。**

> **一言**: 「エイリアスが多い井ほど PF が悪い」は **誤り**。静的な多対一の数は精度をほぼ決めない(むしろ多mode=GRが豊か=追える寄り)。効くのは「**この井の*移動*が、この井の GR 曖昧性のもとで、seed アンサンブルを発散/誤枝ロックさせるか**」という*動的*非識別性。エイリアスは*潜在ハザード*で、移動という*機会*に出会って初めて誤差に変わる。

---

## 1. 相関パノラマ([fig1](fig1_panorama.png))

773井, Spearman ρ:

- **静的エイリアス**(alias_modes/alias_frac/frac_in_zone/longest_zone/tw_gr_autocorr/danger): rmse_pf と \|ρ\|≤0.10、**むしろ僅か負**(alias_modes −0.103)。
- **動的エイリアス**(seed_std +0.555 / post_std_max +0.469 / eff_seeds −0.321): rmse_pf を**支配**。
- **GR適合** avg_loglik: −0.070 ≈ 0。
- **移動** net_disp: rmse_pf +0.067 だが **gain +0.407**・rmse_pers(持続誤差) **+0.585**。

→ **rmse_pf を最も決めるのは移動(+0.07)でなく seed_std(+0.555)。** 移動は「機会」(gain と持続誤差を駆動)、seed_std は「ハザード」。

## 2. 反直感的な「負」— 静的多値度はハザード指標でない

`alias_modes` vs rmse_pf = **−0.103**(CI[−0.173,−0.034] で負が頑健)。情報量2変数(tw_grad_band, tw_gr_std_band)統制でも −0.103 で**消えない**(単純交絡では説明されない)。`corr(alias_modes, tw_grad_band)=+0.271` = **多mode は GR が豊かな typewell の印**(=局所ランドマークが多く追いやすい)。要点は **静的多値度は危険指標ではない**こと。区間割合 frac_in_zone は **CI[−0.022,+0.116] で0を跨ぐ=真に無相関**(exp051 の非分離を CI で確定)。

## 3. 交互作用の本体 = 2x2 の符号反転([fig2](fig2_quad.png), [fig3](fig3_heatmap.png))

連続の乗法交互作用 `partial ρ(move×seed_std, gain)= −0.039`(弱)。本体は exp031 の 2x2(wander×stable)の**符号反転**:

| 象限 | n | 平均rmse_pf | 平均gain | PF有害率(gain<0) |
|---|---|---|---|---|
| 低wander×安定 | 219 | 5.38 | +1.53 | 24% |
| **低wander×不安定** | 168 | 8.94 | **−1.90** | **56%** |
| **高wander×安定** | 168 | 5.97 | **+12.80** | 4% |
| 高wander×不安定 | 218 | **11.34**(最悪) | +7.27 | 16% |

- **安定(低seed_std)なら PF は価値を出す**(gain +1.5〜+12.8)。**不安定なら価値が消え/有害化**。
- **低wander×不安定 = gain−1.90・56%が persistence に負ける**=動かない井で PF が**偽の動きを捏造**する最悪モード。
- **wander は「取りに行ける移動の量」を決める**(高wander×安定で gain+12.8=PFの真骨頂)。**最悪 rmse は高wander×不安定**(大移動を非識別で追えない)。
- [fig3](fig3_heatmap.png) 2D熱図がこれを連続で可視化: 横(移動=機会)で gain が緑(右下=大移動×安定で +17)、縦(seed_std=ハザード)で rmse_pf が暗(上ほど誤差大)。**左上(不動×不安定)=PF有害、右下(大移動×安定)=PF真骨頂。**

## 4. forward / inverse 分離([fig4](fig4_forward_inverse.png))

`corr(avg_loglik 'GRをどれだけ良く説明したか', rmse_pf)= −0.070` ≈ 0。**GR を前向きに良く合わせても TVT 精度は決まらない** = 逆問題がエイリアス(同じ GR 列が複数 TVT 軌跡に同程度に整合)。[exp037](../exp037/README.md) forward `r_true=0.71` ↔ 逆問題コイントスの井レベル版。対照に seed_std は +0.555。

## 5. 点レベルでも同じ([fig5](fig5_perpoint.png))

exp051 perpoint.npz(953,732点): `corr(seed-spread, |err|)=+0.54`(全体)。**点別でも精度を担うのは動的非識別(seed-spread)**で静的GR量でない。但し confident-but-wrong 尾では spread も盲目化(exp051)。

---

## 検証(adversarial)

- **well-bootstrap 95%CI(2000回)**: seed_std↔rmse_pf +0.555[.499,.611]・alias_modes↔rmse_pf −0.103[−.173,−.034](負頑健)・**frac_in_zone↔rmse_pf +0.049[−.022,+.116]=0跨ぎ(真に無)**・net_disp↔gain +0.407[.340,.474]・seed_std↔gain −0.210[−.275,−.141]・avg_loglik↔rmse_pf −0.070[−.140,−.001]。全主張で符号確定。
- **循環/非トートロジー**(seed_std は単なる誤差の言い換えでない): ①低seed_std井で rmse_pf>15ft が **25本**存在(=confident-but-wrong, spread≠error の存在証明) ②`corr(seed_std, rmse_pers)=+0.16`(低)=seed_std は一般難度proxyでなく**PF固有の非識別**(持続誤差はPF非依存) ③`corr(seed_std, gain)=−0.21`=「seed_std高→PFが価値を出せない」の実用的含意。
- **リーク規律**: 特徴(alias/seed_std/movement)は exp031/exp051 由来で leak-free。精度 target(rmse_pf/gain)は真TVTを採点のみに使用。

## なぜこうなるか(機序)

エイリアス(GR値→TVT多対一)は**潜在ハザード**。それが誤差に変わるには2条件: (a)地層が実際に**移動**する(動かなければ persistence が正解で曖昧さは無害) かつ (b)その井の GR 曖昧性が、その軌跡上で seed アンサンブルを**発散**させる/もっと悪く**誤枝に集団ロック**(CBW)させる。静的多値度はほぼ全井に遍在する(exp051)から**識別力を持たない**。識別するのは *移動×曖昧* の積が生む**動的非識別 seed_std**。⇒「精度↔エイリアス」の関係は **静的相関でなく、移動を条件とする動的な関係**。

## スコアレバーとして

🔬 機序解明・**新レバー無**。seed_std は既にゲート材料として枯れている([exp012](../exp012/README.md)/[exp015](../exp015/README.md)/[exp016](../exp016/README.md)/[exp041](../exp041/README.md): 縮小ramp は天井薄・[exp041](../exp041/README.md) gated で −0.222 が現状の絞り切り)。本 exp の価値は「**静的エイリアス指標を追うのは無駄**(ハザードでない)・効くのは動的非識別で、それも CBW 尾は届かない」を CI 付きで確定したこと。伸びしろは依然 PF 内部でなく**オフセット井の空間構造**([[rogii-key-lever-offset-well]])。

## ファイル

- [`analyze_relationship.py`](analyze_relationship.py) … 4部解析(相関パノラマ/負の正体/2x2交互作用/forward-inverse)。出力 `metrics_corr.csv`/`metrics_interaction.csv`/`merged_wells.csv`
- [`figures.py`](figures.py) … 5図
- fig1 相関パノラマ / fig2 2x2 / fig3 機会×ハザード2D熱図 / fig4 forward-inverse / fig5 per-point

## 関連

[exp051](../exp051/README.md)(エイリアス区間=定義可・検出可だが誤差を局在化せず) / [exp031](../exp031/README.md)(seed_std が PF難の主因・2x2 quad の出典) / [exp037](../exp037/README.md)(forward健全↔逆コイン) / [exp040](../exp040/README.md)(尤度温度署名=観測を弱く扱う)
