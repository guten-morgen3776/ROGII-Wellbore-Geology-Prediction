# exp039 — spatial-prior-PF (Stage-0 kill switch) ⇒ 🔴 NO-GO

## 施策

selector-PF([exp023](../exp023/README.md), spread3.0 単体10.368)の壊滅尾を、offset-UK-k4 の空間予測
`uk_tvt` を **広σ soft tiebreaker** として PF の GR尤度*内部*に乗算して救えるか — を最も安く決定的に検定。

設計の出所 = `rogii-exp023-selector-pf-improvement-design`(8アングル網羅設計+敵対検証で唯一生存した案)。
本線配備は selector-PF を [exp034](../exp034/README.md) lin2 stack(`last + 0.627·selPF + 0.707·UK`, CV8.618/LB9.221)の
**直交アーム**として使う点が肝。価値は単体精度でなく **selPF⊥UK の直交性**。

### 機構
PF 各ステップで GR尤度 `lk_gr` に空間項を乗算(`sigma=∞` で無効化=既存PF):
```
if sigma 有限:  lk *= exp(-0.5 · min( ((tvt_p - uk_tvt[i]) / sigma)², 50 ))
uk_tvt[i] = last_known_tvt + uk_delta[i]   # exp034_components.npz, ev行順に整列
```
**仮説**: 広σなら GR単峰の点で sharp な lk_gr が支配→空間項≈平坦乗数→軌道はGR駆動のまま(直交性保持)。
aliased な点でだけ空間項が正分岐へ質量を傾け、**リサンプル前に誤コミットを阻止**。

### 検定設計(3群 + 4ゲート)
- **TAIL**(40井): rmse_selector 上位 = 壊滅尾(priorの標的)。seed_stdで CBW(20)/drift(20) 層別。
- **CTRL**(15井): selPFが優秀 & UKに明確に勝つ井(最悪ケース。priorが壊してはいけない)。
- **RAND**(25井): 773からの一様乱択 = **典型body井**(PF≈UK)。人口レベルの net 効果を推定。
- gate: (i)TAIL下がる (ii)\|selPF−UK\|大のまま (iii)body維持 (iv)人口重み net_ΔSSE<0。

## 結果(64-seed, σ∈{8,12,16,25,40,∞}, 11分)

**正しさ**: σ=∞ が exp023 rmse_selector を **全80井 max\|Δ\|=0.0000 で bit再現**(エンジン正当性確証)。

| sigma | TAIL_RMSE | Δvs∞ | CBW | drift | mad\|sel−UK\| | CTRL_RMSE | Δvs∞ | RAND_RMSE | Δvs∞ |
|---|---|---|---|---|---|---|---|---|---|
| 8  | 21.98 | −9.01 | 21.57 | 22.38 | 2.95 | 6.55 | +4.82 | 11.39 | +3.07 |
| 12 | 22.02 | −8.97 | 21.63 | 22.40 | 3.18 | 6.54 | +4.81 | 11.41 | +3.09 |
| **16** | **21.84** | **−9.16** | 21.18 | 22.46 | 3.70 | 6.30 | +4.57 | 11.43 | +3.10 |
| 25 | 22.35 | −8.65 | 22.20 | 22.50 | 4.20 | 5.85 | +4.12 | 11.42 | +3.09 |
| 40 | 22.14 | −8.86 | 21.82 | 22.44 | 4.83 | 4.70 | +2.97 | 11.06 | +2.73 |
| ∞  | 30.99 | 0 | 29.91 | 32.02 | 16.43 | 1.73 | 0 | 8.32 | 0 |

**人口重み net(tail実測 + rand×29 を body proxy)**: net_ΔSSE = **+120〜+126M(全σ正)**、最広σ=40でも **+95M**。
→ 単体selPF は 10.37 → **~11.8 に悪化見込み**(total SSE 406M + net 122M)。図: `stage0_plot.png`。

### ゲート判定
- ✅ **GATE-i(尾は効く)**: TAIL −9.16(σ=16)。CBW(29.9→21.2)/drift(32.0→22.5)両サブモードとも改善。機構は本物。
- 🟡 **GATE-ii**: mad\|sel−UK\| 16.4→3.7(コピーではないが相当UK寄り)。
- 🔴 **GATE-iii(body)**: RAND +3.10 / CTRL +4.57 = 典型body も最悪ケースも有意に**悪化**。
- 🔴 **GATE-iv(net)**: 全σで net_ΔSSE 正。**body害が tail利得を圧倒**。

## 結論 🔴 NO-GO(無条件 spatial-prior は net で悪化)

priorは壊滅尾(人口5%)を −9ft救うが、**同じ機構が典型body井(人口95%)を +3ft害する**ため、SSE加重で
body害(+221M)が tail利得(−99M)を圧倒し net +122M。standalone 10.37→~11.8、stackも悪化方向。
GATE-iii/iv FAIL → **Stage-1 へ進めない**。

**提案の核心仮定が反証された**: 「広σ+sharp GR ⇒ body不変」は誤り。実GR尤度は decay 状に鋭くなく
(gs∈[10,60]の雑音)、毎ステップ数ft幅の粒子雲が残る。priorはそこに**UKへの系統的な微小バイアス**を与え、
井長×数千ステップで**複利的にUK面へドリフト**させる。body井ではPFが正しく追っていたGR分岐(粗いUKから~5-8ft離れる)
を引き剥がして誤差を注入。最広σ=40でも +2.7ft 残る。priorは「GR aliased→UK使え(稀, 救う)」と
「GRが正しくUKから離れた分岐を追えている(典型, 害す)」を**区別できず両方でUKに引く** = [exp038](../exp038/README.md)の
taming↔多様性トレードオフが、output-shrinkでなく **input-prior-drift** という別機構で再発(mad\|sel−UK\| 16→3.7 で
直交性も同時崩壊)。

**条件付きprior(救済策)も同じ論理で閉じる**: priorを「PFが不確実な点だけON」にするには *どこで* PFが誤るかの検出が要るが、
confident-but-wrong尾は seed_std 低で検出不能(exp031/012/015)、毎ステップ雲幅ゲートも body害の源(数ft雲)と分離できない。
**検出問題=情報理論的に解けない壁**を解かずに gate できない。→ NO-GO は頑健。

**含意**: 改善設計8アングルが全て閉じた。selector-PF は内部改善で realizable stack 余地なし。残る安全策は
spread3 衛生差替え(stack効果~0見込)のみ。GR内部レバーは exp031/033/036/037/038 の aliasing壁・taming壁で飽和。

### exp040(SSM構造解析)との収束 — 理論×実験の対
[exp040](../exp040/README.md) は exp023 PF が解くSSMを数理再構成し、独立に2点を結論:
①**GR観測の aliasing で level方向がほぼ不可観測**(§2.1-2.2: 尤度を信じる pf_scale_3 ほど悪化)=だから空間priorは
壊滅尾を −9ft 救える(GRが出せない level情報を注入するから);②**「解くべきSSM」の再定式化=offset井UKを
prior平均・分散に据え GR は弱いshape制約に**(§4.1)を理論的に推奨。**exp039 はその§4.1再定式化を実装・実測した**結果、
無条件 prior注入は body(95%)を害して net負 = **空間priorは PF潜在に注入するより、独立 stackアーム(offsetUK)として
post-hoc blend する現行 exp034 lin2 が最適**と実証。exp040 の「伸びしろは観測でなく空間prior側」+「天井 stack+0.06ft」
(§4.3, exp033)と完全整合 = 空間信号は既に offsetUK アームで飽和的に回収済み。

## ファイル
- `stage0.py` … spread3.0 selector-PF + spatial-prior + 3群4ゲート検定(σ=∞ bit再現assert付き)
- `stage0.log` … 実行ログ / `stage0_results.csv` … 井×σ別 per-well 結果 / `stage0_plot.png` … 図
- 改善設計の全体像は memory `rogii-exp023-selector-pf-improvement-design`
