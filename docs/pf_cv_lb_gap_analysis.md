# PF の CV↔LB ギャップ考察 — なぜ honest CV 11.08 が public LB 9.15 になるのか

> 対象: PF物理モデルNB(本番エンジン=PF-only, [exp011](../EXP/exp011/))。
> 実測: **フル773 honest pooled CV = 11.0791**(リーク排除, [exp012](../EXP/exp012/) で確定) / **public LB = 9.15**(提出実測)。
> 差 **LB − CV = −1.93ft**(LB が大幅に良い=楽観)。関連: [cv_lb_scores.md](cv_lb_scores.md), [exp012/README.md](../EXP/exp012/README.md)。
> 全数値の出典: `EXP/exp012/diagnostics_s128_full.csv`(773井 PF per-well SSE)+ well-bootstrap。
> ★**「PFにとって何が難ターゲットか」のメカニズム分解は [exp031](../EXP/exp031/)**(本稿§2/§4の重テールを
> 「GR尤度の非識別性(aliasing)× wander × 評価帯長」へ分解。LB<CV条件=壊滅井~1本/期待3本)。

---

## 0. 結論(先出し)

- **−1.93ft の差は「分布シフト」より前に、まず PF の per-well 誤差が極端な右裾(heavy tail)で、public が
  わずか ~52井の小標本だから**で大半が説明できる。PF は**少数の壊滅井(motion-lock)が pooled を支配**する
  (per-well RMSE 中央値5.63 なのに pooled 11.08、上位10井で全SSEの27%、上位40井で52%)。
- 52井を train から引く well-bootstrap では PF pooled は **median 10.66 / p05–p95 = 7.98–14.54** と激しく振れ、
  **9.15 はその ~21パーセンタイル** = 「やや恵まれたが普通にあり得る引き」。**特別な現象は要らない**。
- 分解: 11.08 →(小標本の一般的楽観)→ 52井 median 10.66(−0.42) →(この public が tail-light の幸運な引き)→ 9.15(−1.51)。
- **public 52井の何が原因か = (a) N が小さい × (b) PF誤差が右裾 → pooled が「壊滅井を引いたか」で決まり、
  典型~恵まれた引きは壊滅井を取りこぼして楽観値を出す**。flat persistence では起きにくい(下記§3)。
- **重要な実務含意**: **9.15 を信用しない**。private(~148井)の bootstrap は median 10.97 / [9.18, 12.99] で
  **CV 11.08 へ回帰**する。public の幸運は private では再現しない。**信頼すべきは 773 CV**。

---

## 1. 事実関係

| | 値 | 備考 |
|---|---|---|
| PF honest pooled CV (773井) | **11.0791** | リーク排除。flat persistence pooled=15.9099 が exp001 と一致→集計は公式773 CV と同一 |
| PF public LB (~52井) | **9.15** | 提出実測。本番は物理モデル不発火で 100% PF([exp009](../EXP/exp009/)) = apples-to-apples |
| **LB − CV** | **−1.93** | LB が大幅に良い |

参考(他手法の CV↔LB、[cv_lb_scores.md](cv_lb_scores.md)):

| 手法 | CV(773) | LB(52) | LB−CV | ギャップの符号と機序 |
|---|---|---|---|---|
| flat persistence | 15.91 | 15.88 | −0.03 | **≈一致**。坑井固有のwanderで誤差が安定転移 |
| offset spatial | 12.29 | 14.42 | **+2.13** | **CV楽観**(近傍利得が in-sample で膨張、test エッジで外挿失敗) |
| DWT cloud-plane | 9.98 | 9.59 | −0.39 | LBやや良(public易+GBDT坑井内完結)。「LB≒CV改善の半分」 |
| **PF ungated (exp011)** | **11.08** | **9.15** | **−1.93** | **LB大幅楽観**。重テール×小標本の sampling 効果 |
| **PF + global縮小 (exp012)** | **10.57** | **8.942** | **−1.63** | 同上(ゲートはtail縮めず)。LB=52井draw**26%ile**(exp011の21%ileと整合) |

→ **3手法で CV↔LB の関係が全く違う**。PF は最大の負ギャップで、機序は spatial(CV楽観)とも逆。
**exp012(8.942)は2点目の確証**: 縮小でCV/LB両改善するが重テール楽観の構造は不変、LBは再び ~25%ile の favorable draw。

---

## 2. 主因: PF誤差の重テール × 小標本(public 52井)

### 2.1 PF の per-well 誤差は極端な右裾
773井の per-well RMSE 分布(PF):

| 統計 | PF | flat pers |
|---|---|---|
| pooled RMSE(点重み) | **11.08** | 15.91 |
| per-well RMSE 中央値 | **5.63** | 10.67 |
| per-well RMSE 平均 | 7.96 | 12.81 |
| per-well RMSE 最大 | 56.62 | 70.64 |
| per-well **SSE 歪度** | **8.08** | 7.33 |

- **pooled(11.08) ≫ per-well 中央値(5.63)**。これは pooled が「評価点数×SSE」で集計され、**少数の壊滅井**
  ([exp012](../EXP/exp012/)の motion-lock 井 `52f1e77a`(28.6)/`f40cd091`(18.0) 等)に支配されるため。
- **裾の集中**: PF SSE の **上位10井=27% / 上位20井=38% / 上位40井=52% / 上位80井=65%**。
  → pooled の値は「**その標本に壊滅井が何本入ったか**」でほぼ決まる。

### 2.2 52井小標本では pooled が激しく振れ、典型は楽観
773井から **m井を非復元抽出**して pooled を 20,000 回計算(=「test≈train なら m井 LB はどうなるか」の代理):

| 標本 m | PF pooled median | mean | p05 | p25 | p95 |
|---|---|---|---|---|---|
| **52(public想定)** | **10.66** | 10.89 | 7.98 | 9.38 | **14.54** |
| 148(private想定) | 10.97 | 11.02 | 9.18 | 10.20 | 12.99 |
| 160(exp009/012 部分集合) | 10.98 | 11.02 | 9.28 | — | 12.88 |

- **52井 PF pooled の幅 p05–p95 = 7.98〜14.54 = 6.56ft**! 引き次第で別物。
- **実測 LB 9.15 は 52井 draw の ~21パーセンタイル** → 「やや恵まれた、しかし完全に通常範囲の引き」。
  分布シフトや異常を持ち出さなくても、**heavy tail × 小標本だけで 9.15 は自然に出る**。

### 2.3 ギャップの分解(−1.93ft)
```
full 773 CV               11.08
 └(小標本の一般的楽観: 右裾→52井medianはfull未満)→  52井 median 10.66   (−0.42)
   └(この public が tail-light の幸運な引き=21%ile)→  実測 LB    9.15    (−1.51)
```
**−1.93 の内訳 ≒ 「小標本一般の楽観 −0.42」+「この52井が特に当たり(壊滅井少)−1.51」。両方とも heavy tail が源泉。**

---

## 3. なぜ flat persistence は転移する(CV≈LB)のに PF はしないのか

- persistence も SSE 歪度 7.33 と裾は重いが、**実測 public 引きが ~56パーセンタイル(ほぼ中央)** に着地し、
  pooled の絶対水準(15.91)に対する裾の寄与割合が PF ほど支配的でない(per-well 中央値10.67 と pooled 15.91 の乖離が小さい)。
- **PF は「中央値5.63 → pooled 11.08」と裾が pooled をほぼ倍増させる**ので、標本ごとの裾の有無に pooled が桁違いに敏感。
- つまり **「persistence アンカーが CV↔LB で一致する」ことは PF の転移を保証しない**。これは [exp012](../EXP/exp012/) で
  「160井部分集合では persistence は773と一致したのに PF だけ 9.45⇄11.08 と乖離」した現象と**完全に同じ理屈**。
  → **重テール手法の honest CV は必ず全数773で測る**(CLAUDE.md の鉄則)。

---

## 4. public 52井の「分布」の何が効いているか(問いへの直接回答)

1. **N が小さい(~52)こと自体が主因**。PF の pooled は少数の壊滅井に支配されるので、標本サイズが小さいほど
   「壊滅井を引く/引かない」で大きく上下する(§2.2 の幅 6.56ft)。
2. **public が train 中央値より易しめ**(既存知見, std≈1.6)= PF文脈では「**motion-lock 壊滅井が少ない**坑井集合」。
   これが §2.3 の「favorable draw −1.51」の中身。壊滅井は GR が typewell範囲外/高NaN/急dip誤外挿で起きる(exp012)ので、
   public がそういう井を欠く配置だと PF だけ大きく得をする(persistence は壊滅しないので得幅が小さい)。
3. **(留保)真の分布シフトの可能性も排除はできない**が、§2.2 の通り **9.15 は train-like 母集団からの21%ile draw で
   十分説明でき、別分布を仮定する必要はない**(パーシモニー)。座標不可観測ゆえ断定不可([[rogii-exp010-edge-extrap]])。

> 前提: public/private 分割は **坑井単位(~52井/~148井)** という team の理解に基づく([cv_lb_scores.md](cv_lb_scores.md))。
> もし**点単位**(全test井から26%の点)なら各井が代表され裾の取りこぼしは起きず、§2 の説明は弱まり「test母集団が易」側に寄る。
> ただし 9.15 が 52井draw の21%ile にぴたり収まる整合性は、坑井単位分割の傍証。

---

## 5. 実務含意

- **public LB 9.15 を信用してハイパラ/採否を決めない**。これは 52井・重テールの **sampling 楽観**で、PF の真の実力は
  honest CV **11.08**。private(~148井)は **~10.5–11** へ回帰する公算大(§2.2 bootstrap median 10.97 / [9.18,12.99])。
- **PF は本線 cloud-plane(CV 9.98)に standalone では劣る**(11.08)。9.15 を見て「PFが最強」と判断するのは
  典型的な小標本トラップ。提出最良は依然 cloud-plane。
- ★**最終提出を public LB で選ぶな(実測確定)**: gated PF(exp012)は **public LB 8.942 で cloud-plane 9.587 に勝つ**が、
  これは重テール×52井の楽観。well-bootstrap の **private(~148井)予測: gated PF median 10.42 [8.71,12.46] / cloud-plane ~9.8**
  → **private では cloud-plane が勝つ公算**。public 順位は逆転の罠。**773 CV + private bootstrap で選ぶ**こと。
- **PF の使い道はアンサンブル多様性のみ**(GBDTと直交の逐次状態空間)。混ぜるなら裾(壊滅井)を縮める前処理
  (exp012 の global縮小 11.08→10.57、または信頼度に依らない頑健化)とセットで。
- 一般則として: **重テール手法は「per-well RMSE 中央値 ≪ pooled」を確認したら、LB(小標本)を絶対指標にしない**。
  bootstrap で LB が CV 母集団の何パーセンタイルかを必ず添える。

---

## 付録: 再現
```
EXP/exp008/.venv/bin/python  # 773 PF診断は EXP/exp012/diagnostics_s128_full.csv に既出
# well-bootstrap(52/148/160井, 非復元, 20000回)は本稿§2.2 のスクリプトで再現(exp012 セッションログ参照)
```
