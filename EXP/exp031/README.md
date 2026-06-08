# exp031 — 「PFにとって何が難ターゲットか」と LB<CV となる public 母集団の条件

> ★**続編: PF壊滅井の共通項を全データモダリティ横断で調査 → [common_factors.md](common_factors.md)**
> (26エージェント検証。確定共通項=①seed_std ②空間孤立 ③地質ブロック ④typewell細分層数 ⑤面粗さ。
> 「長い/動く/反転/面横断」は全て length・wander・baseline の交絡で追うな。下記§4の「aliasing」framingも
> common_factors.md §3/§5 で精緻化: 非識別性は静的GR指標では測れず PF の seed_std にのみ現れる。)


> 問い([docs/pf_cv_lb_gap_analysis.md](../../docs/pf_cv_lb_gap_analysis.md) への深掘り):
> 既存考察は「public は PF にとっての難ターゲットが少ないから LB(9.15) < CV(11.08)」とする。
> では **そもそも PF にとって何が「難」なのか**? offset_KNN は「近傍井が少ない=空間分布」で腑に落ちるが、
> PF の難しさは train/public で何が違うと楽観化するのか。[exp011](../exp011/) の PF 予測を解剖し、
> LB<CV になるための public 集団像を推定する。
>
> 材料: [exp012/diagnostics_s128_full.csv](../exp012/diagnostics_s128_full.csv)(773井, leak-free, 128-seed の
> per-well 観測量+採点用 SSE)。再実装は [analyze_pf_hardness.py](analyze_pf_hardness.py) /
> [per_point_probe.py](per_point_probe.py)。

---

## 0. 結論(先出し)

- **PF の難しさは offset_KNN とは全く別種**。offset_KNN 難 = 「**外部・空間**」(近傍井が疎)。
  PF 難 = 「**内部・信号**」= **GR 尤度が TVT 状態を一意に決められない(非識別性 / GR aliasing)**。
  これは「GR が無い/汚い」とは別物 — **GR レンジが広く欠損も少ない井でも PF は壊滅的に発散する**。
- 難ターゲットの正体は **2軸の積**:① **wander**(評価帯で TVT が実際に動く=persistence が難)× ② **PF 不安定**
  (seed 間で答えが割れる=GR尤度が状態を pin できない)。**両方 HI の井が pooled を支配する壊滅テール**。
- **観測可能な唯一の有効信号は `seed_std`(seedアンサンブル内の自己不一致)**(rho=+0.56)。
  GR適合度 `avg_loglik`・`gr_nan_frac`・`tw_gr_range`・`gs` は **rmse_pf とほぼ無相関**(|rho|≤0.07)。
- 点単位では難ターゲットの故障は **2サブモード**:**(a) ドリフト**(seeds が割れ続け、PS から離れるほど誤差が
  ランダムウォークで複利成長)/**(b) 確信的発散**(seeds が早期に**誤った GR ブランチ**へ収束→spread は 0 に戻るが
  誤差は巨大なまま固着=“confidently wrong”)。後者が seed_std で取りこぼされる最悪井。
- **LB<CV の条件**: pooled(11.08)は **top40 壊滅井(全SSEの52%)** に支配される。52井 draw の pooled は
  「**壊滅井を何本引いたか**」でほぼ決まる(0本→7.9 / 1本→9.2 / 3本→11.3 / 5本→13.1)。
  **実測 LB 9.15 = 壊滅井~1本(期待~3本)を引いた21%ile の幸運**。public が LB<CV になるには
  **「wanderHI×unstable 級の壊滅井を期待より~2本少なく含む tail-light な集団」**であればよい。
  private(~148井)は期待7.7本でテールを取りこぼせず **CV へ回帰**する。

---

## 1. なぜ offset_KNN の直感(近傍が少ない)が PF には効かないのか

| | offset_KNN | PF(本実験) |
|---|---|---|
| 難しさの源 | **外部・空間**: 近傍オフセット井の疎密(エッジ/飛地での外挿) | **内部・信号**: GR 尤度が TVT 状態を一意に決められない(非識別性) |
| 観測信号 | 近傍距離・凸包内外 | `seed_std`(PFアンサンブル内の自己不一致) |
| GR の有無で決まるか | — | **否**。GR があっても aliasing なら発散、無くても静かなら無傷 |
| 空間配置で決まるか | **是** | **否**(密クラスタ内の井でも GR aliasing なら壊滅しうる) |

PF は「水平井の GR 列を typewell の GR 縦プロファイルに**逐次マッチ**して TVT を追う」トラッカー。
近傍オフセット井は**一切使わない**(typewell と自井 GR だけ)。よって PF の難しさは空間分布ではなく、
**その井単独の「GR が深さを一意に教えてくれるか」**に尽きる。

---

## 2. 何が rmse_pf を説明するか —— GR適合は効かない、PF内部の不安定さが効く

[analyze_pf_hardness.py](analyze_pf_hardness.py) §1, Spearman(観測診断 → per-well rmse_pf):

| 信号 | rho | 種別 |
|---|---|---|
| **seed_std_mean** | **+0.555** | PF内部の不安定(非識別性) |
| seed_std_max | +0.506 | 〃 |
| post_std_max | +0.469 | 〃(事後spread) |
| eff_seeds | −0.321 | 〃(低い=1seed支配) |
| dev_max | +0.174 | PFの主張の強さ |
| ir_abs | +0.113 | 初期dip |
| **avg_loglik** | **−0.070** | ← **GR適合度(効かない)** |
| gr_nan_frac | +0.032 | ← **GR欠損(効かない)** |
| tw_gr_range | −0.036 | ← **typewell情報量(効かない)** |
| gs | +0.019 | ← GR残差スケール(効かない) |

→ **「GR が合うか/欠損か/typewell が情報豊富か」では PF の失敗をほぼ予測できない**。
効くのは **PF が自分自身と不一致になっているか**(seed_std / post_std / eff_seeds)。
これが「PF難 = GR が無い/汚い、ではなく **GR尤度が状態を一意に決められない(aliasing)**」の数値的根拠。
(注: `clip_frac` は 773井すべて 0 = typewell範囲外clipは発火せず、「clip でGR勾配消失」説も否定。)

---

## 3. 難ターゲットの構造 —— wander × instability の 2x2

[analyze_pf_hardness.py](analyze_pf_hardness.py) §2(分割: rmse_pers 中央10.67 / seed_std_mean 中央1.34):

| 象限 | n | medGain(pers−pf) | %PF負け | pooledPF | pooledPers | 解釈 |
|---|---:|---:|---:|---:|---:|---|
| wanderLO × stable | 219 | **+2.48** | 24% | 7.70 | 7.41 | TVT静か&PF確信 → PF≒persistence。**easy・安全** |
| wanderLO × unstable | 168 | **−0.87** | 56% | **10.40** | 7.46 | 静かなのにPFが動きを**捏造** → **純損害**(pers良いのに壊す) |
| wanderHI × stable | 168 | **+11.28** | 4% | 9.15 | 20.65 | TVT動く&PF**追従成功** → **PFの真骨頂**(誤差半減) |
| wanderHI × unstable | 218 | +6.88 | 16% | **14.85** | 21.29 | TVT動く&**追従失敗(発散)** → **壊滅テール**。pooled最悪 |

読み:
- **seed_std(=PF自己不一致)が勝敗の鍵**。同じ井の wander を所与として、不安定だと:
  - 静かな井では gain を +2.48 → **−0.87 に反転**(動かさなくていい井で動いて自爆)。
  - 動く井では gain を +11.28 → +6.88 に削り、pooled を 9.15 → **14.85 に倍化**(壊滅井の巣)。
- **wander は損害の増幅器**。非識別でも静かなら被害は限定、動く井で非識別だと発散して pooled を支配。
- だから **難ターゲット = wanderHI × unstable**。代表 `efe96181`(rmse_pf 55.6 vs pers 27.5, gain **−28**;
  ただし **tw_gr_range 96.6・gr_nan 0.17 = GRは良好**)→ GR欠損では説明できない発散の決定打。

---

## 4. 点単位メカニズム —— ドリフト vs 確信的発散([per_point_probe.py](per_point_probe.py))

各象限の代表井で PF を実走させ、評価点ごとに **seed-spread(真値不要の観測量)** と **|誤差|** を PS距離で追う:

| 井(象限) | rmse_pf / pers | PS距離での誤差成長(近→遠) | spread(近→遠) | 機序 |
|---|---|---|---|---|
| `1fdbba44`(LO×unstable) | 35.2 / 5.8 | 2.9→26→41→**49** | 1.7→…→3.8(育つ) | **(a) ドリフト**: seeds 割れ続け、誤差がRWで**複利成長** |
| `efe96181`(HI×unstable) | 55.6 / 27.5 | 31→57→63→**63** | 2.6→5.5→**0.6→0.4** | **(b) 確信的発散**: 早期に**誤ブランチ**へ収束、spread消えるが誤差固着 |
| `a959858c`(HI×stable) | **2.7** / 65.4 | 1.1→2.6→2.9→1.5 | 低位安定 | 大wanderを完璧追従(誤差ほぼ無し) |
| `ed6436d6`(LO×stable) | 0.7 / 1.6 | 横ばい~0.5 | ~0 | easy(PF≒persistence) |

- **共通**: 失敗井では **PS から離れるほど誤差が育つ**(潜在 dip-rate のRWが評価帯長 `n` で累積)。
  → **遠いターゲットほど PF には難しい**(成功井 `a959858c`/`ed6436d6` は遠くても横ばい)。
- **(a) ドリフト** `1fdbba44`: 点単位 corr(spread, err)=**+0.53**。seeds が一致せず誤差と spread が同時に成長
  = 観測可能な失敗。GR が動きを教えないのに PF が動きを捏造 → dead-reckoning。
- **(b) 確信的発散** `efe96181`: 点単位 corr=**−0.11**。seeds が早期に分岐(spread 5.5)→ 全 seed が**同じ誤った
  GRブランチ**へ resample 収束(spread 0.4)→ **“confidently wrong”**。**遅延 spread では捕まらない最悪モード**。
- 全プローブ点 corr(seed-spread, |err|)=**+0.42** → spread は概ね誤差を追うが、(b) が天井を作る。
  これが [exp012](../exp012/) で **seed_std ゲートの上積みが ~0** だった理由の点単位的説明
  (ドリフトは縮められるが確信的発散は seed_std が低く見え救えない)。

---

## 5. LB<CV の条件 —— public はどんな集団であるべきか([analyze_pf_hardness.py](analyze_pf_hardness.py) §3)

pooled(11.08)は **top40 壊滅井(全SSEの52%, ≒wanderHI×unstable)** に支配される。773→top40除去で pooled は
**11.08 → 7.94**。よって 52井 draw の pooled は **「壊滅井を何本引いたか」でほぼ決まる**(40000回 well-bootstrap):

| 52井draw中の壊滅井 | 出現率 | 平均 pooled |
|---:|---:|---:|
| 0本 | 5.7% | **7.90** |
| 1本 | 17.3% | **9.19** ← 実測 LB 9.15 はここ |
| 2本 | 25.6% | 10.27 |
| 3本(期待値2.69に最も近い) | 23.5% | **11.27 ≒ CV** |
| 4本 | 15.5% | 12.22 |
| ≥5本 | 12.3% | 13.1+ |

- 実測 **LB 9.15 = 52井 pooled 分布の 21%ile**(p05–p95 = 7.98–14.51)。
  **LB≤9.15 を出す draw は平均 壊滅井 1.01本(全体期待2.69本)**、75% が **壊滅井 ≤1本**。
- ⇒ **public が LB<CV になるための集団像**:
  **「wanderHI×unstable 級の壊滅井(GR尤度が aliasing する動く井)を、期待 ~3本より ~2本少なく含む tail-light な
  52井集団」**。GRが汚い井でも静か(wanderLO)なら pooled をさほど汚さないので、**避けるべきは“GRが非識別なまま
  大きく動く井”だけ**。これさえ取りこぼせば、たとえ平均的に難しい井が混じっても pooled は楽観値を出す。
- **private(~148井)は同じ壊滅井を期待 7.7本**含むため tail を取りこぼせず **pooled は CV(11.08)へ回帰**
  (well-bootstrap median 10.97 / [9.18, 12.99])。**public の幸運は private で再現しない**。

---

## 6. 含意(既存考察への上乗せ)

- [docs/pf_cv_lb_gap_analysis.md](../../docs/pf_cv_lb_gap_analysis.md) の「重テール×小標本」を**メカニズムまで分解**:
  重テールの正体は **GR尤度の非識別性(aliasing)× wander × 評価帯長** で生じる壊滅井であり、
  「motion-lock(flat GR で盲目飛行)」より広い — **GR が良好でも aliasing で確信的に発散する**(`efe96181`)。
- **PF難は事前に部分しか観測できない**: `seed_std` はドリフト型を捉えるが確信的発散型(最悪)を取りこぼす。
  → だから **public LB を信用してハイパラ/採否を決めてはいけない**(exp012 の結論を点単位で補強)。
- **offset_KNN と PF は難の軸が直交**(空間 vs 信号識別性)。アンサンブルで PF を混ぜる価値はこの直交性にあるが、
  壊滅テールは確信的発散ゆえ単純ゲートで消えない → 混ぜるなら **global縮小等の頑健化とセット**([exp012](../exp012/))。

## ファイル
| file | 役割 |
|---|---|
| [analyze_pf_hardness.py](analyze_pf_hardness.py) | per-well 解析: 相関 / 2x2象限 / 壊滅井bootstrap → `well_hardness.csv` |
| [per_point_probe.py](per_point_probe.py) | 代表井で PF 実走 → 点単位 spread/誤差 vs PS距離(`pp_*.csv`) |
| [well_hardness.csv](well_hardness.csv) | 773井に象限・toxicラベルを付した表(sse_pf降順) |
| `pp_*.csv` | 代表4井の点単位 dist/spread/err/perr |
