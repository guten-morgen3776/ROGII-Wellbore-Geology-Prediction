# exp051 — GRエイリアス「区間」の定義・検出可能性の調査

> 対象PF: [`EXP/exp023`](../exp023/README.md)(公開NB physical-model-less の隠れ井エンジン)
> 実装: [`aliasing_zones.py`](aliasing_zones.py)(検出本体)・[`detectability.py`](detectability.py)(検出力検定)・[`figures.py`](figures.py)(6図)

## 問い(ユーザー)

このPFには GR エイリアス性(**GR値→TVT(層位)の写像が多対一** = 同じGR値が複数のTVTに対応, 非単調 typewell GR(TVT))がある。

1. **exp023 はそのエイリアスに対して何をしているのか?**(PF内部か出力後か)
2. **そもそもエイリアス性って検出できるのか?**
3. **「エイリアス区間」というものを定義できるか?**

## 結論(verdict 🔬 機序解明・スコアレバーではない)

1. **exp023 は区間を*検出していない*。** 全域で GR 尤度を弱く扱う **5つの soft 機構**(全て damping, detection でない)。区間の局在化・per-step ゲートは一切しない([§1](#1-exp023-はエイリアスに何をしているか--区間検出せず全域soft))。
2. **エイリアスの*曖昧さ*(区間)は検出できる・定義できる(テスト時計算可能)。** が ***間違っていること*(誤差)は GR から検出できない**。区間は普遍的に存在するが([fig3](fig3_prevalence.png))、**PF 誤差を局在化しない**。
3. 区間は操作的に定義可能(`alias_modes(i)≥2` の連続MD区間)。だが **per-well では非分離(exp031 の壁を再確認)**、**per-point では井内で誤差を予測しない**(within-well ρ≈+0.01)。唯一 PF 誤差を点別に追えるのは **seed-spread(+0.44 within-well)** だが、それは **confident-but-wrong 帯で構成上盲目**(+0.04)になり、そこを構造的検出器も埋められない。

> **一言**: エイリアス区間を「ここは曖昧」とは*テスト時に*指させる。だが「ここで*外している*」は指させない — 区間を曖昧にする当のエイリアスが、どの峰が正しいかを GR から不可知にするから。これが exp023 が区間検出を諦めて全域 soft + 慣性 + persistence で**ヘッジ**する理由そのもの。

---

## 1. exp023 はエイリアスに何をしているか — 区間検出せず全域soft

コード([exp023_cv.py](../exp023/exp023_cv.py))確定。5機構すべて「GR尤度を信用しすぎない」へ収束する **damping**(detection ではない):

| # | 機構 | 場所 | 効果 |
|---|---|---|---|
| 1 | 尤度の軟化 `gs=clip(std(GR_known−tw_GR),10,60)` で割る | PF内部・尤度([:93](../exp023/exp023_cv.py#L93),[:130](../exp023/exp023_cv.py#L130)) | 床10APIで良好井でも尖らせない=エイリアス枝を生かす |
| 2 | 外れ値cap `min(d²,600)` | PF内部・尤度([:131](../exp023/exp023_cv.py#L131)) | 1点の極端GRでアンサンブルが1枝に潰れるのを防ぐ |
| 3 | **慣性 `MOM=0.998`** + 微小プロセスノイズ | **PF内部・予測ステップ**([:123](../exp023/exp023_cv.py#L123)) | 軌道を連続化し多峰の中から運動整合な峰だけ残す=*慣性による許容*(検出でない)。**早期resampleで全粒子が誤枝にロックすると CBW を産む当の機構**でもある |
| 4 | シード尤度温度 softmax `exp(liks/scale)`, scale∈{3,5,8,12} | アンサンブル([:166](../exp023/exp023_cv.py#L166)) | 高温(scale12=10.95)が低温(scale3=11.20)・均等(pf_mean=11.52)に勝つ=「GRは弱情報・大半エイリアス」の定量署名(exp040) |
| 5 | persistence hold `(1−h)·pred+h·last_tvt` | **出力後**・selector([:272](../exp023/exp023_cv.py#L272)) | 井ごとに横引きへ引き戻す保険(井レベルのレジーム切替, 区間内ではない) |

→ **どこで GR が曖昧かを井内で局在化せず、per-MD-step でゲートもせず、seed_std も出さない。** 全部「全域で GR を信じない」。慣性(#3)は**予測=遷移モデル内部**(尤度の*前*)、persistence hold(#5)だけ**出力後**。

---

## 2 & 3. エイリアス区間の定義・検出可能性

### 定義(全て test-time 計算可能・leak-free。真TVTは採点のみ)

入力 = typewell(TVT,GR) と horizontal(MD,X,Y,Z,GR, 既知 `TVT_input`=anchor)。過去 exp031 は `alias_modes` を **eval帯GR中央値1個で全typewell照合**した **per-well スカラ**として定義し非分離だった。exp051 は **per-MD-step / 区間** へ精緻化:

- **Def A `alias_modes(i)`** — eval 各点で anchor±50ft 帯のうち `|GR_tw(tvt)−GR_obs_smooth(i)|<gs` を満たす**分離した帯(mode)の数**(exp037 `n_alias` の点別化)。区間 = `alias_modes(i)≥2` の連続MD区間。
- **Def B `sens(i)`** — 点 i の尤度で重み付けた局所 typewell 感度 `Σw·|GR_tw'(tvt)|`。低い=順写像SNR低(exp050連鎖律ゲート)。※実装の `frac_lowsens` は全井0で**不発・無情報**(`sens` 分布が井内一様で相対しきいが発火せず)。`danger` には連続値 `sens_rel` で配線。
- **Def C `spread(i)`** — 64-seed PF を実走した点別 seed 予測ばらつき(尤度加重)。エイリアスをPFが*実際に経験する*動的非識別性。真値不要(exp031 per_point_probe を4井→199井へ拡張)。
- **Def D `danger(i)`** — 合成 `alias_modes·mismatch/(sens_rel+0.3)`(`mismatch=|GR_obs−GR_tw(anchor)|/gs`)。「GRは何か言うが識別不能」=自信満々に誤分岐しやすいレジームの直接検出器(seed_std が逃す CBW 狙い)。

### prevalence — 区間は普遍的に存在するが集中([fig3](fig3_prevalence.png))

773井: `frac_in_zone`(modes≥2の点割合) **中央値0.135 / 平均0.28 / p90 0.81**、`frac_in_zone>0.5` の井 **24%**。最長連続エイリアス区間 **中央値101ft / 平均392ft / p90 706ft**。→ **検出・区間定義は可能**で、多くの井に長い連続区間ができる(右裾に集中)。[fig1](fig1_intuition.png)=1観測GRが帯内で複数TVTに合致する直観、[fig2](fig2_likelihood_heatmap.png)=各MDの尤度 L(TVT) の横縞=多峰。

### 検出力 per-well — 非分離(exp031 の壁を再確認)([fig4](fig4_perwell_detect.png))

全773井 join、rmse_pf 予測:

| 指標 | Spearman ρ | partial(\|seed_std,n,drift) | AUC_harm | AUC_CBW(harm内) |
|---|---|---|---|---|
| alias_modes_mean | +0.020 | +0.081 | 0.465 | 0.507 |
| frac_in_zone | +0.049 | +0.105 | 0.477 | 0.502 |
| longest_zone_ft | +0.050 | +0.090 | 0.498 | 0.465 |
| danger_mean | −0.041 | −0.013 | 0.466 | 0.453 |
| mismatch_mean | −0.072 | −0.064 | 0.474 | 0.471 |
| (exp031) tw_gr_autocorr | +0.016 | +0.037 | 0.550 | 0.521 |
| **seed_std_mean** | **+0.555** | — | **0.685** | **0.000** |

→ **区間量も旧スカラも \|ρ\|≤0.07・AUC≈0.5 で非分離**。唯一効くのは seed_std(+0.555)。`seed_std` の `AUC_CBW=0.000` は CBW を `seed_std<中央値` で定義した構成上の帰結=**seed_std は CBW に構成上盲目**(=区間検出器が超えれば勝ち)。

### 検出力 per-point + confident-but-wrong([fig5](fig5_perpoint_cbw.png), [fig6](fig6_interval_map.png))

953,732点(199井)。各検出器の vs `|err|` 相関:

| レジーム | 点数 | spread | alias_modes | danger |
|---|---|---|---|---|
| all | 953,732 | **+0.539** | −0.025 | −0.021 |
| tail \|err\|>8 | 396,137 | +0.121 | +0.003 | +0.017 |
| low-spread(自信あり) | 314,732 | +0.271 | +0.038 | +0.013 |
| **low-spread & \|err\|>8(CBW点)** | 47,377 | **−0.273** | **+0.184** | **+0.127** |

CBW帯で **spread が ρ=−0.273 に*反転*(自信ほど誤る)**、そこで構造量が*正*に転じる。low-spread帯で `|err|>8` を当てる **AUC: danger 0.583 > spread 0.533**。[fig6](fig6_interval_map.png)(efe96181=CBW最悪)が教科書例: MD2600以降、誤差(赤)~65ftに張り付くのに spread(青)~1ft。

**★ だが検証で消える(下記)** — この CBW帯 +0.127 は **between-well 産物**で、井内では局在化しない。

---

## 検証(adversarial)

1. **リーク規律クリーン**: 構造検出(`structural_per_point`)は typewell(TVT,GR)・水平観測GR・anchor(`TVT_input`)のみ使用。真の水平TVT `hw["TVT"]` は `pf_probe` の err 採点と例示図の真軌跡overlay のみ(検出に未配線, [監査](aliasing_zones.py#L248))。
2. **CBW帯 +0.127 は距離交絡でない**: `corr(err,dist)=+0.32`(誤差はRWで距離増大)だが `corr(danger,dist)=+0.024`、**partial(danger,err\|dist)=+0.126** で距離統制を生き残る。
3. **★ だが井内demeanで消える(決定打)**: 各井で danger/err を平均除去して pooled すると **within-well corr(danger,err)=+0.011**(alias_modes +0.056)。= +0.127 は「全体的にエイリアスが強い井は全体的に悪い」という **between-well 効果**で、**井内で*どの点が*誤るかは指せない**。
4. **正対照**: 同じ井内demeanで **spread=+0.440**(全点)= seed-spread は真の点別検出器。だが CBW帯では **+0.042 に崩壊**(=CBWの定義そのもの, spread盲目)。構造的検出器(danger +0.011)もそこを埋められない。

| 検出器 | within-well(全点) | within-well(CBW帯) | 解釈 |
|---|---|---|---|
| seed-spread | **+0.440** | +0.042 | 真の点別検出器・但しCBWで盲目 |
| danger(構造) | +0.025 | +0.011 | 井内で誤差を局在化しない |
| alias_modes | +0.008 | +0.056 | 同上 |

---

## なぜこうなるか(機序)

エイリアスが区間を曖昧にする = 同一GRに複数TVTが整合する。この**多値性自体は typewell+観測GRから計算でき(検出可)**、区間も定義できる。しかし「複数の峰のうち*どれが真か*」は **追加情報が無い限り GR からは不可知**(exp037: forward `r_true=0.71` 健全 ↔ 逆問題 方向正答0.54コイントス, exp040: level方向ほぼ不可観測)。confident-but-wrong 点(全粒子が誤枝にロック, MOM0.998慣性の副作用)は、あらゆる GR 由来の構造量で confident-and-right 点と**区別がつかない**。→ 区間検出は「ここは曖昧(=広く発火)」までで、「ここで外す」へ解像できない。これが exp023 が区間ゲートを採らず全域 soft + 慣性 + persistence でヘッジする合理性を裏付ける。

## スコアレバーとして

🔬 機序解明のみ・**レバーなし**。仮に弱い区間信号があっても、本線スタックは結合器不変性([exp034](../exp034/README.md)/[exp041](../exp041/README.md))・taming↔多様性([exp038](../exp038/README.md))・空間prior net悪化([exp039](../exp039/README.md))の壁があり、PF内部の再形成は realizable 寄与~0になりがち。伸びしろは依然 **オフセット井の空間構造**側(本線が当てている方向)。

## ファイル

- [`aliasing_zones.py`](aliasing_zones.py) … 検出本体(構造A/B/D 全773 + PF spread C サンプル199 + 例示)。出力 `zone_well.csv` / `perpoint.npz` / `examples.npz`
- [`detectability.py`](detectability.py) … 検出力検定(per-well partial-ρ・AUC, per-point CBW)。出力 `metrics_perwell.csv` / `metrics_perpoint.csv`
- [`figures.py`](figures.py) … 6図
- `run.log` … 実行ログ(構造0.2分 + PF 3.7分 = 計3.9分)

## 関連

[exp031](../exp031/README.md)(PF難=seed_std, alias静的スカラ非分離=本exp井レベルで再現・点レベルへ延伸) / [exp037](../exp037/README.md)(forward健全↔逆コイントス) / [exp040](../exp040/README.md)(SSM観測のlevel不可観測) / [exp050](../exp050/README.md)(GR*変化*の連鎖律=Def B感度の起源)
