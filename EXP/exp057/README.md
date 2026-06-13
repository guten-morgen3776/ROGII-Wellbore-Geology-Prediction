# exp057 — typewell の TVT–Geology 関係 vs horizontal の TVT–Geology 関係

## 依頼

> typewell は今まで基本的に「GR マッチング → TVT」アプローチに使われてきたが、**地層面**ではどうなのか。
> typewell には GR・TVT・Geology が対応付けられている。この **typewell の TVT–Geology 関係**は、
> **horizontal の TVT–Geology 関係**とどういう関係にあるのかを調査せよ。

全 773 train 井で定量化。`exp057_analyze.py`(per-well 指標)→ `exp057_well.csv`、
`exp057_figs.py` / `exp057_fig3.py`(図・難易度相関)→ `exp057_report.txt` + fig1–6。

---

## まず押さえるデータ構造(これが結論を規定する)

| | train horizontal | train typewell | **test** horizontal | **test** typewell |
|---|---|---|---|---|
| 列 | MD,X,Y,Z, **6地層面(ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA)**, TVT(真値), GR, TVT_input | TVT, GR, **Geology** | MD,X,Y,Z,GR,TVT_input のみ | TVT,GR のみ |

- 6 地層面は **全 773 井で同一固定**(地域相関マーカ)。typewell の Geology は 0.5ft 毎にラベル付き、**6〜21 形成**(可変・より細かい)。
- ★ **「TVT→Geology」を担う両ソース(horizontal の 6 列 と typewell の Geology)は train にしか存在しない。**
  test horizontal に地層面は無く、test typewell に Geology は無い。→ この関係は **train でしか観測できない**。

---

## 結論(要約)

**horizontal の TVT–Geology 関係は、typewell の TVT–Geology 関係の「代数的コピー(ラベル)+ GR による不完全な独立確認(実体)」である。**

1. **ラベルは厳密に同一(コピー)。** 6 地層面は `form_f = TVT + Z − b_f` の**完全な恒等式**で、`b_f` は
   **typewell の地層 f 上端 TVT**。→ horizontal の「TVT→Geology」は typewell 柱状図を TVT 恒等式で移送した影で、
   **独立な地質情報をゼロしか持たない**。ただし 6 マーカに**粗視化**(typewell はより細かい)。
2. **実体(GR)は広く共有されるが完全一致ではない。** ラベルは循環なので独立検証は GR のみ。
   horizontal GR(TVT) は typewell GR(TVT) を **corr≈0.80(known)** で追い、**レベル差≈0**、しかし
   **深度マッチ GR-RMSE≈12** の残差を持つ。= typewell は良いが厳密でない地質モデル。残差=横不均質+GR エイリアス。
3. **評価ゾーンはほぼ常に 1 形成 = 最終 known 点と同じ形成(95%)。** = TVT がほぼ一定(persistence が効く)地質的理由そのもの。
4. **レバーにはならない(train-only)。** TVT→Geology の使える成分は **GR プロファイルだけ**で、それは PF/GR マッチが既に使い切っている。
   地層面そのものは test 不在 → 直接は使えない([[rogii-exp041-gated-combiner]] の「surface/tw_n_geol=train専用の幻」と一致)。

→ ユーザーの直感「地層面で見たらどうか」に対する答え:**地層面 = typewell 柱状図を TVT で写したコピーであり、
新しい独立情報ではない。typewell の TVT→Geology が運用で持つ実体は GR 柱状で、それは既存手法が使っている。**

---

## 詳細

### [A] ラベル移送 — horizontal の地層面は typewell 柱状図の代数コピー (fig1)

- 恒等式 `form_f = TVT + Z − b_f` の残差 std(6列の最大): **中央 0.0066 ft**(範囲 0.0057–0.0089)= 完全な丸め床。
  → 6 地層面は (TVT, Z, b_f) から**一意に決まる**。地層面は TVT の影で、それ自身に追加情報は無い([[rogii-formation-cols-provenance]] を全773で再確認)。
- 復元した `b̂_f = median(TVT+Z−form_f)` と **typewell の地層上端**の差: **95% が ≤0.5ft(=離散化床=完全一致)**。
  → 地層面の基準 `b_f` は**この井に割り当てられた typewell の Geology 上端そのもの**。
- ★ ただし **1.4% の井(11本)で差 >10ft、最大 115ft** = 地層面列と typewell Geology が**食い違う尾**
  (構造解釈モデルと typewell ラベルの不一致)。例 fa16d114(115ft), 78a4a386(88ft)。両ソースは常に同一ではない。
- 粗視化: typewell 形成数 `n_geol` は中央 6・最大 21(491井=6, 176井=7, 61井=10…)。
  6 地層面は**地域マーカの部分集合**。6 マーカが typewell に全在=97.0%(5在=22井, 4在=1井)。

### [C] GR による独立検証 — TVT 座標で地質は本当に共有されるか (fig2, fig3, fig5)

ラベルは循環なので、「geology が TVT の同じ関数か」を独立に測れるのは **GR だけ**(GR は test にも在る)。
横 GR を**真 TVT で深度合わせ**して typewell GR 柱状と比較:

| 指標 | 中央 | [5%,95%] | 意味 |
|---|---|---|---|
| corr(GR_h, GR_tw(TVT)) known | **0.81** | [0.63, 0.93] | 強く追従=地質は TVT 座標で広く共有 |
| corr known+eval | 0.76 | [0.55, 0.89] | |
| level bias median(GR_h−GR_tw) | **−0.71** | [−2.9, +0.7] | レベルはほぼ一致(横シフト小) |
| depth-match GR-RMSE | **11.9** | [8.0, 18.0] | =横不均質+GR エイリアスの残差 |

- **形成別 (fig3)**: 実際に掘る**貯留/ターゲット形成は移送がほぼ完璧** — ASTNU −0.2 / ASTNL +2.9 / EGFDU +0.7 / EGFDL −2.5 GR。
  ANCC だけ +17 GR と大きいが、これは**厚い ANCC キャップを horizontal が薄い一片しかサンプルしない**ことによる
  「全形成平均 vs 一片平均」のサンプリング差(深度マッチ bias は ~0)。→ **井が居る場所では typewell は忠実なモデル**。
- **低整合の尾 (fig5 下段)**: corr<0.4 の井では、horizontal がほぼ一定 TVT に居るのに GR が数十単位ばらつく
  = **同じ地質位置(TVT)で GR が横に変わる**様子を直視。これが GR→TVT 逆問題を頭打ちにするエイリアスの正体
  ([[rogii-exp031-pf-hardness]] / [[rogii-exp037-cheat-gr-transform]] / [[rogii-exp050-gr-change-viz]])。
- 計測上の注意: corr は横が縦に動くほど上がる(縦移動が信号)。confound は弱い(corr vs TVT幅 ρ=+0.17、
  低corr井の縦幅 750ft ≈ 全体 758ft)→ 低 corr は「平坦井」ではなく真に整合が悪い。
  深度マッチ RMSE は縦幅非依存(ρ=0.10)で頑健。

### [D] 評価ゾーンの地層占有 — なぜ persistence が強いか (fig4)

- 評価ゾーンが **1 形成のみ = 87.7%**、主要形成占有率 ≥0.9 = 91.7%。
- 評価ゾーン形成 = **最終 known 点の形成**(平均 **0.955**)。→ persistence は地質的に「同じ層に留まる」。
- 例外: **29 井で eval が別形成へ移る**(geosteering で層を出る)= persistence 不利の地質的候補。

### [E] 整合性は難易度を予測するか (fig6, Spearman ρ)

| 関係 | ρ | 解釈 |
|---|---|---|
| all_corr × persistence誤差 | −0.03 | ほぼ無 |
| all_corr × UK誤差 | −0.05 | ほぼ無 |
| all_corr × seed_std_max | −0.19 | 弱(GR整合悪→PF不安定) |
| all_rmse × seed_std_max | +0.20 | 弱(同上, 別符号) |
| **eval_same_as_lastknown × persistence誤差** | **−0.135** | 弱だが**地質的に正**(層を出ると persistence が外す) |
| eval_n_form × persistence誤差 | +0.129 | 弱(層またぎ多い→誤差大) |

→ 地質関係の信号は**難易度をわずかにしか予測しない=診断的でレバーでない**(既存知見と一貫)。
最も筋が良いのは「eval で層を出る井」だが、**test では eval の TVT/形成を知らないので leak-free に使えない**。

---

## レバー評価(なぜ新しい底上げにならないか)

1. **地層面 = TVT の恒等コピー** → それ自体に独立情報ゼロ。test 不在で直接利用も不可。
2. **typewell TVT→Geology の運用上の実体は GR 柱状** → これは PF/GR マッチが既に消費済み。
   独立確認で見えた残差(GR-RMSE≈12)は[[rogii-exp031-pf-hardness]]のエイリアス壁そのもので、回収不能側。
3. **持ち込めるかもしれない唯一の地質事前** = 「eval はほぼ確実に最終 known と同一形成」だが、
   それは **persistence が既に体現**している(占有率 95%)。形成境界をまたぐ 29 井を当てたいが、
   テスト時に「いつ層を出るか」は GR で観測不能([[rogii-exp050-gr-change-viz]] の WHICH-WAY 運用不能と同根)。

→ **🔴 地層面ベースの新レバー無し。** 本投稿は機序の確定(=地層面は typewell 柱状の影、運用実体は GR)で、
底上げは依然オフセット井空間([[rogii-key-lever-offset-well]])。

## 図
- fig1 ラベル移送(恒等式残差・b̂_f vs typewell 上端)
- fig2 GR 整合分布(corr・bias・depth-match RMSE)
- fig3 形成別 GR シグネチャ(typewell vs horizontal; ターゲット層は一致, ANCC はサンプリング差)
- fig4 評価ゾーンの地層占有(1形成率・占有率・最終known一致)
- fig5 GR_h(TVT) vs GR_tw(TVT) 重ね描き(高/低整合 各3井)
- fig6 整合性 vs 難易度 散布(seed_std / persistence / UK)
