# exp214 — なぜ「純GR WARP(exp204/207)」はそこそこ効くのか — モデル/特徴の比較調査

## 問い(ユーザ)

> exp207 の U2Net(WARP)は、単体ではほとんど意味をなさなかった GR 系統しか使っていないように見えるのに、
> そこそこ(~11.3ft)出せている。何が良かったのか? 過去にも GR を ML に入れる実験はやっていたはず。
> モデル・特徴の観点で比較調査せよ。

## ★重要な但し書き(実行状態)

**本 exp の中核実験(WARP 収束ablation)はユーザ指示で途中停止**。完了/未完は下記。結論のうち
**「モデルの観点」「歴史比較」は確定**、**「幾何 vs GR の収束時の取り分」は未確定(fold0 のみ)**。

| 実験 | 状態 |
|---|---|
| HGB point-wise ablation(同一自坑井 G/R/G+R) | ✅ 完了 `res_hgb.json` |
| 歴史的 GR-in-ML 構造化比較 + 自説の敵対検証(17エージェント workflow) | ✅ 完了 `history_comparison.md/json` |
| WARP 収束ablation(geom/gr/all_notw, 5-fold 100ep) | ⚠️ **geom fold0 のみ**(残り停止) |
| direct-delta(cumsum無)ablation | ❌ 未実行(停止) |

再開する場合: `./run_ablations.sh`(geom→gr→all_notw)+ `./run_direct.sh`(geom_direct)。各 ~2.5hr/config。

---

## 前提の訂正: WARP は「GR だけ」ではない

exp204/207 の WARP の入力・機構(コード実測):
- 入力 = **GR系 7ch**(hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd)
  + **自坑井の軌道幾何 8ch**(z_rel=Z−last_Z, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth)
  + **typewell ruler**(typewell の GR–TVT 曲線を cross-attention の key/value に)。
- target = **per-ft の dTVT 増分**を予測 → **last known TVT を起点に cumsum で積分**(初期重み微小化で
  初期予測≈persistence)。full-feature U2Net(exp140)・HGB(exp075/102)も **delta-from-last_tvt** は同じだが、
  **増分の cumsum 積分は WARP 固有**(exp140/075/102 は「単一 offset を直接回帰」)。

→ つまり「GR しか使っていない」は不正確で、**GR + 自坑井幾何 + typewell ruler** を、
**シーケンス CNN + 積分アンカー**という特殊な機構で使っている。

---

## 確定した所見①(モデルの観点): 同じ入力でも point-wise ML は無力 = 効いているのはアーキ

WARP と**完全に同一の自坑井特徴**を point-wise HGB(target=Δ from last_tvt, honest 773井 5-fold OOF,
`hgb_ablation.py`)に入れた結果:

| 入力 | point-wise HGB | sequence WARP |
|---|---|---|
| GR 7ch | **15.9977**(flat 15.91 より悪) | (収束計測は fold0 のみ) |
| 幾何 8ch | **14.8449** | 〃 |
| 全 15ch | **14.7443** | **11.31**(full+ruler, exp207) |

- **同じ z_rel/GR を渡しても HGB は flat(15.91)をほぼ超えられない**。**GR 単独は flat より悪化**。
- fold0 permutation importance: **z_rel=6.579 が突出、dxy=2.655、以下幾何。GR 全 7 本は ≤0.015**
  (最強 gr_env=0.015、生 hgr=0.0002)= exp075「GR系15本 importance≈0」を**同一自坑井特徴で独立再現**。
- ∴ **GR そのものは相変わらず point-wise では無力**。WARP が 11.3 に届くのは特徴ではなく
  **シーケンス文脈 + cumsum 積分アーキ**が同じ入力を活かすから。図 `figB_model_perspective.png`。

## 確定した所見②(歴史比較 + 敵対検証): 過去の GR-in-ML が天井だった理由と WARP の違い

構造化比較(`history_comparison.md`, exp002/073/075/078/083/088/101/102/029/129/140/143/153)より:

- **matching/registration(exp002/073/078/083/088)**: 自坑井 GR を typewell GR(TVT)へ剛体/DTW/PF で
  合わせる。**絶対 level が aliased**(dominance≈1.10)で corr(GR選択 level, 真 level)≈0.007–0.069。
  best standalone は **exp088 momentum grid-PF = 15.35ft**(persistence −0.56 のみ)、exp073 天井 13.43、
  free-level DTW は 20.55 で**逆に悪化**。
- ★**exp088 は WARP の最近縁**(速度状態 iⱼ=iⱼ₋₁+v = dTVT を PS から cumsum 積分)。**方向 corr +0.4 は取れるが
  幾何チャネルが無いため振幅が persistence へ潰れて 15.35 止まり** → **cumsum 積分パラメータ化"だけ"では GR を
  救済できない**。WARP が届くのは cumsum ではなく **−Z 幾何 + typewell registration** を併せ持つから。
- **point-wise HGB(exp075/102)**: last-known からの単一 offset 直接回帰。10.41 は **cross-well 近傍幾何**
  (tvt_dense50_d 0.219 / pf_ancc_delta 0.109 / geom_drift_o 0.017)由来で、**自坑井 GR は importance≈0**。
  → **自坑井のみの HGB は 14.7–16**(上表)。exp075 の 10.41 と WARP を比べるのは**不公平**(cross-well 前提)。

自説を敵対的に検証(5主張, 各独立 refuter)した結果:
- **C1「WARP は実質 GR を使わない/GR は依然 −0.4ft 程度」= 不支持(高)**。−0.42 は exp204 の **40ep(未収束,
  exp207 が撤回済)**の数字で、収束 11.3 に接ぎ木できない。→ **収束での取り分は要再測**(下記 fold0 参照)。
- **C2「anchor は WARP 固有でない」= 支持(中)**。ただし共通なのは last-known アンカリングのみ、**cumsum 積分は固有**。
- **C3「GR は原理的に level を出せない」= 不支持(高)**。exp143 で **likpf(128-seed GR マッチ PF)が
  between-well level を 0.80ft 回収**(−0.88 の 70%)。**raw 自坑井 GR 登録は不可だが、強力な GR マッチ・
  アンサンブルは部分回収可**。standalone GR 登録に限れば天井 12.8–13ft(exp078/073)は正しい。
- **C4「HGB 10.41 は cross-well 前提」= 支持(高)**、**C5「WARP の真価は PF 脱相関(−1.6)」= 支持(高)**。

## 未確定(⚠️ fold0 のみ, exp145 の単一fold罠): 収束時は GR がむしろ効く兆候

停止前に **geom-only(幾何8ch, GR無, ruler無)の fold0** だけ収束(100ep):

| fold0(169井, honest) | bestRAW | bestEMA |
|---|---|---|
| geom-only(GR 無) | **12.07** | 12.57 |
| full(15ch+ruler, exp207) | **9.38** | 9.59 |
| flat(fold0) | 14.27 | — |

- fold0 では **full が geom-only より raw で 2.69ft 良い** = **40ep の ruler 寄与 −0.42 と大きく矛盾**。
  → **収束させると GR(生ch + typewell registration)は幾何の上に大きく効く**兆候。当初の
  「幾何が主・GR は無視できる」という見立ては**収束時には成り立たない公算**。
- 機序の仮説(未検証): **point-wise では GR は独立点特徴=無力だが、WARP は GR を"typewell への
  シーケンス registration"として使える**(cross-attention = 学習された GR-TVT 登録)。registration は
  exp073 が示す「GR が唯一できる事(shape/level 合わせ ~1API)」で、これは point-wise ML には原理的に不可能。
  つまり **アーキが GR を"正しい使い方(登録)"で使えるようにしている**。
- ★ただし **単一 fold で判断してはいけない**(exp145/exp141 の鉄則)。**5-fold pooled(geom/gr/all_notw)を
  完了させて初めて「幾何 / 生GRch / ruler」の取り分を確定できる**。ここが停止で未完。

## 現時点の答え(ユーザの問いへ)

1. **「GR がついに効いた」のではなく、まず"モデル"が効いている**。同じ GR・自坑井幾何を point-wise ML に
   入れると 14.7–16(flat 未満〜同等)で、**GR importance は依然 ≈0**。WARP が 11.3 に届く差は、
   **シーケンス CNN + cumsum 積分アンカー + typewell cross-attention** という機構が、同じ入力を
   point-wise には不可能な形で活かすこと。
2. **幾何(特に z_rel=−Z の free wiggle と persistence アンカー)が土台**。exp088 が示す通り、
   cumsum 積分だけでは(幾何無しでは)15.35 止まりで、**−Z 幾何が効きの核**。
3. **GR の寄与は"registration として使えたときだけ"**。過去は GR を絶対測位(aliased, 天井12.8–13)や
   point 特徴(importance≈0)として使い無力だった。WARP は GR を **typewell への系列登録**として使い、
   これは fold0 の兆候では **収束時に幾何の上へさらに効く**(要 5-fold 確定)。likpf(exp143)が
   between-level を回収したのと同種の「強い GR マッチ」の一形態。
4. **standalone 11.3 は full-U2Net(10.18)/HGB+cross-well(10.41)/PF(10.72)より弱い**。WARP の存在価値は
   精度でなく **PF 族 corr 床0.88 を破る異手法脱相関(blend −1.6, P=1.0)**(exp204/207)。

## ファイル

- `hgb_ablation.py` → `res_hgb.json` … 同一自坑井 G/R/G+R を point-wise HGB(honest OOF)+ permutation importance。
- `train_ablation.py` … exp204 特徴キャッシュのチャネルを subset(geom/gr/all)して exp207 の train_fold で
  WARP を honest 5-fold 学習(`--direct` で cumsum 無)。重み保存先は exp214 に付替(exp207 を破壊しない)。
- `warp_direct.py` … cumsum 積分を外した WARP 変種(direct-delta)。
- `run_ablations.sh` / `run_direct.sh` … 収束ablation ランナ(**停止中・再開可**)。
- `make_figs.py` → `figA/B/C_*.png` … 帰属ラダー / モデル観点 / PF 脱相関(揃った分のみ)。
- `history_comparison.md/json` … 歴史的 GR-in-ML の構造化比較 + 敵対検証 verdict(workflow 出力)。

## 結論

- **モデルの観点(確定)**: WARP の そこそこ精度は **GR ではなくアーキ(sequence+積分+cross-attn)由来**。
  同一入力の point-wise HGB は無力(15.998/14.84/14.74, GR importance≈0=exp075 再現)。cumsum 単独も
  幾何無しでは 15.35(exp088)。
- **特徴の観点(半確定)**: 土台は **−Z 幾何 + persistence アンカー**。**GR は"registration として使えたときだけ"効く**。
  fold0 では収束時に GR が幾何の上へ +2.69ft 効く兆候があり、**当初の「GR は無視できる」は収束時には
  誤りの公算** → **5-fold pooled の完了が必要(停止で未確定)**。
- **価値の観点(確定)**: standalone は最弱。真価は **PF からの異手法脱相関(−1.6)**。
