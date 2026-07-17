# exp251 — WARP の「幾何×GR シナジー」はどの機構が担うのか(アーキ4軸 ablation)

## 問い(ユーザ)

> exp207 の raw WARP が何で効くのかを exp239〜exp241 で分析し、「幾何と GR 波形の組み合わせをモデルが
> 捉えている」という結論が出た。では **それがモデルのどの機構から来るものなのか** を知りたい。
> WARP アーキを何段階かに分解して比較実験する。

## 位置づけ — exp239/240/241 との差別化

| exp | 測ったもの |
|---|---|
| exp214 | **何の情報が要るか**(特徴部分集合で再学習 / HGB permutation importance) |
| exp239 | **訓練済みネットが情報をどう処理するか**(occlusion・伝達関数・attention 可視化、再学習ゼロ) |
| exp241 | **その情報をフル活用しているか**(capacity 掃引 → 情報律速 CONFIRMED) |
| **exp251** | ★**どの構造パーツがそれを担うか**(機構を1つずつ潰して再学習し、除去コストを測る) |

exp239 は「幾何が GR を 1.54x 乗算ゲートする」ことを**訓練済み重みの入出力関係**として観測したが、
**その乗算がアーキのどのモジュールで実現されているか**は特定していない。WARP には乗算ゲートの候補が
複数ある(SAM の位置ゲート / CAM のチャネルゲート / cross-attn の Query 条件付け)。exp251 は各候補を
恒等に潰して再学習し、**除去コスト = その機構の寄与**として切り分ける。

## WARP アーキのパーツ整理(実装読み: exp204 warp_model.py + exp140 SCA_U2Net_Reg + exp207 学習枠)

| # | パーツ | 中身 |
|---|---|---|
| ① | 入力 | 水平坑井 (B,15,L) = GR系7ch(`hgr,gr_d1,gr_d2,gr_env,gr_sm5,gr_sm15,gr_lstd`) + 幾何系8ch(`z_rel,dzdmd,dxdmd,dydmd,md_since,frac,dxy,azimuth`) / 型井 ruler (B,192,2) = `tw_gr,tw_tvt_rel` / fold の train 井のみで z-score |
| ② | Typewell cross-attn | **Q=Linear(15→64) を正規化済み生入力から**(GR ch と幾何 ch の両方を見る)、K,V=Linear(2→64) を型井トークンから、MHA(d=64,heads=4) → Linear(64→8) を concat(バックボーン入力 23ch) |
| ③ | バックボーン(6段 U²-Net) | **RSU**(e1-e4/d1-d4, height 7/6/5/4: pool を伴う入れ子 U-Net) / **RSU4F**(e5/e6/d5: pool 無し dilation 1-8) / **SAM**(e1-e4: ch方向 max,avg→conv(k=7)→sigmoid を**乗算**=位置ゲート) / **CAM**(e5/e6: 長さ方向 max,avg→MLP→sigmoid を**乗算**=chゲート)。skip は SAM/CAM **適用後**(`e*c2`)が decoder へ、pool には**適用前**(`e*c1`)が流れる非対称構造 |
| ④ | マルチスケール出力ヘッド | side1-6(各段→1ch, 線形補間で L へ)+ outconv(1×1 で6本混合) |
| ⑤ | 増分積分ヘッド + 損失 | per-step 増分 `inc` → `cumsum` → `+last_tvt`。損失は**積分後 delta** の masked RMSE を fuse+6sides で合計(deep supervision)。persistence 初期化(outconv/side を std=1e-4)で初期増分≈0 |
| ⑥ | 学習枠 | random crop L_max=2560 / AdamW(lr 1e-3, wd 1e-4) / cosine / grad clip 1.0 / batch 8 / 100ep(exp207 で唯一の実レバー)/ MPS |

## 実験設計(ユーザ指示)

**4軸すべて再学習。fold0 のみ・100ep で pooled TVT RMSE を算出。ざっくり比較でよい。**

| arm | 潰す機構 | 問い |
|---|---|---|
| `base` | (なし) | 基準 |
| `no_sam` | USAE(e1-e4)の SAM を恒等に | **位置ゲート**が幾何×GR の乗算を担うか(最有力候補) |
| `no_cam` | UCAE(e5/e6)の CAM を恒等に | 深層の**チャネル選択**が担うか |
| `q_gr` | cross-attn の Query を GR ch(0-6)のみに | attention 自体が**幾何条件付き**か |
| `q_geom` | cross-attn の Query を 幾何 ch(7-14)のみに | 同上(逆側) |
| `flat_rsu` | RSU(e1-e4,d1-d4)の入れ子 U-Net を平坦 dilated 列に | **RSU 内部の階層**が必要か(外側 U2Net の pooling 階層は維持=exp205/206 の backbone 差替とは別軸) |

- `q_gr`/`q_geom` は **Query のみ**制限し、バックボーン入力の 15ch concat は不変 → 「attention の条件付けが幾何を要するか」に絞られる。
- `flat_rsu` は conv 本数を RSU と同数(2×height)に揃え、dilation を 1,2,4,…,32 と指数増加させて受容野も概ね合わせた
  → 差分は**入れ子(マルチスケール skip)の有無**に絞られる。RSU4F(e5/e6/d5)は元から pool 無しなので対象外。

## 共有基盤(★検証済み)

- [ablation_model.py](ablation_model.py) … `AblationWARP`(フラグ可変版)。**default = exp204 WARP_U2Net と構造一致**。
- [verify_equiv.py](verify_equiv.py) … 健全性ゲート。**実行結果:**
  - `[1]` state_dict の key/shape が **824 keys 完全一致**(params=409,981)
  - `[2]` exp207 の `warp_raw_fold0.pt` を `strict=True` でロード → exp204 WARP_U2Net と**出力 bit 一致(max|d|=0)**
  - `[3]` パラメータ数: base 409,981 / no_sam 406,141(99.1%) / no_cam 408,821(99.7%) / q_gr 409,469(99.9%) /
    q_geom 409,533(99.9%) / flat_rsu 363,901(88.8%)
- [train_ablation.py](train_ablation.py) … exp204 の訓練枠(特徴 cache・recovered_fold・正規化・crop・
  AdamW+cosine・DS 損失・persistence 初期化・seed 49・MPS)を import 流用し、**モデルだけ差し替える clean A/B**。
- **集計健全性**: 773井 flat persistence = **15.9099**(exp001 と一致)/ fold0 flat = 14.2705。
- **★訓練枠の bit 一致再現**: base の ep001 が `loss=147.696 / val=14.8914` で **exp207 のログ(fold0 ep01
  val_raw=14.8914, loss=147.696)と完全一致** → 訓練経路が exp204/207 と同一であることの確証。

## ★結果の読み方の注意(必読)

- **fold0 単一・1seed のざっくり比較**。ユーザ指示通り「ちゃんとした精度検証ではない」位置づけ。
  [[exp145]] の「単一fold比較の罠」(fold0 だけの差は full 再学習で消えることがある)が効くので、
  **採否の決定には使わない**。機構の寄与に当たりを付けるのが目的。
- **base の絶対値も fold0 val であって honest OOF ではない**(exp207 raw honest OOF=11.3089 とは別物)。
  比較は **base との差分**だけで行う。
- `flat_rsu` のみパラメータが 11% 減る。ただし [[exp241]] で **capacity 非レバー(INFO_LIMITED)** が
  確定しているので、パラメータ数差による交絡は薄いと解釈してよい。

## ★主指標の選び方(結果を読む前に必読)

当初の想定は「100ep 中の best val」だったが、**学習曲線が epoch 間で 9.4〜15ft と激しく振動**していた
(下図左の薄線)。`best` = **ノイズ列の最小値 = 選択バイアス**であり、**振動が大きいアームほど不当に良く出る**。
実例: `flat_rsu` は best 9.706(good に見える)だが終盤20ep平均は 11.343(最下位)、epoch 間 sd=1.268(他は 0.23-0.4)。
これは [[exp210]] の「best-over-50 は CV 最良だが LB 最悪」と同型の罠。

→ **主指標 = 終盤20ep の平均(last20avg)**。`best` は参考値として併記のみ。

## 結果(fold0, 100ep, 6アーム, 計80分)

![ablation](exp251_ablation.png)

| arm | params | **last20avg** | **Δbase(主)** | best | Δbest(参考) | tail sd |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 409,981 | **10.130** | +0.000 | 9.383 | +0.000 | 0.293 |
| `no_sam` | 406,141 | **9.725** | **−0.405** | 9.398 | +0.015 | 0.231 |
| `no_cam` | 408,821 | **11.255** | **+1.126** | 9.848 | +0.465 | 0.616 |
| `q_gr` | 409,469 | **10.121** | **−0.009** | 9.682 | +0.299 | 0.390 |
| `q_geom` | 409,533 | **11.249** | **+1.119** | 10.474 | +1.091 | 0.402 |
| `flat_rsu` | 363,901 | **11.343** | **+1.214** | 9.706 | +0.323 | 1.268 |

(fold0 flat persistence = 14.2705 / 773井 flat = 15.9099 で集計健全)

### ★本題への回答 — 「幾何×GR の乗算ゲート」はどの機構にあるか

**A: 事前の最有力候補だった SAM(位置ゲート)でも cross-attn の幾何条件付けでもない。両方とも REFUTED。**

1. **SAM(位置ゲート)は不要 — 除去コスト −0.405(むしろ改善)**。★最有力候補が明確に外れた。
   `best` でも +0.015 でほぼゼロ、終盤20ep では base より**良い**(no_sam の tail sd=0.231 は全アーム最小=最も安定)。
   exp239 が観測した「幾何が GR を 1.54x 乗算ゲートする」現象は、**SAM という明示的な位置ゲート機構に
   実装されているのではない**。ここは削れる(むしろ削ったほうが安定する)可能性がある。
2. **cross-attn は「GR キーの ruler 参照」であって幾何条件付けではない — `q_gr` は wash(−0.009)、
   `q_geom` は大幅悪化(+1.119)**。Query から**幾何を落としても無害**、逆に **GR を落とすと壊れる**。
   → 型井 attention の役割は「今の GR 波形に似た型井の場所を引く」GR キー照合であり、
   **幾何で attention を条件付ける必要は無い**。exp239 の B2(attention は diffuse)とも整合。
3. **残った担い手は CAM(+1.126)と RSU の入れ子(+1.214)**。すなわち幾何×GR の相互作用は、
   **明示的な attention/ゲートモジュールではなく、conv スタック内部(最大受容野でのチャネルゲート +
   マルチスケール入れ子)に分散実装**されている。★ただしこれは**消去法による推論**であって、
   「CAM が乗算ゲートそのものだ」と測ったわけではない(no_cam/flat_rsu の悪化が幾何×GR 固有か、
   単なる最適化・容量の劣化かは本実験では分離できない)。
4. **`flat_rsu` の悪化は主に最適化安定性**。ep1 で loss=711/val=66.6 と発散し、終盤も sd=1.268 と暴れる
   (base の 4.3倍)。入れ子 U-Net は精度の床というより**学習の安定化**に効いている。受容野は
   dilation 1→32 で概ね揃えてあるので、差分は「入れ子(マルチスケール skip)の有無」に帰属する。

## 結論

- **★SAM は非レバー(削除可・むしろ安定化)**。exp239 の乗算ゲートの座ではない。
- **★cross-attn は GR キーの ruler 参照**。Query の幾何は不要(`q_gr` wash)、GR は必須(`q_geom` +1.12)。
- **幾何×GR シナジーは明示的ゲート機構に局在せず、conv スタック(CAM + RSU 入れ子)に分散**(消去法)。
- **RSU 入れ子の価値は精度でなく最適化安定性**。
- exp241 の情報律速(INFO_LIMITED)と整合的: どの機構も **base を大きく上回らない**(最良の no_sam ですら
  −0.405 で、これも 1seed のノイズ幅に近い)。**アーキ側に大きな上積みは見えない**。

---

## 追試: `no_sam` の 5-fold honest OOF(raw / EMA)★fold0 の −0.405 は生き残らず

**ユーザ依頼**: 「no_sam については一応 5foldCV を見たい。raw だけでなく EMA をかけた方が損失曲線が
滑らかになるので実力の見極めには適している気がする」

- **EMA の位置づけ = 測定器**(性能向上手段ではない)。[[exp207-ema-nonlever-and-undertraining]] で EMA 自体は
  非レバー(EMA OOF 11.4567 > raw 11.3089 = むしろ悪い)と確定済。ここでは「重み平均で val 曲線を平滑化 →
  best-over-epochs の選択バイアスを減らす」目的で使う。
- **base は再学習せず exp207 の 5-fold を対照に流用**。根拠 = 本 exp の base 経路が exp207 と bit 一致
  (① fold0 `best_raw=9.383370678…` が exp207 記録値と **10桁一致** ② [train_5fold_ema.py](train_5fold_ema.py) の
  smoke で ep001 が `loss=147.696 / val_ema=14.2711 / val_raw=14.8914` と **EMA 値まで exp207 ログと一致**)。
- [train_5fold_ema.py](train_5fold_ema.py)(no_sam 5-fold 100ep decay0.999, 96分)/
  [compare_5fold.py](compare_5fold.py)(井単位 対応ブートストラップ B=4000, exp207 の per-well OOF npz を流用)。

![no_sam 5fold](exp251_no_sam_5fold.png)

| 指標 | base | no_sam | Δ | 95%CI | P(no_sam<base) |
|---|---:|---:|---:|---:|---:|
| **raw(best)** | 11.3089 | 11.1649 | **−0.144** | [−0.505, +0.232] | **0.771** |
| **EMA(best)** | 11.4567 | 11.3813 | **−0.075** | [−0.398, +0.268] | **0.693** |
| EMA(final, 選択なし) | (記録なし) | 11.4081 | — | — | — |

**fold 別 Δ(no_sam − base)**

| | fold0 | fold1 | fold2 | fold3 | fold4 | 改善数 |
|---|---:|---:|---:|---:|---:|---:|
| raw | +0.015 | **+0.539** | −0.366 | **−0.725** | +0.198 | 2/5 |
| EMA | +0.003 | +0.218 | +0.036 | **−0.535** | +0.044 | **1/5** |

### ★結論: SAM は「非レバー」— 除去は無料(改善でも悪化でもない)

- **fold0 の −0.405 は再現しなかった**。5-fold では raw −0.144 / EMA −0.075 に縮み、**95%CI は両方とも 0 を跨ぐ**
  (P=0.771 / 0.693 = 有意水準に届かない)。[[exp145]] の**単一fold比較の罠の典型例**。
- **fold 別の符号がバラバラ**(raw で改善 2/5、EMA では **改善 1/5**)。pooled の見かけ上の利得は
  **ほぼ fold3 単独**(raw −0.725 / EMA −0.535)が稼いでおり、fold1 は逆に +0.539 悪化。
  → **一貫した効果は無い**。
- **★ユーザの読み(EMA の方が実力の見極めに適する)は正しく機能した**: EMA で平滑化すると Δ は
  −0.144 → **−0.075 へさらに縮み**、改善 fold も 2/5 → **1/5** に減る。**raw の −0.144 すら
  best-over-epochs の選択バイアスの残りかす**だった、と EMA が示した。
- ただし **exp251 本体の「SAM 除去は無コスト」という結論は変わらない**(むしろ強化)。SAM は
  幾何×GR の乗算ゲートの座ではなく、**あっても無くても同じ dead weight**(3,840 params)。
  「−0.405 の改善」だけが幻で、「非レバー」は 5-fold で確定した。

## ★この結果の限界(採否には使えない)

- **fold0 単一・1seed・seed error bar 無し**([[exp145]] 単一fold比較の罠 / [[exp229-idea5-multiseed-is-real-lever]]
  で WARP の seed 間 ρ=0.768 = seed 分散は実在)。**±0.4 程度の差(no_sam, q_gr)は seed ノイズと区別できない**。
  一方 **±1.1-1.2(no_cam, q_geom, flat_rsu)は epoch 間 sd(0.3)の3倍以上**で、方向は信じてよい。
- base の絶対値(9.38/10.13)は fold0 val であって honest OOF ではない(exp207 raw honest OOF=11.3089 とは別物)。
  比較は **base との差分**のみで行うこと。
- ~~次に詰めるなら: **no_sam の −0.405 が本物か**を seed 複数 or 5-fold で確認する~~
  → **上記「追試」で実施済 = 本物ではなかった**(5-fold raw −0.144 / EMA −0.075、いずれも CI が 0 を跨ぐ、
  改善 fold は EMA で 1/5)。SAM は**非レバー(除去は無料)**で確定。
  ★予告どおり exp241 の情報律速から期待値が小さいという読みが当たった形。

## 派生した教訓

1. **[[best-over-epochs-is-selection-bias-on-noisy-curves]]**: 振動する曲線での best は選択バイアス。
   本 exp では **主指標を last20avg に変えて初めて flat_rsu の正体(不安定)が見えた**。
2. **[[exp145]] 単一fold の罠が再演**: fold0 の last20avg −0.405 → 5-fold で −0.075。
   **fold0 だけの差は 1/5 fold の当たりでいくらでも出る**。
3. **EMA は「測定器」として使える**: 性能は上げない([[exp207]] で非レバー確定)が、
   **選択バイアスを減らして効果量を正直にする**用途では機能した(Δ が −0.144→−0.075 に収束)。
   ユーザの提案どおりの結果。
