# exp253 — GeomGate / GeomFiLM: SAM の content-blind ゲートを幾何 conditioned に置き換える

## 問い(ユーザ)

> [GeomGate_FiLM_proposal.md](GeomGate_FiLM_proposal.md) を読んで実験計画を立ててください

提案の骨子 = SAM(ch方向 max/avg という **content-blind** な位置ゲート)を、**幾何特徴を条件とする**
ゲート(GeomGate)/変調(GeomFiLM)に置き換えて実効性を持たせる。

## 🔴 提案のファクトチェック — §1.3「q_geom の成功事例」は**逆**だった

提案 §1.3 は

> TypewellCrossAttn の幾何側 query(q_geom)は除去すると Δ+1.119 の明確な悪化を示しており、必須パーツと
> 確認済み。これは「幾何情報に condition した機構はこのアーキテクチャで実際に効く」という数少ない実績であり、
> **GeomGate 提案の直接の根拠**になっている。

としているが、[[exp251]] の `q_geom` は「**幾何側 query の除去**」ではない。実装
([ablation_model.py](../exp251/ablation_model.py) `TypewellCrossAttn(q_idx=...)`)を確認:

| arm | 実際の意味 | Δbase(last20avg) |
|---|---|---:|
| `q_gr` | Query = GR ch(0-6)のみ → **幾何を Query から除去** | **−0.009(wash)** |
| `q_geom` | Query = 幾何 ch(7-14)のみ → **GR を Query から除去** | **+1.119(悪化)** |

→ 実測が言っているのは「**Query から幾何を落としても無害、GR を落とすと壊れる**」
= **cross-attn は GR キーの ruler 参照であって、幾何 conditioning は不要だった**。
exp251 の結論も「幾何で attention を条件付ける必要は無い」。

**提案が「直接の根拠」とする唯一の実績が、逆向きの証拠だった**。提案が死ぬわけではない
(cross-attn の Query と GeomGate は別機構で、§4.1 の「足す ≠ 変調する」は生きている)が、
**事前確率は下げるべき**。

### その他のファクトチェック

- ✅ §1.2「SAM は skip 経路のみ、トランクはゲート前 `e*c1`」= コード通り。
  **補足: e5 の CAM も skip 限定で迂回可能。critical path 上にあるのは e6 の CAM だけ**
  (`e6c` は post-CAM が唯一の出力)→ `no_cam +1.126` はほぼ e6 由来と読める。
- ✅ §4.1 の azimuth 仮説(方位は既に接線成分に含まれる)は当たり。しかも [[exp251]] の実測はより強く
  **azimuth = arctan2(dydmd, dxdmd) が max|Δ|=0 の恒等式**。
- ⚠ §4.1 の曲率ノイズ懸念は **[[exp252]] で既に潰した上での WASH**(X/Y/Z は 0.01ft 量子化で
  基線1ft の DLS=57.3deg/100ft=100%ノイズ → savgol 窓31ft で SNR≈25 を確保して測った)。
  **ノイズ交絡ではない**。
- ✅ §4.1「RSU4F の膨張畳み込みが微分を内部で学習できてしまう」は **[[exp252]] の収束解析が支持**:
  曲率を明示すると訓練 loss は全域で下がり中盤 val も先行するが **ep100 で同じ床に収束**。

## 事前予測(記録)

[[exp239]] は「幾何が GR を **1.54x 乗算ゲート**する」を訓練済みネットで既に観測、[[exp251]] はそれが
conv スタック内に分散実装されていると結論。→ **GeomGate が作ろうとしている計算は既に創発している**公算が高く、
明示化は [[exp252]] の曲率と同じ帰納バイアス付与 → **予測「収束は速くなるが床は同じ」= WASH**。

## アーム(ユーザ選択: 3アーム構成)

| arm | params | 内容 | 判定したいこと |
|---|---:|---|---|
| `base` | 409,981 | exp204/207 と同一 | **再学習しない** = exp207 の 5-fold を流用 |
| `gate_e1` | 412,669 | e1 の SAM → **GeomGate**(sigmoid 乗算) | 提案 §5 の初手 |
| `film_e1` | 416,317 | e1 の SAM → **GeomFiLM**(scale+shift, `1+γ` 恒等初期化) | Gate vs FiLM(§2.2) |
| `film_e6` | 417,277 | **e6 ボトルネックに GeomFiLM 追加**(SAM は全段そのまま) | ★配置=迂回可能性(§4.2) |

★`film_e1` と `film_e6` の対比が肝。**e1-skip 単独では SAM と同じ迂回可能な位置なので、null が出ても
「思想が悪い」のか「置き場所が悪い」のか切り分かられない**(§4.2 の懸念そのもの)→ 迂回不能な配置を1本入れた。

## 実装([geom_model.py](geom_model.py))

- 条件入力 = **base の生の幾何 8ch**(index 7-14)。sin/cos・曲率(exp252 で悪化/WASH)は混ぜない(§4.1)。
  ※提案の散文は7ch(azimuth 除く)だがコード片は `geom_ch=8`。azimuth は base 15ch の一員で
  「失敗した派生特徴」ではない(失敗したのは sin/cos 化)ので **8ch を採用**。
- 幾何ピラミッドは **AvgPool1d**(§3。maxpool は符号付き量を壊す)。film_e6 は 5回 pool + 端数を線形補間で吸収。
- FiLM は conv を 0 初期化 → γ=0, β=0 → **厳密な恒等写像**から開始。
- ⚠ Gate は恒等初期化できない(`sigmoid(0)=0.5` で信号半減)。ただし **SAM も同性質**なので base と公平。

## 共有基盤(★検証済み [verify_geom.py](verify_geom.py))

- `[1a]` base の state_dict が exp204 `WARP_U2Net` と **824 keys 一致**
- `[1b]` exp207 の重みで **出力 bit 一致**(max|d|=0)
- `[2a]` **GeomFiLM は初期化時に厳密な恒等写像**(任意の geom に対し max|Δ|=0)
- `[2b]` film_e6 は初期状態で base と **bit 一致**(追加が恒等)
- `[3]` gate/film の**幾何ch 配線が生きている**(幾何を摂動すると出力が動く)
- `[4]` 幾何ピラミッドが L=512/500/2560/777 で e6 と整合
- `[4b]` ★**勾配も exp204 と bit 一致**(488/488 param)
- **base 再現ゲート**: `--arm base --fold0 --1ep` → `loss=147.696 / val_ema=14.2711 / val_raw=14.8914`
  = **exp207 と完全一致** → base は再学習せず exp207 の 5-fold(raw 11.3089 / EMA 11.4567)を流用。
- 集計健全性: 773井 flat = **15.9099**。

### 🔴 base 再現ゲートが実バグを検出した(記録)

初回、base が exp207 と一致しなかった(`loss=141.258 / val_raw=14.5169` vs `147.696 / 14.8914`)。
原因 = 自作 `TypewellCrossAttn` が **`self.kv(tw_tokens)` を K と V で2回呼んでいた**こと(exp204 は1回)。

- **forward の値は bit 一致**(CPU/MPS × eval/train × 連続/非連続すべてで max|Δ|=0)
- しかし **backward で勾配が2経路に分かれ、合算順の違いで `xattn.kv` の勾配が ~1e-7 ズレる**(488中2 param)
- それが **1epoch(75batch)で増幅して loss が 4% 動いた**

★**この学習は 1e-7 の摂動が数%に育つほど鋭敏**([[exp186]]「numba↔GPU の +0.09 は RNG stream 差=制御不能」
と同型)。修正後は勾配まで 488/488 一致。**この勾配一致チェックは verify_geom.py `[4b]` に恒久化**。

## ★測定プロトコル(実行前に固定)

- 5-fold × 100ep × EMA(decay 0.999)× seed 49+fold*1000 × MPS。差分は**モデルの幾何 conditioning のみ**。
- 主指標 = **EMA(best) OOF**、副 = raw(best)。井単位 対応ブートストラップ(B=4000)。
- **採用条件**: EMA の 95%CI が 0 を除外 **かつ** 5fold 中 4本以上が同符号。それ以外は WASH。
- **収束解析を必ず併記**([[exp252]] の型)= 中盤だけ勝って同じ床に着くなら「最適化の加速」で不採用。

## 結果(5-fold honest OOF, 3アーム 計303分)

![result](exp253_result.png)

| arm | raw | Δbase | EMA(主) | Δbase | 95%CI(EMA) | P(better) | fold改善(EMA/raw) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gate_e1` | 11.0933 | −0.216 | 11.3424 | **−0.114** | [−0.446, +0.221] | 0.759 | 3/5 · 3/5 |
| `film_e1` | 11.3343 | +0.025 | 11.6324 | **+0.176** | [−0.191, +0.543] | 0.163 | 2/5 · 3/5 |
| **`film_e6`** | **10.9135** | **−0.395** | **11.2006** | **−0.256** | [−0.660, +0.110] | **0.910** | 3/5 · **4/5** |

**★事前登録の規則による判定: 3アームとも WASH**(EMA の 95%CI が全て 0 を跨ぐ)。

### ★しかし収束解析の形が [[exp252]] と質的に違う

![convergence](exp253_convergence.png)

| arm | 最大リード | ep100 | 終盤10ep平均 | リードの残存 |
|---|---:|---:|---:|---|
| `gate_e1` | ep52 −0.0148 | −0.0075 | −0.0071 | 約48%残る |
| `film_e1` | ep32 −0.0123 | **+0.0159** | +0.0176 | **失って逆転** |
| **`film_e6`** | ep41 **−0.0204** | **−0.0160** | **−0.0162** | ★**約79%残る** |
| (参考)[[exp252]] curv | ep55 −0.0235 | **+0.0015** | — | **消滅** |

→ **`film_e6` は [[exp252]] の曲率とは違い、リードが床まで残る**。これは「最適化の加速」ではなく
**床そのものが下がっている可能性**を示す(ただし 5-fold の CI では有意に届かない)。

### 読み取り

1. **★配置仮説(§4.2)は支持された**: `film_e6`(迂回不能)−0.256 > `gate_e1` −0.114 > base > `film_e1` +0.176。
   **迂回不能な唯一経路(e6)に置いた時だけ最も効く**。exp251 の「SAM(skip限定)は非レバー / e6 CAM(唯一経路)は必須」
   という解剖と完全に整合。
2. **同じ e1 でも Gate(−0.114)が FiLM(+0.176)より良い**のは提案 §2.2 の予想(sigmoid は表現力が弱い)と**逆**。
   仮説: `gate_e1` は SAM と構造が同型の like-for-like 置換(content→geometry)なのに対し、
   `film_e1` は恒等初期化ゆえ**ゲートの非線形性を初期に失い**、さらに β(加法シフト)が skip に
   幾何由来のバイアスを直接注入して悪さをしている可能性。
3. **事前予測(WASH)は当たったが、`film_e6` だけは exp252 型の「加速だけ」ではない**。
   有意でないが P=0.910・raw で 4/5 fold 改善・リードが床まで残る、は**これまでのアーキ改変で最強の signal**。

## 結論

- **事前登録の規則では 3アームとも不採用(WASH)**。CI が 0 を跨ぐ以上、ここで採用してはいけない
  ([[exp251]] の no_sam で fold0 の −0.405 が 5-fold で −0.075 に消えた前科がある)。
- ただし **`film_e6` は棄却でもない**。提案 §5.4 が予め釘を刺した通り
  「良い結果が出ても即断せず、複数fold・複数seedで再現性を確認してから確定させる」段階。
- **配置の教訓が最大の収穫**: 幾何 conditioning は **迂回不能な位置(e6 = 唯一経路)に置いた時だけ**
  意味を持つ。skip 限定(e1)では SAM と同じく decoder に代替されて薄まる。

## 提出(ユーザ依頼: film_e6 の LB を見る)

Phase 2 の結果を待たず、film_e6 単体を提出して LB 転移を見る。

- [deploy_geom.py](deploy_geom.py) … exp207 [deploy_warp.py](../exp207/deploy_warp.py) と**同一 deploy 経路**
  (可視井=物理復元 / 隠し井=5-fold アンサンブル・各 fold は自分の norm)で**モデルだけ film_e6 に差替**。
- [make_bundle.py](make_bundle.py) … 5-fold 重み + fold 別 norm(exp204 cache から再計算=決定論)を束ねる。
- [build_sub_nb.py](build_sub_nb.py) → **submission_exp253_film_e6_{raw,ema}.ipynb**。
  アタッチ = `deploy_geom.py` + `warp_film_e6_{raw,ema}_bundle.pt`(1データセット)。GPU 推奨・Internet Off。

### ★提出前ゲート [verify_deploy.py](verify_deploy.py)(全通過)

- `[1]` deploy の特徴ビルダー = 学習 cache と **bit 一致**(40井)
- `[2]` deploy のモデル = geom_model.GeomWARP(e6_mode='film') と **出力 bit 一致**
- `[3]` ★**deploy 経路の honest 予測 = 学習時 OOF と一致**(raw 10.913479 / ema 11.200566、pooled Δ=0)。
  井別 max|Δ|=0.03ft は学習時 MPS ↔ 検証時 CPU の浮動小数点差(pooled は6桁一致)。
- `[4]` 可視井の物理復元 RMSE=0.006ft
- **ローカル dry-run**: input/test(3井, 全て可視=物理)で id 被覆 100%・NaN 0 を確認。
  film_e6 推論経路は `[3]` の 773井 honest OOF 一致で検証済。

### アンカーと予測

- **exp207 WARP raw standalone = CV 11.3089 → LB 9.422**(EMA CV 11.4567 → LB 9.658)。
- film_e6 raw は CV 10.9135(**−0.395**)。同率転移なら **LB ≈ 9.03** の見込み。★本命は raw
  ([[exp207]] で EMA は LB でも raw に負けた)。
- ⚠ 5-fold の 95%CI は 0 を跨ぐ(有意未満)ので、これは **CV 改善の LB 転移確認**が目的。
  単体 LB が PF系(exp201 8.604)を超える期待はしない。価値は blend アームの脱相関。

### 🔴 実測 LB = 9.454(2026-07-18 提出)= CV 非転移

**予測 LB≈9.03 は外れ。exp207 WARP raw LB 9.422 から +0.032 悪化**(CV は −0.395 良いのに)。

| | CV(honest OOF) | LB | gap(LB−CV) |
|---|---:|---:|---:|
| exp207 WARP raw | 11.3089 | 9.422 | **−1.887** |
| **film_e6 raw** | **10.9135**(−0.395) | **9.454**(+0.032) | **−1.459**(+0.428) |

- **機序 = CV 利得が public-favorable 尾を削る形で相殺**。gap が **−1.887 → −1.459 と +0.428 縮んだ**。
  つまり film_e6 が CV で削った誤差は、ちょうど **exp207 が public で得していた favorable draw**
  (tail-sensitive 手法一般の −1.8〜−1.9, [[exp135]]/[[exp175]])に乗っていた分だった。
  改善が public では「もともと当たっていた尾」を触っただけで、正味 LB は動かなかった。
- ★**Phase1 の「95%CI が 0 を跨ぐ=有意未満」判定と完全に整合**。CV 10.9135 は seed ノイズ/選択
  バイアス幅内で、**LB に転移する実体を持たなかった**。[[exp248]]/[[exp250]] の「level 補正の上塗りは
  非転移」とは別機序だが結論は同じ = **有意でない CV 改善は LB に乗らない**。
- → **standalone は無価値**(PF系 exp201 8.604 に遠い)。film_e6 に残る唯一の可能性は
  **blend アームとしての脱相関**だが、それは別途 blend 実測が要る(standalone LB では判定不能)。
  ★**Phase2(seed 複製で −0.256 が本物か)がますます重要**: standalone が非転移だった以上、
  −0.256 が seed ノイズなら film_e6 は完全に閉じる。

### 🔴 このセッションで踏んだクロバー事故(記録)

**単一fold の smoke 実行が本走成果物を同名で上書き**した。2度発生:
1. `film_e6 fold0 1ep` smoke が `warp_film_e6_{raw,ema}_fold0.pt`(100ep 重み)を1ep 重みで上書き
   → deploy 検証が **49ft のズレ**として検出 → fold0 を 100ep 再生成(bestEMA=9.4020 で Phase1 と一致)。
2. 同 smoke が `res_film_e6.json`(pooled)を単一fold版で上書き、さらに gate_e6 の Phase2 が
   `res_all.json` を {gate_e6} だけで上書き → **OOF npz(不変)から res_film_e6.json を再構成**。
- ★**教訓 = verify_deploy が事故を捕まえた**(pooled が学習時と一致するまで提出しない設計が機能)。
- 再発防止: train_5fold.py の単一fold実行は pooled json を退避し、epochs<10 なら警告を出すガードを追加。

## Phase 2 結果 — seed 複製 + gate_e6(β 仮説)

### ① seed 複製: −0.256 は seed で膨らんでいた

| | CV(EMA) | Δbase | 95%CI | P(better) |
|---|---:|---:|---:|---:|
| seed49(Phase1) | 11.2006 | −0.256 | [−0.650, +0.103] | 0.911 |
| **seed777** | **11.3174** | **−0.139** | [−0.499, +0.213] | 0.781 |
| 2-seed アンサンブル | 10.9574 | −0.499 | [−0.821, −0.207] | 1.000 |

(raw も同様: seed49 −0.395 / seed777 −0.222 / 2seed −0.755)

- **2つの seed が −0.256 と −0.139 で 0.117 割れ**、どちらも 95%CI が 0 を跨ぐ。
  **seed49 は seed 分布の高い側を引いていた**。standalone LB 非転移(9.454)と完全に整合。
- 2-seed アンサンブルの −0.499 は CI が 0 を除外するが、**base(exp207)が 1seed なので
  「2seed 対 1seed」の比較 = multi-seed 平均そのものの効果**([[exp229-idea5-multiseed-is-real-lever]]
  の WARP 実レバー −0.36〜−0.39)が交絡している。film_e6 のアーキ由来の正味は
  per-seed **≈ −0.15〜−0.20** で、seed ノイズと同オーダー。

### ② gate_e6 = β 仮説を支持

| arm | CV(EMA) | Δbase |
|---|---:|---:|
| film_e6(FiLM: scale+shift) | 11.2006 | −0.256 |
| **gate_e6(Gate: scale のみ、恒等初期化)** | **11.3896** | **−0.067** |

**β(加法シフト)を外すと利得が 1/3 以下**に落ちる。ユーザ提案「gate_e6 の方がいいのでは?」への答えは
**NO** で、e6 で効いているのは β。★なお前提だった「e1 で gate>film」も**誤り**だった:
`gate_e1`(−0.114)は `no_sam`(=変調なし, −0.075)と実質同じで、**e1 で起きていたのは
「Gate が良い」でなく「FiLM が悪い」**。移植できる Gate の優位は最初から存在しなかった。

### ③ 誤差相関: multi-seed は film_e6 を base に似せる

| arm | RMSE | ρ(PF) | ρ(base WARP) |
|---|---:|---:|---:|
| base WARP | 11.4567 | 0.4024 | 1.0000 |
| film_e6 s49 | 11.2006 | 0.4071 | 0.9037 |
| film_e6 s777 | 11.3174 | 0.3767 | 0.9059 |
| **film_e6 2seed** | **10.9574** | **0.4026** | **0.9298** |

seed49 vs seed777 の残差相関 = **0.894**(= seed 間で誤差の 89% を共有、消せる独立ノイズは1割)。

- **ρ(PF) はわずかに上昇**(2 seed の単純平均 0.392 → アンサンブル 0.4026, **+0.011**)。
  これは [[exp249]] の機序(平均は独立ノイズだけ消すので自分の分散が減り、相関=比は上がる)だが、
  **今回は +0.011 と軽微**(exp249 は +0.057)。seed 間相関が 0.894 と高く消せるノイズが少ないため。
- **ρ(base WARP) は明確に上昇**(0.904 → **0.930**)= **multi-seed は film_e6 を base に似せる**
  (seed 固有ノイズが消え、共有された系統成分だけ残る)→ **blend の多様性はむしろ落ちる**。
- PF×arm blend: base 9.2745 / s49 9.1942 / s777 9.1368 / **2seed 9.0858**(最良)。
  相関上昇による目減りより standalone 改善が勝ち、[[exp249]] と違い**食われなかった**。
  ⚠ ただしこれも「2seed 対 1seed base」の交絡を含む。

## 2-seed 版の提出(ユーザ依頼)

[build_sub_nb.py](build_sub_nb.py) が4本生成:

| NB | 構成 | CV(raw / EMA) |
|---|---|---|
| `submission_exp253_film_e6_{raw,ema}.ipynb` | 1-seed(49)5-fold | 10.9135 / 11.2006 |
| **`submission_exp253_film_e6_2seed_{raw,ema}.ipynb`** | **2-seed(49+777)10モデル** | **10.5536 / 10.9574** |

- アタッチ = `deploy_geom.py` + `warp_film_e6_{raw,ema}_bundle.pt` + `warp_film_e6_s777_{raw,ema}_bundle.pt`。
- ★**提出前ゲート [verify_deploy.py](verify_deploy.py) `[3b]` 追加**: 2-seed deploy 経路の honest OOF が
  **学習時 OOF の予測平均と一致**(raw 10.553613 vs 10.553612 / ema 10.957440 vs 10.957441)。
- ローカル dry-run: 10モデルのロード確認、10本平均 = 2つの5本平均の中点(Δ<1e-3)、
  seed 間の予測差 RMS 2.19ft(= 平均が実際に効いている)、id 被覆 100%・NaN 0。
- ★本命は **2seed raw**(1seed raw が LB 9.454 だったので、CV −0.755 が乗るかを見る)。
- ⚠ **NB 修正**: 当初 `D.load_bundles`(複数形)を呼んでいたが、**1seed 提出時にアップ済みの
  データセットの `deploy_geom.py` は同関数を持たない古い版**で `AttributeError`。
  → NB 側で `[m for _p in _paths for m in D.load_bundle(_p, DEVICE)]` とインライン連結し、
  **データセット再アップ不要**にした(古い版を再現して 10モデルのロード成功を確認)。
  ★教訓 = deploy モジュールを更新したら「Kaggle 上の版とのズレ」を必ず考える。
  パス存在チェックはファイルの**有無**しか見ず**版ズレは検出できない**。

### 🟢 実測 LB = 9.292(2026-07-18 提出)= ★multi-seed が部分転移

| arm | CV | LB | gap |
|---|---:|---:|---:|
| exp207 WARP raw(base, 1seed) | 11.3089 | 9.422 | −1.887 |
| film_e6 raw 1seed | 10.9135 | 9.454 | −1.460 |
| **film_e6 raw 2seed** | **10.5536** | **9.292** | **−1.262** |

**★転移率の分解が決定的**

| ステップ | ΔCV | ΔLB | 転移率 |
|---|---:|---:|---:|
| base → 1seed(**アーキ効果**) | −0.395 | **+0.032** | **−8%(非転移)** |
| 1seed → 2seed(**multi-seed 効果**) | −0.360 | **−0.162** | **45%** |
| base → 2seed(合計) | −0.755 | −0.130 | 17% |

- ★**LB 利得は film_e6 のアーキではなく multi-seed 平均から来ている**。
  [[exp229-idea5-multiseed-is-real-lever]] の「multi-seed は実レバー」が **LB で初めて実証**された。
- ★**綺麗な対比**: **有意でない CV 改善(1seed, CI が 0 を跨ぐ)は 0% 転移**、
  **分散除去という実体のある改善(multi-seed, CI が 0 を除外・fold 5/5 で符号一致)は 45% 転移**。
  「CV 改善が転移するか」は**大きさではなく実体の有無**で決まる、という判断軸の裏づけ。
- gap は **−1.887 → −1.460 → −1.262** と単調に縮小。CV を改善するたびに public-favorable draw を食う。
- ★**実務的含意**: 2seed film_e6(9.292)は exp207 WARP 1seed(9.422)を −0.130 上回るが、
  **1seed のアーキ効果が 0% 転移だった以上、この利得は「2seed の base WARP」でも同等に得られる公算が高い**
  (film_e6 固有ではない)→ **blend の WARP 枠([[exp222]]/[[exp226]] は exp207 1seed)を
  multi-seed 版に差し替えるのが筋**で、アーキは exp207 のままでよい。

## 次手(Phase 2 候補)

1. **★`film_e6` の seed 複製**(seed を変えて 5-fold を 2-3 本)。[[exp229-idea5-multiseed-is-real-lever]] の
   WARP seed 間 ρ=0.768 = seed 分散は実在するので、−0.256 が seed ノイズか本物かはこれでしか分からない。
   コスト 1.7h/seed。**これが最も情報量が高い次手**。
2. `film_e5+e6`(ボトルネック帯を厚く)や `gate_e6`(e6 で Gate vs FiLM)。
3. ⏹ `film_e1` 系・e1-e4 全段展開(提案 §5.2)は **e1 が効かないと分かった**ので優先度を下げる。
