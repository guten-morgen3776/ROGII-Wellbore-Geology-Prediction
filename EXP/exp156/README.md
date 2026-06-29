# exp156 — 自坑井 PS以前の一部をクリギング制御点として足す(base=exp117)

> 依頼(ユーザ): exp117 の offset-UK は予測対象井を近傍から除外(`oth.drop(index=w)`)し、地層面 `form_f(X,Y)`
> の形状/勾配を **100% オフセット井**から取る。評価ゾーンは自坑井ラテラルの延長で、自坑井 pre-PS は評価ゾーンに
> **最も近い実測**。その pre-PS の「一部」を面クリギングの制御点として追加したら改善するか試す。実装は exp156。

## TL;DR(結論: 🔴 NO-GO。honest CV 改善なし)

- **全 honest 設定が base(exp117 augment_k4_a1 = 10.6217)を超えられない。** 最良の deploy 可能版(anchor-cal)で
  **+0.012ft(neutral〜微悪化)**、絶対レベル版(oracle/geomatch)は **+0.27〜+0.77ft の明確な悪化**。
- 唯一の見かけ改善 `anchor_e300_combined = 10.5417(−0.08)` は **exp047 を LB で +2.41 符号反転させたのと同一の
  damp 反転 artifact**(`damp_source=combined`)で、thin-tail(helped 359 < harmed 414, 89f1085d 単独で −10ft)。割引。
- **機序**: ①自坑井 pre-PS 点は PS を挟んで eval と**ほぼ同一直線上**(坑井は直線、pre↔eval 方位差 median 1.3°)。
  ②絶対レベルで置くと own 点が **offset cloud の予測レベルと段差**(=井別オフセット誤差そのもの, exp029 √c0≈8ft)を作り、
  UK 線形ドリフトを傾け **eval へディップ過外挿(overshoot)→ 新規破滅井 56-79**。③anchor-cal は段差ゼロ(PS でピン留め)で
  安全だが、自前ディップ外挿が overshoot して利得を相殺=**neutral**。自前レベルは既に PS アンカーが吸収済([[exp117]])。
- 設計パネル(9エージェント)→ 実装 → kill-gate → フル sweep → 敵対的レビュー(5エージェント)で確定。
  パネル/レビュー双方とも事前予想 ~0 転移を支持。**REVERT、凍結変分 offset-UK(exp117)を維持。**

## 手法

物理: `TVT = -Z + form_f(X,Y) + b_f`。自坑井 pre-PS 点の面値 `form_f_c = TVT_input + Z - b_f_c`
(`b_f_c`=井×地層の鉛直定数, pre-PS 内 std≈0.01ft の純定数)。test に FORMS 列が無いため `b_f` の入手法を4通り:

| mode | b_f の出どころ | デプロイ | 役割 |
|---|---|---|---|
| **oracle** | 自坑井 FORMS から `median(TVT_input+Z−FORMS_c)` | ✗(test に FORMS 無し) | **天井参照** |
| **geomatch** | 自坑井 typewell GR を train donor にバイト厳密マッチ→donor b_f+Δ(exp047) | ○ | 絶対レベル(補助) |
| **anchor** | b_f 不要。offset 面 form_off を先に解き **PS点1点で own をそれにピン留め**, 形状は PS 相対 | ○ | **主力候補** |
| **median** | pre-PS 区間で offset 面への median offset 校正(exp047 Route A) | ○ | 負対照 |

設計の肝(リーク/罠対策。9エージェント設計パネル + 5エージェント敵対レビューで検証):

- **augment**: offset 近傍点群(exp117 group-aware, K=4+同group1本)は不変の錨。own 点は別枠・別キャップで「追加」のみ
  (exp047 #1教訓: 対等競合は片側 footprint 縮退→+4.13害)。`_cap_idx` は offset に先掛けし own は N_CAP を消費しない。
- **「一部」** = PS 直前 `extent` ft(eval に最も近い側)を `step=25ft` 間引き `cap=40` 打切り。
- ★**knerr 自己内挿リーク対策**: 追加した own 制御点は kriging が自明に内挿し knerr を偽改善する → knerr(地層重み/damp の
  根拠)は **own 点を除いた既知点(`kn_eval = kn & ~own_ctrl`)** で評価。
- ★**damp_source=pass1(最重要)**: それでも own 点は**隣接 kn 行**へにじみ knerr を下げる → best_kn↓ → damp↑ → 外挿を
  過信(exp047 の +2ft 符号反転機序)。**地層重み・damp は offset-only(pass1)の knerr から計算**して own の自己内挿を遮断。
- **自己整合ゲート**(任意): own 追加で knerr が悪化したら offset-only に縮退(=その井 exp117 と bit 一致)。
- geomatch 失敗井 / own 値非有限井は own 追加なし(=exp117 縮退)。

**parity(必須)**: own=off で `flat=15.9099 / distK4=10.6414 / augment_k4_a1=10.6217` を**完全一致で再現**(harness 健全)。

## 結果(honest 773 pooled RMSE; base = augment_k4_a1 = 10.6217)

| config | mode | extent | pooled | Δ vs base | own発火 | 新規破滅井 | worse/better |
|---|---|---|---|---|---|---|---|
| `anchor_e300_combined` | anchor(★damp=combined) | 300 | 10.5417 | **−0.0800** | 773 | — | 359/414 ⚠️artifact |
| **base_augK4a1** | off | — | **10.6217** | 0 | 0 | — | — |
| anchor_e150 | anchor | 150 | 10.6288 | +0.0071 | 773 | — | — |
| anchor_e300_gate | anchor | 300 | 10.6331 | +0.0114 | 570 | — | — |
| anchor_e300 | anchor | 300 | 10.6336 | +0.0119 | 773 | **0/644** | 487/286 |
| anchor_e600 | anchor | 600 | 10.6380 | +0.0163 | 773 | — | — |
| parity_distK4 | off | — | 10.6414 | +0.0196 | 0 | — | — |
| median_e300 | median | 300 | 10.6594 | +0.0376 | 773 | 15/644 | 427/346 |
| oracle_eAll | oracle | 全pre-PS | 10.8924 | +0.2707 | 765 | 56/644 | 392/373 |
| geomatch_e300 | geomatch | 300 | 11.2800 | +0.6582 | 753 | 79/644 | 401/352 |
| oracle_e600 | oracle | 600 | 11.3625 | +0.7408 | 765 | — | — |
| oracle_e300 | oracle | 300 | 11.3737 | +0.7519 | 765 | 79/644 | 407/358 |
| oracle_e150 | oracle | 150 | 11.3898 | +0.7681 | 765 | — | — |

(全結果 [results_all.csv](results_all.csv) / transfer screen [transfer_screen.csv](transfer_screen.csv) / 図 [exp156_results.png](exp156_results.png))

## なぜ効かないか(機序、敵対レビューで実装バグでないと確認済)

1. **幾何**: 坑井はほぼ直線で、自坑井 pre-PS 点は PS を挟んで eval と**同一直線上の反対側**。pre→eval 方位差 median 1.3°。
   → 片側(pre-PS)に偏った own 点群で UK 線形ドリフトを当て、**反対側(eval, 1000-6000ft 先)へ外挿**=構造的 overshoot リスク。
2. **絶対レベル版(oracle/geomatch)の害**: own 点は自坑井の**真のレベル**に座るが、offset cloud は**他井の関係から予測した
   レベル**。井別オフセット誤差の分だけ両者に**段差**ができ、kriging が段差を貫く面を引いて**ドリフトが傾く** → eval で
   ディップ過外挿 → **56-79 の新規破滅井**(健全→flat 越え転落)。oracle が geomatch より悪いのは段差(真の井別バイアス)が
   donor 整合より大きいから。短 extent ほど悪化大(e150 +0.77 > eAll +0.27)= PS 直近の密クラスタが梃子の支点になり傾き増幅。
3. **anchor-cal が neutral な理由**: PS でピン留めするので段差ゼロ→ドリフト傾き最小→**新規破滅井 0**(安全)。だが自前
   ディップの形状外挿は依然わずかに overshoot し、それが redundancy(レベルは PS アンカーが既に吸収, 形状は offset 面が既に保持)
   による微利得を相殺 → 正味 +0.012(extent 増で単調悪化 = overshoot 増)。
4. **`anchor_e300_combined`(−0.08)の正体**: `damp_source=combined` だけで出現。own 点が既知ゾーンを自己内挿し best_kn↓
   → **damp 膨張(失敗井で 89f1085d 0.251→0.513, a08d9e63 0.533→0.820)** → 失敗井の外挿を過信。利得は thin-tail
   (89f1085d 単独 −10ft 等、helped 359 < harmed 414, 易しい Q1 井は悪化)。**exp047 を LB +2.41 符号反転させた機序そのもの**。
   本プロジェクトで thin-tail CV 利得が LB 転移した例は無い([[exp124-blend-search-joint-hgb-gate]]/exp132/exp133/[[exp149-kde-proposal-pf-thin-tail]])。

## 既存実験との整合

- [[exp117-group-aware-neighbor-selection-nogo]]: 自坑井の per-well **レベル** offset は PS アンカーが既に吸収済 → own のレベル情報は冗長。
- [[exp123-pos-target-motion-model-no-go]]: 自前**ディップの外挿は overshoot** して flat-TVT に大敗(本実験の anchor 形状外挿と同根)。
- [[exp154-problem-is-path-integral-extrapolation]]: eval SSE の ~81% は自坑井の届かない遠方(PS からの経路積分外挿)、TVT は eval でほぼ一定
  (flat persistence 15.9099 が強い)→ 自前情報で攻められる範囲が原理的に狭い。
- [[exp047-test-peer-is-go-corrected]]: 絶対レベル段差 + damp 反転で LB 符号反転(本実験で own 版でも両方を再現・確認)。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
# parity(必須, full 773): flat=15.9099 / distK4=10.6414 / augK4a1=10.6217
$PY -u EXP/exp156/exp156_own_uk.py --procs 8 --only parity_distK4,base_augK4a1
# kill-gate(oracle 天井) → 全 sweep
$PY -u EXP/exp156/exp156_own_uk.py --procs 8 --only oracle --out EXP/exp156/results_killgate.csv --perwell-out EXP/exp156/perwell_killgate.csv
$PY -u EXP/exp156/exp156_own_uk.py --procs 8 --only base,anchor,geomatch,median --out EXP/exp156/results_deploy.csv --perwell-out EXP/exp156/perwell_deploy.csv
$PY EXP/exp156/analyze.py            # 集計 + transfer screen + 図
```

## 生成物

| file | 役割 |
|---|---|
| `exp156_own_uk.py` | 本体(exp117 harness 転記 + own pre-PS augment 4戦略 + knerr/damp ガード + 設定マトリクス) |
| `partA_variogram.json` | exp029 と同一の凍結バリオグラム(コピー) |
| `results_killgate.csv` / `results_deploy.csv` / `results_all.csv` | config 別 pooled |
| `perwell_killgate.csv` / `perwell_deploy.csv` | per-well RMSE(transfer screen 用) |
| `transfer_screen.csv` | base 比 per-well 解析(新規破滅井 / bulk vs tail) |
| `analyze.py` / `exp156_results.png` | 集計・作図 |

## 追補: STEP / N_CAP チューニング(2026-06-29)

> 依頼(ユーザ): UK は他手法より桁違いに高速なので計算コスト増は許容。面クリギングの制御点「密度(STEP)」と
> 「上限(N_CAP)」を精度と計算時間の両面でチューニングせよ。

[tune_step_ncap.py](tune_step_ncap.py) で offset-UK(own=off, exp117 augment_k4_a1)の STEP×N_CAP を honest 773 で結合掃引
(N_CAP=200 は全井で効き実効解像度は N_CAP 律速 → 両者結合が必須)。parity: STEP25/N_CAP200=10.6217 再現。

### 結果(★現状 STEP=25/N_CAP=200 が既に最適。動かすと悪化)

STEP=25 で N_CAP を掃引すると**きれいな谷で底が N_CAP=200**:

| N_CAP | 30 | 50 | 75 | 100 | 150 | 175 | **200** | 225 | 250 | 300 | 400 | 800 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled | 11.165 | 10.841 | 10.744 | 10.671 | 10.635 | 10.642 | **10.6217** | 10.629 | 10.634 | 10.642 | 10.650 | 10.674 |
| 秒(8並列) | 5 | 6 | 8 | 10 | 14 | 16 | 24 | 23 | 27 | 30 | 47 | 96 |

STEP も 25 が最良(N_CAP=200 で STEP10=10.6265 / **STEP25=10.6217** / STEP50=10.6386)。全23 config で現状を超えるものは**無し**。
図 [tune_step_ncap.png](tune_step_ncap.png)(左=N_CAP谷, 右=精度vs時間 Pareto: 点を増やすと遅くなる上に精度も悪化=現状が Pareto 支配)。

### なぜ現状が最適か(機序)

- **少なすぎ(<200)**: 面が undersample + UK 1次ドリフトの当てが不安定 → 過少決定(N_CAP=30 で 11.17)。
- **多すぎ(>200)**: 単調悪化。★**凍結バリオグラム(c0≈63, nugget比~0.26)は exp029 でこの点密度(STEP25/cap~200)に
  合わせて較正されている**。点を増やすと、ナゲットスケール以下に密集した**相関の強い点を『独立観測』として過剰計上**し、
  クリギング重みが de-tune される(+ 近傍井の遠端点の寄与増 + 条件数悪化)。**密度を変えるなら変分の再fitが要るが、それは
  病的化([[exp047-test-peer-is-go-corrected]])で禁手** → 凍結変分のままでは N_CAP=200 が整合点。

### 結論(チューニング)

**STEP=25 / N_CAP=200 は既に精度・速度の双方で最適点**。計算コストを払って点を増やしても精度は**改善せず逆に悪化**する
(律速は面のサンプリング解像度でなく井別オフセット=ナゲット/クロスウェル登録, [[exp154-problem-is-path-integral-extrapolation]])。
現状維持が正解。面側で動かす余地があるとすれば N_CAP/STEP でなく**変分の再較正を伴う密度変更**(リスク大)か、近傍井数 K
(exp029 で K=4 最良済)。

## 結論

ユーザの直感「自坑井 pre-PS は eval に最も近い実測だから面推定に使えるはず」は**機序的には筋が通る**が、honest 773 CV では
**改善ゼロ**。理由は (1) レベルは PS アンカーが既に吸収済で冗長、(2) 形状(ディップ)外挿は overshoot([[exp123]])、
(3) 絶対レベルで足すと offset cloud との段差が UK ドリフトを傾け新規破滅井を量産。安全に足せる anchor-cal でも neutral。
唯一の CV 利得は damp 反転 artifact([[exp047]] 機序)で LB 非転移公算。**NO-GO。凍結変分 offset-UK(exp117)を本線に維持。**
攻め所は自坑井内でなく upstream(eval ゾーンで GR が平坦化する構造問題, [[exp154]])。
