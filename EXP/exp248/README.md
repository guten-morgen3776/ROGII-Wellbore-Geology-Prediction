# exp248 — full249(exp242)に「強い level 特徴」(exp221系 + geo M2/M3)を足して再学習

## 🔴🔴 ★実測 LB = **7.727**(2026-07-17)= 大幅非転移。原因確定 → 下記「LB 実測と機序」参照

| | honest CV | public LB | gap(LB−CV) |
|---|---:|---:|---:|
| full249 raw | 7.877 | **7.093** | **−0.784** 🟢 |
| [[exp247]] UPF | 7.574 | 7.474 | −0.100 |
| **exp248 e221** | **7.337**(最良) | **7.727**(最悪) | **+0.390** 🔴 |

**CV 最良なのに LB 最悪**。★機序 = **UK族(`uk_d`/`exp195_d`/`winner211_d`)を GBDT の特徴に入れたこと**。
詳細は末尾の [LB 実測と機序](#-lb-実測と機序2026-07-17)。

> ユーザ依頼: exp247 で UPF-level(生GRマッチPF)は **level 精度が低く**(corr(move,needed)0.37)、
> 重テール井だけ改善し良い井(=public 52)を悪化させ **LB 非転移**(7.474)だった。
> **もっと強い level 特徴を使えば転移するのでは?** 候補は **exp221**(PF亜種 + exp195 救済, PF系 LB 最良 8.040 =
> 生 PF より明確に強い)とその中間出力、および **geo(M2, M3)**。exp242(full249 249特徴)をベースに
> これらを level 特徴として入れて再学習し、CV と推定LB を出す。

## 手法

[exp242](../exp242/README.md) の base249 Xy は canonical(exp034=arms178)順であることを利用し
(exp242 correlate.py が assert 済)、我々のアーム OOF を **位置連結**。18個の level 特徴を追加:

- **exp221系**(全て per-point drift + 主要 arm の per-well level broadcast):
  `f221`(=exp219 winner の UK→exp195 救済), `f221_anchor`(0.65·sel_dc+0.35·cseg), `sel_dc`, `cseg`,
  `uk`, `exp195`(k16), `winner211`(exp211/exp219系), `combined`, `stiff`, `gate`(崩壊 gate g)
- **geo**: `m2_d`, `m3_d`([exp233](../exp233/README.md) 局所線形/回転場)

**parity 検証済**(build_level_feats.py): k16=9.777(exp195 EXACT)/ f221=9.235(exp221)/ winner211=9.579(exp211)/
m2=9.335・m3=9.358。全て canonical well 順一致を assert。

再学習は **full249 出荷レシピ**(LGB lr0.02 8000本 ES200, GroupKFold5, seed42+fold)を verbatim。variant:
`base`(249, 7.877 再現=harness整合)/ `geo` / `e221` / `all`。

**推定LB = exp247 で検証済の best-level-52 代理**(public 52 = full249-favorable = full249 の level が良い井,
[[exp236-public-lb-is-predictable-fixed-52-wells]])で予測: `est_LB = 7.093 + (best52_pooled − full249_best52)`。
exp247 で UPF はこの代理が +0.32 → 実測 LB +0.38 とほぼ一致し検証済。

## 結果 — ★CV は大幅改善(e221 −0.55)だが public は依然 非転移

| variant | 特徴数 | honest CV | level | swing | Δbase | best52代理 | **推定 public LB** |
|---|---:|---:|---:|---:|---:|---:|---:|
| full249(参照) | 249 | 7.877 | 5.834 | 5.293 | — | 2.985 | **7.093**(実測) |
| base(再学習) | 249 | 7.884 | 5.841 | 5.295 | +0.007 | 2.980 | 7.088 |
| geo | 253 | 7.670 | 5.740 | 5.087 | −0.214 | 3.285 | 7.393 |
| **e221** | 263 | **7.337** | 5.434 | 4.931 | **−0.547** | 3.176 | **7.284** |
| all | 267 | 7.407 | 5.503 | 4.958 | −0.477 | 3.319 | 7.427 |

- ★**e221 が最良 CV 7.337(full249 から −0.55)**。geo を足した `all`(7.407)は e221 単体より悪い=**geo は exp221 と冗長**。
- ~~★全 variant で public 代理(best52)は full249 より悪化 → 推定 LB 7.28〜7.43 = 非転移~~
  🔴 **この代理は選択バイアスで壊れていた → 下の「重大訂正」参照。推定LB は撤回**。

## なぜ「強い」exp221 でも public は転移しないか — ★機序

### 1. GBDT が抽出する level 補正の精度は特徴の強弱に依らず ~0.37 で頭打ち

per-well の「GBDT が動かした level 量(move)」と「必要だった補正(needed)」の相関:

| | corr(move,needed) | \|move\| | \|needed\| | 同符号 | level誤差 |
|---|---:|---:|---:|---:|---:|
| UPF(exp247) | 0.369 | 1.19 | 3.95 | 63% | 5.834→5.484 |
| **e221(exp248)** | **0.377** | 1.52 | 3.95 | 62% | 5.834→**5.434** |

★ **exp221 は standalone では生 PF より遥かに強い(9.24 vs ~9.6, LB8.040)のに、full249 の特徴として食わせると
GBDT が引き出す level 補正の精度は UPF と ほぼ同じ 0.377**。move は needed を大きく undershoot(1.5≪4.0ft)、
37% は逆符号。→ **律速は level 特徴の品質ではなく、「full249 の井別 level offset(nugget)を補助特徴から
予測する」こと自体の天井**([[exp029-variogram-nugget-sill]]/[[exp228-raw-warp-error-is-level-offset]]/
[[exp153-approximation-formula-ceiling]] の「井別offsetは式回収不能」)。どんなアームを足しても corr≈0.37 の弱い
level 補正しか出せず、これは分散追加ギャンブル([[feedback-thin-tail-is-variance-not-zero-expectation]])。

### 2. exp221 が UPF に勝つ分は level でなく **swing(形状)**

- UPF: level −0.35 / **swing −0.07**(level のみ)→ CV −0.30
- e221: level −0.41 / **swing −0.36**(level+形状)→ CV −0.55

exp221 は full path アームなので GBDT は **形状**を直せる(swing 5.29→4.93)。**CV の上積み(UPF比 −0.24)は
ほぼ全て swing 由来**で、level 補正精度は改善していない。

### 3. public 52 = full249-favorable(既に level が良い井)→ 弱い level 補正は純害

public 52 は full249 の best-level 井(best52=2.985ft)。そこでは直すべき level が無いので、corr0.37 の弱い
level 補正はノイズを乗せるだけ(best52 e221 +0.19)。形状改善が一部相殺して UPF(+0.32)よりマシだが net 悪化。
(※この段の「public52代理」の主張は下の重大訂正で撤回。level/swing 分解と corr 天井は事実で
図 [exp248_cv.png](exp248_cv.png) のパネル(2)(3)に残した。)

## 🔴🔴 重大訂正(2026-07-16)— 上の「推定LB 7.28〜7.43 / 非転移」は **撤回**。代理が壊れていた

ユーザ指摘「この図を見ると易井で full249 より良い手法が存在しないからでは?」を検定した結果、
**best-level-52 代理そのものが選択バイアスで壊れていた**ことが判明([fair_difficulty.py](fair_difficulty.py))。

### 何が壊れていたか

代理は easy 井を **full249 自身の level 誤差**で定義していた。これは **full249 がたまたま当てた井を選ぶ**ので、
そこで full249 が最強なのは半ばトートロジー。実際 full249-best52 での full249 の level 誤差は **0.163ft**
(= 再現不能な lucky draw。独立手法は原理的に ~1.3ft)。→ **この代理は「full249 と違うものは全部悪い」と
言うだけで識別力が無い**。UPF で当たった(+0.32→実測+0.38)のは、UPF が実際に悪かったための **偶然の一致**。

### ★fair な難易度(full249/upf/e221 に非依存)で再検定 → 結論が反転

| easy52 の難易度定義 | full249 | upf | **e221** |
|---|---:|---:|---:|
| 旧: full249自身の level誤差(選択バイアス) | 2.985 | 3.309 (+0.32) | 3.176 (+0.19) |
| **(a) 独立arm consensus**(cb/cnn/pf) | 3.679 | 3.541 (−0.14) | **3.311 (−0.37)** |
| **(b) モデルフリー** \|真のdrift level\| | 5.874 | 6.001 (+0.13) | **5.436 (−0.44)** |

★ **公平な難易度で見ると e221 は全帯(easy52/100/200/400/773)で full249 に勝つ**(−0.18〜−0.54)。
→ **ユーザ仮説「易井で full249 より良い手法が存在しない」は否定**。e221 は **易井でも full249 より良い**。
→ **私の「public 非転移」結論は撤回**。推定LB 7.28〜7.43 は選択バイアスの産物で信用できない。
図 [exp248_fair_difficulty.png](exp248_fair_difficulty.png)。

### では e221 の public LB はどうなるか(正しい枠組み)

public 52 は「単に易しい井」ではなく **特定の性格を持つ固定集合**。証拠は
[[exp236-public-lb-is-predictable-fixed-52-wells]] の **アーム別 favorable gap(LB−CV)が大きく割れる**こと:

| arm | gap(LB−CV) | |
|---|---:|---|
| hmm −2.44 / warp −1.89 / **pf −1.26** / **exp221 −1.198**(8.040−9.238) | 🟢 public 有利 | ← e221 が足した族 |
| full249 −0.78 / cnn −0.15 / CB −0.10 | やや有利 | |
| **geo(M3) +1.00** | 🔴 public 不利 | ← `all` が `e221` より悪い理由と整合 |

e221 = **full249(−0.78 有利)+ exp221系(−1.2 有利)** で、**public 不利な geo を含まない**
(実際 `all` 7.407 > `e221` 7.337 で geo は CV でも冗長)。→ **e221 は favorable gap を保つ公算が高く、
public でも転移しうる**(gap を full249 並み −0.78 と仮定すれば 7.337−0.78 ≈ **6.6 級**)。
⚠ ただしこれは**未検証の外挿**(e221 は GBDT スタックで convex blend でないため exp236 の model_rmse も直接は使えない)。
**LB は実測が必要**。

## 結論(訂正後)

1. **e221 は本物の改善**(honest CV 7.337 = full249 −0.55)。しかも **tail だけの蜃気楼ではなく、公平な難易度で
   全帯(易井含む)で full249 に勝つ** → private 本命として明確に有望。
2. **「強い level 特徴では public 転移しない」という私の結論は撤回**。それを支えた best52 代理は
   選択バイアスで、full249 と異なる全手法を不当に罰する壊れた predictor だった。
3. **geo は入れない**。CV でも冗長(`all` > `e221`)、かつ public 不利族(gap +1.00)。**e221(exp221系のみ)が本線**。
4. **corr(move,needed)≈0.37 の頭打ちは事実**(UPF 0.369 / e221 0.377)。ただしこれは「level 補正が弱い」ことを
   示すだけで、**「だから public で悪化する」は導けない**(そこが選択バイアスに汚染されていた)。
   e221 の CV 利得の主因は **swing(5.29→4.93)**である点は不変。
5. **次手**: e221 を実際に提出して LB 実測(推定 6.6 級だが未検証)。あるいは exp243/exp234 の Gram blend に
   e221 を full249 の差替として投入し honest CV を測る。

## (以下は訂正前の記述 — 代理が壊れていたため結論は無効。機序の観察自体は参考)

1. ~~ユーザ仮説(強い level 特徴なら public 転移)は否定~~ → **撤回**(上記訂正参照)。
2. **private/honest CV では e221 は −0.55 の実利**(7.877→7.337)は有効。
3. ~~public も取りたいなら「良い井を触らない」保守ゲートが必須~~ → 前提(easy井で悪化)が崩れたので**根拠なし**。
4. blend アンカーの選択は LB 実測待ち。

## 提出 NB(e221)— [submission_exp248_e221_nb.ipynb](submission_exp248_e221_nb.ipynb)

honest 773 CV **7.3374** の e221(263特徴 = full249 249 + exp221系 14)を提出可能にした NB。

### 構成(3部品の合体)

```text
full249 の 249特徴(yiyu source, online build, is_train=False)
 + exp221系 level特徴 14(f221/anchor/sel_dc/cseg/uk/exp195/winner211/combined/stiff/gate + 4 level)
 = 263特徴 -> e221 5fold LGB(drift回帰) -> TVT = last_tvt + mean(5fold drift) -> submission.csv
```

- **PF エンジンは exp221 の cells を verbatim 再利用**(env/engine/stiff/cseg)。deploy のみ patch:
  - exp219 deploy(**UK_CELL 入り**)を土台に **K16_CELL(exp195)を追加**。exp221 は UK を K16 に *置換* したが、
    e221 は `uk_d` と `exp195_d` の **両方**を特徴に使うため両方必要。
  - `setup_globals` が UK 参照(REF/CLOUD/GPROF)+ K16 field/κ を**両方**構築。
  - `pf_predict`(blend のみ返す)→ **`pf_arms`(全中間出力を dict で返す)**。
    ★**uk/k16 は gate 発火井だけでなく全井で計算**(学習時の特徴が全井 OOF のため)。
    exp219/221 の deploy は発火井のみ(露出8%)だったので、**ここが実行時コスト増の主因**。
- full249 の **booster は不要**(e221 の LGB が 249 生特徴を直接食う)。source.py と feature_columns.json のみ使用。
- パスは CLAUDE.md 準拠で**先頭 CONFIG セル1つに集約**。`CELL_ENV` の自動探索 `find_input_dir` は
  `return COMP_DIR` に patch 済(CONFIG より後に来て上書きするため必須。`build_submission_nb.py::patch_env_paths`)。

### ★検証済(smoke)— [smoke_arms.py](smoke_arms.py)

ローカル `input/test`(=train 先頭3井)で NB の cell0-5 を exec → `pf_arms` を学習に使った stored OOF と照合:

| arm | maxΔ vs 学習時の特徴 | 判定 |
|---|---:|---|
| `sel_dc` / `cseg` / `uk` / `combined` / `stiff` / `winner211` / `gate` | **0.000000** | ✅ **bit 一致** |
| `exp195`(k16) | 3.5〜6.9(corr 0.895-0.990) | ⚠ **設計どおりの差**(下記)|

- **6/7 アームが bit 一致** = deploy の配線(scale 取り違え等)は正しい。
- `exp195` の差は**バグではなく train/test 非対称**: 学習時の特徴は exp195 の **honest nested-LOO κ 予測**、
  NB は **train 全773井から作った global field/κ**。smoke の3井は **train 井なので field に自分が入る=in-sample**
  ゆえズレる。**実際の隠し井は field 外**なので LOO と同じ意味になり、これが正しい test 側の対応物
  (exp221 README: NB の `k16_eval` は exp195 本家 **run_submit(deploy)予測と bit 一致**を確認済)。
  yiyu の private-safe 規則「train は OOF / test は全 train から」と同型。
- full249 側の test 推論は [exp243/test_full249_infer.py](../exp243/test_full249_infer.py) で検証済(3井, corr 0.9666)。

### モデル(要アップロード)

[train_save.py](train_save.py) が run.py の e221 と**同一設定**(fold iters 466/208/561… が run.py と一致=bit 同一)で
5fold を学習・保存 → `EXP/exp248/models/`(`fold{1..5}.txt` + `feature_columns.json`(263) + `manifest.json`)。
**Kaggle データセット `rogii-exp248-e221-lgb5fold` として上げる**(NB の `E221_DIR`)。

### 🗂️ アタッチ

| データセット | パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須(自動)|
| yiyu full249 assets | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | 必須(source.py + feature_columns.json)|
| ★e221 models | `/kaggle/input/rogii-exp248-e221-lgb5fold` | 必須(本exp の models/)|

### 実行時間(可視3井マウントで実測, 2026-07-16)

Kaggle 可視3井マウントでの実測ログ:

```text
[full249 imputers]              49.7s
[test] base/PF/beam/NCC/spatial 19s
[test] surface/meta/dip         +7s
[test] phys/lik-PF (3井, n_jobs=4, PNS=48, PNP=400)  311s   ← ★支配項
[full249 feats] (14151, 251)    387s 合計
```

**3井を 4コア並列で 311s ⇒ wall ≈ 1井分**。Kaggle CPU=4コアなので hidden test の見積り:

| hidden test | full249 phys のみ |
|---:|---:|
| 200井(public52 + private148 想定) | **≈ 4.3h** |
| 250井 | ≈ 5.4h |

これに **我々の PF アーム(exp221 ≈3-4h)+ UK/k16 全井計算**が乗り **合計 ≈7.5-8h**。
**9h 内に収まる見込み**(ユーザ判断 2026-07-16: 「full249が4h exp221が3~4hなので間に合う」→ そのまま実行)。

⚠ **full249 側は削れない**(`PNS=48/PNP=400` を変えると特徴が変わり学習済みモデルと不整合)。
削れるのは我々のアーム側のみ。超過時の手段(優先順):
1. **PF アームを GPU 化**([[exp180-gpu-cuda-pf-fastest]] T4 で 37.6x → 3-4h がほぼ消える)= 本命
2. `N_SEEDS` 削減([[exp181-seed-increase-no-cv-gain]] seed 増は CV 利得なし=減らす副作用は小さい公算)
3. `uk_d`/`winner211_d` を特徴から外して再学習(UK 全井計算が消える。再学習15分、CV 要再測)

⚠ 推定 public LB は**未検証**(exp248 の代理は選択バイアスで撤回済)。LB は実測が必要。

### 🐛 既知バグと修正(2026-07-16)

- **`NameError: name 'json' is not defined`**(Kaggle 実行 387s 地点 = full249 build 完了直後で落ちた)。
  原因 = `FULL249_CELL` に `import json` が無く前段セルも import していなかった。`ASSEMBLE_CELL` も同じ罠。
  → CONFIG/full249/assemble の各セルに import を明示(セル単独再実行でも動くように)。
  → **再発防止**: `build_submission_nb.py::check_imports` が ast で「使うのに import されていない module」を
  全セル検査(回帰テスト済: `json` を消すと検出)。ビルド時に assert で落ちる。

## 🔴 LB 実測と機序(2026-07-17)

**実測 public LB = 7.727**(CV 7.337)。full249 raw(LB 7.093)から **+0.634 悪化**、[[exp247]] UPF(7.474)より更に悪い。
**gap(LB−CV)が full249 の −0.784 から +0.390 へ、+1.17 も悪化**した。

### ★原因 = UK族を GBDT の特徴に入れたこと(適用漏れ)

e221 の14特徴のうち **`uk_d` / `exp195_d` / `winner211_d`(uk入り)は UK族 = public 不利族**:

| arm | CV | LB | gap |
|---|---:|---:|---:|
| exp117 UK | 10.6217 | 11.523 | **+0.90** 🔴 |
| exp195(k16) | 9.7766 | 10.793 | **+1.02** 🔴 |
| exp197(UK+κ) | 9.4091 | 11.367 | **+1.96** 🔴 |
| **[[exp185]] UK抜きGBDT** | 9.0401 | **8.639** | **−0.40** 🟢 |

★**exp221 という「アーム全体」が有利(gap −1.198)なのは、UK/exp195 の露出が崩壊井 61本(8%)に
narrow 限定されているから**。それを**特徴として GBDT に渡すと全井で使えてしまい**、narrow だった
UK の public 罰が全井に拡散した = gap +1.17 悪化の正体([[exp175]] 軸2 spatial-shift / [[exp161]]
「peer が健全井を overshoot で壊す」と同型)。

⚠ **[[exp185]] で「UK を GBDT から抜くと public が良くなる(gap −0.40)」を既に実証済みだった**のに適用しなかった。
本 README で「geo は public 不利族(gap +1.00)だから入れない」と判断しながら、**同じ +0.9〜+1.0 の罰を持つ
UK族には同じ論理を適用しなかった**のは明確な見落とし。

### ★2つ目の教訓 = 「難易度層別」は public 転移の予測軸として無効

- 旧 best52 代理(選択バイアス)は「e221 は full249 より悪い(推定 7.284)」と**方向は当てた**(実測 7.727)。
  ただし理由は正しくない——あの代理は実質「**full249 からの乖離量**」を測っており、
  full249 の favorable draw を失う度合いと偶然相関しただけ。良い乖離と悪い乖離を区別できない。
- 私の「公平難易度」訂正は「e221 は易井含む全帯で full249 に勝つ → 転移しうる」と読んだが**これも外れ**。
  **public 52 は「難易度の層」ではなく「アーム族の性格を持つ固定集合」**([[exp175]] 2軸)。
  → **難易度で層別しても public は予測できない**。正しい軸は [[exp236]] の **arm 別 favorable gap**。
- ∴ 選択バイアスの指摘(方法論)は正しかったが、そこから「転移する」と読んだ結論は誤り。**両方の軸が的外れだった**。

### 次手(推奨)

**`uk_d` / `exp195_d` / `winner211_d` を抜いた純 PF族 e221 で再学習**
(残す = `f221_d`(k16 露出は g で narrow なので可) / `f221_anchor_d` / `sel_dc_d` / `cseg_d` /
`combined_d` / `stiff_d` / `f221_gate` / `f221_level` / `anchor_level`)。
- 根拠: PF族は public 有利(pf gap −1.26 / exp221 −1.198)。[[exp185]] の「UK抜きGBDT = gap −0.40」の再現を狙う。
- 副次: **UK の全井計算が消えて runtime も大幅短縮**(9h 逼迫も解消)。
- ⚠ CV は下がる公算(uk/exp195 は CV には効いていた)が、**判断軸は gap の回復**。

## 生成物

| ファイル | 内容 |
|---|---|
| `build_submission_nb.py` | ★提出NB生成(exp221 deploy patch + full249 セル + 組立)→ `submission_exp248_e221_nb.ipynb` |
| `train_save.py` | e221 5fold を学習・保存 → `models/fold{1..5}.txt` + `feature_columns.json`(263) |
| `smoke_arms.py` | ★NB の pf_arms を stored OOF と照合(6/7 bit一致)→ `artifacts/smoke_arms.csv` |
| `build_level_feats.py` | exp221系+geo の level 特徴を canonical 順で組立(parity 検証) → `artifacts/level_feats.parquet` |
| `run.py` | 4 variant を full249 レシピで再学習 → `artifacts/cv_variants.csv` / `oof_variants.npz` |
| `plots248.py` | ✅ variant CV / level・swing 分解 / corr天井(全て実測)→ `exp248_cv.png` |
| `fair_difficulty.py` | ✅ ★選択バイアスの検定(公平難易度で再検定)→ `exp248_fair_difficulty.png` / `artifacts/fair_difficulty.csv` |
| ~~`diag.py` / `plot_mechanism.py`~~ | 🔴 **削除済**(best52 代理の推定LB は選択バイアスで撤回。`exp248_transfer.png` / `exp248_mechanism.png` も削除)|
