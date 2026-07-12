# exp225 — exp223 HMM と PF系アームの残差相関 & ブレンド上積み

## 目的
exp223 HMM(GPU化は [[exp224]] で完了)を本線に入れる価値があるか。ユーザ着眼:
**WARP は手法が別クラスで脱相関自明。気になるのは PF family との相関** — exp219/exp211 は既に
多数の PF 亜種(base/stiff/combined/beam/selector/selector_decorr/cseg)をブレンドに使っている。
HMM はこれら PF 系と **PF内部の相関床(~0.88, [[exp203]])に近い=冗長** か、**十分下回る=上積み余地** か。

## データ整列(検証済み)
`exp213/oof_pf_arms.npz`(PF系, relative frame)/`exp222/oof_cseg.npz`(cseg)/`exp223/cv773_hmm.npz`(HMM, absolute)。
per-point well 一致・within-well の (true−target) は定数offset(std<3e-4)→ **残差 = pred − 各自target** で frame不変・比較可能。
ゲートは `winner211 = (1−g)·selector_decorr + g·uk`(maxΔ 2e-12, g発火62井)で厳密再構成でき、
exp219 winner = `(1−g)·(0.65·selector_decorr + 0.35·cseg) + g·uk` = **9.3577**(exp219記載 9.3519 と一致)。

## 結果

### 1. HMM は PF系から強く脱相関(冗長でない)
残差(誤差)相関 ρ(HMM, arm):

| arm | ρ(HMM) | arm | ρ(HMM) |
|---|---|---|---|
| base | 0.579 | selector_decorr | 0.555 |
| stiff | 0.571 | **cseg**(最も近い) | **0.461** |
| combined | 0.568 | pf160(exp160) | 0.579 |
| selector | 0.544 | **winner211** | 0.513 |
| beam | 0.251 | **winner219**(現本命) | **0.511** |
| — | — | uk(非PF) | 0.226 |

**PF内部の残差相関(亜種同士21ペア): 平均 0.768 / 中央 0.848 / 範囲[0.396,0.990]**。
→ **HMM の PF7本平均 ρ=0.504 は PF内部床(0.85/0.88)を大きく下回る**。cseg(HMMと同じく平滑寄り)ですら 0.46。
per-well RMSE相関も 0.45–0.53。**HMM は PF-class だが質的に別軸=冗長でない**。

### 2. exp219 winner に足すと大幅上積み(頑健)
`w·HMM + (1−w)·winner219`:

| | pooled RMSE | Δ |
|---|---|---|
| winner219(現本命) | 9.3577 | — |
| **+HMM (w=0.34)** | **8.7179** | **−0.640** |
| nested OOS(半分でw学習→他半分) | 8.7362 | −0.622(w 0.30/0.36 安定=非overfit) |

**bootstrap(井) Δ mean −0.634, CI95 [−1.196, −0.136], P(改善)=0.996**。winner211 でも 9.579→8.859(−0.72)。

### 3. 上積みは tail-weighted(favorable-draw クラス)+ 機序は PF発散井の救済
**top10井 が SSE削減の 99%**(改善井 542/773=70%)。= exp219/exp201 と同じ fat-tail クラス。
機序: HMM は厳密marginalizationで **seed発散を構造的に回避**([[exp223-hmm-smoother-decorrelated-not-better]])→
PF が破綻する ~10 発散井を救済。tail集中は機序的に自然(ノイズでなく実体)。

## 結論
🟢 **HMM は本線投入価値あり(GO シグナル)**。
- **冗長でない**: PF全亜種と ρ0.46–0.58(PF内部床0.85–0.88を大きく下回る)。WARP同様の別軸だが **PFの発散井を直接救う**方向。
- **上積みは実(nested/bootstrap 確認)**: winner219 9.358→8.718(−0.64)。honest CV は private忠実指標([[exp178]]2軸)。
- ⚠ **tail-weighted**(top10井支配)= PF-family favorable-draw クラス([[feedback-thin-tail-is-variance-not-zero-expectation]]:
  即NO-GO でなく honest CV+bootstrap で判断→ P(改善)0.996 は GO 相当)。**LB転移は要提出**(exp219は 9.35→LB8.098, LB−CV−1.25)。
  もし同率で転移なら winner219+HMM 8.72 → **LB ~7.5 圏= team最良 7.348 更新の芽**。

## 追補: WARP との相関（[warp_corr.py](warp_corr.py)）
WARP(exp207純GR, oof_raw)を追加。整列検証済(exp207 true==exp223 true maxΔ5e-4, standalone 11.31再現)。

- **ρ(HMM, WARP) = 0.259** = HMMとWARPは**互いに強く脱相関**(別軸同士。ユーザ予想通りWARPは手法別クラス)。
- PF系平均: **HMM 0.546 / WARP 0.409**(WARPの方がさらにPFから遠い=非PF)。
- 特徴的: **ρ(WARP, uk)=0.575**(WARPはUK/krigingと近い=非PFの平滑系)vs **ρ(HMM, uk)=0.226**(HMMはUKと遠い)。
- → **HMM は PF発散井を救う軸、WARP は GR-warping(UK寄り)軸で、両者は重ならない(ρ0.26)**。
  = exp222 に **HMM と WARP を両方入れても冗長でない**(私が挙げた「HMMがWARPと重なる懸念」は否定)。full-blend でも HMM の増分は残る公算。

## 次手
1. **exp222 本線ブレンドに HMM アームを追加**(2-way proxy でなく多アーム Gram で再最適化。WARP/CNN と一部重なる可能性ありゆえ full-blend の marginal uplift を要実測)。
2. **提出で LB 転移確認**(HMM OOF は exp224 の GPU版 `cv773_cuda.npz` で本番も高速生成可)。

## 生成物
- [analyze_corr.py](analyze_corr.py)(相関) / [robust.py](robust.py)(nested/bootstrap/tail) / [exp225_hmm_pf_corr.png](exp225_hmm_pf_corr.png)
