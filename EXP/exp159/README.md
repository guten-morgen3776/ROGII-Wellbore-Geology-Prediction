# exp159 — PFの照合(尤度)を「1点GR」から「多角化」しても効くか

## 仮説(ユーザ)

現状のPFはマッチングが **各MDステップで1点GRのみ** の照合になっている。
照合の方法を **多角的**(窓/プロファイル, 勾配, 多尺度=平滑, 多参照, ロバストkernel)にすれば、
より適したマッチング(=より鋭く一意な位置決め)ができるのではないか。これを検証する。

## 現状PFの照合(=検証対象)

[EXP/exp011/predict_min.py:122-124](../exp011/predict_min.py#L122-L124) /
[EXP/exp149/run_pf_kde.py:110-111](../exp149/run_pf_kde.py#L110-L111):

```python
eg = np.interp(tvt_p, tw_tvt, tw_gr)      # 粒子の仮説TVTでの型井GR(期待値)
d  = (gr_v[i] - eg) / gs                   # その1点の残差(観測GR - 期待GR)
lk = np.exp(-0.5 * np.minimum(d**2, 600.)) # 1点ガウス尤度
```

各ステップで **瞬間の1点GR** だけを使う。直近のプロファイル(系列の整合)は捨てている。

## 検証の鉄則(本expで守ったこと)

- **honest CV は必ず full 773**(部分集合は重テールPFで楽観化する, exp012)。
- 集計の正しさは **flat persistence pooled = 15.9099** 一致で検算(本exp screen=15.890✓)。
- PF系のhonest改善は **thin-tail で LB非転移** が常(exp132/133/124)。採否は diffuse RMSE でなく
  **①dSSE-tail ②excl-divergent ③spatial-holdout** で判定する。

## アプローチ: 機構screen(安価・上界)→ ライブPF(dynamics)

重い128-seed PFを総当たりする前に、**漏れ無しの oracle 機構screen** で「窓/多チャネル化が
そもそも照合を鋭くするか」を全773で安価に判定(exp074 dominance / exp122 oracle-valley と同系)。
静的screenで測れない **dynamics(粒子発散の抑制)** は別軸なので、ライブPFで直接測る。

---

## 0. 前提確認: プロファイルに信号はあるか(肯定的)

評価ゾーンで真TVTは **中央値 26ft レンジで変動**(平坦でない)。観測ラテラルGRと型井GR@真TVTの
**井別相関 中央値 0.67**(81%の井で>0.5)。→ GRプロファイルは型井構造を実際に辿る = 窓照合に
使える信号は **存在する**。よって仮説は「平坦TVTで原理的に無理」ではなく、定量検証する価値がある。

## 1. 機構screen(全773, 漏れ無し) → 図 [mechanism_screen.png](mechanism_screen.png)

### v2: 全帯域 同定力(事前なしでGR単独が絶対位置を当てられるか)
候補TVTを型井全帯域に張り(真値で制限しない)、各チャネルの rank-of-truth(真値の順位, →1.0が理想):

| channel | rank-of-truth | 解釈 |
|---|---|---|
| **point(現状1点)** | **0.816** | 最良 |
| smooth(平滑) | 0.774 | 1点より悪い |
| **NCC窓(level不変)** | **0.506** | **ほぼランダム** |
| comb(結合=多角化) | 0.733 | 1点を**希釈して低下** |

→ 窓NCCは形状照合としてランダム、結合は1点情報を薄める(exp091の希釈トラップ再現)。

### v3: PF忠実版(局所×持続事前でレベルを推定 = PFの動作レジーム)
オフセット格子を **真値でなく持続予測中心**(漏れ無し)。事前強度σpを振り、レベル推定RMSE(低いほど良):

| variant | 平坦(純GR) | **σp=24(動作点)** | σp=12 | σp=6 |
|---|---|---|---|---|
| **single(現状1点)** | 21.70 | **8.75 ←最良** | 12.96 | 14.13 |
| win61 | 20.68 | 9.43 (+0.68) | 12.51 | 13.85 |
| win201 | 18.78 | 10.45 (+1.70) | 11.98 | 13.33 |
| win61+平滑(多角化) | 20.48 | 9.74 (+0.98) | 12.47 | 13.77 |

→ **持続事前がレベルの主役(8.75)。窓を足すと動作点で必ず悪化**。窓が勝つのは「純GR(18-21ft)」
「過剰に狭い事前」など既に劣る領域だけ。これは「GRは弱く偏ったレベル推定器で、良い事前にGR重みを
増やすと却って悪化する」(exp097/exp098)の再確認。persist-proxy=15.890≈15.91で集計も検算済。

**機構結論: 多角化(窓/平滑/結合)はマッチングを鋭くしない**(oracle上界で全773・漏れ無し)。
GRがスケール不変な赤色雑音で非一意なのは「粒度」でなく「信号」の問題([[exp090]][[exp073]][[exp074]])。
oracleで超えないので、真PF(=oracleより悪い)も超えない=**必要条件で NO-GO**。

## 2. ライブPF(全773, honest CV) — dynamics軸の直接確認

機構screenはレベル同定の上界。粒子発散の抑制という dynamics 効果は静的に測れないので、
exp149 baseline を bit-exact 継承し **尤度(照合)だけ** 差し替えてライブ計測:

- `t3/t5/t8`: **Student-t emission** `lk=(1+d²/ν)^(-(ν+1)/2)`(滑らかな重テール。誤modeへの自信過剰な
  collapse を抑えうる唯一の未検証kernel。現状の `min(d²,600)` は硬いクリップのみ)
- `multichan`: 同一点で **raw + 平滑(>32ft) の2ch**
- `window`: 直近Wステップの **粒子自身の軌跡** に沿った平均二乗残差(=多点プロファイル照合)

→ 結果は下記(計測中)。per-well SSE/sumerr を保存し transfer screen にかける。

### 結果(Pass A 全773, 128 seed 確定 / sanity persist=15.9067≈15.91 ✓ / baseline=11.08=既存PF bit一致)

| motion | pooled | between | within | vs baseline | 転移判定 |
|---|---|---|---|---|---|
| baseline(現状1点) | 11.081 | 8.450 | 7.169 | — | — |
| t3 (Student-t ν=3) | 11.103 | 8.490 | 7.155 | +0.022 | 利得なし |
| t5 (ν=5) | 10.769 | 8.239 | 6.935 | −0.312 | ❌ thin-tail |
| **t8 (ν=8)** | **10.725** | 8.160 | 6.961 | **−0.356** | ❌ thin-tail |
| multichan(2ch) | 13.738 | 10.408 | 8.967 | +2.657 | 希釈で悪化 |

- **multichan(多チャネル emission)= +2.66 大幅悪化** → ライブでも「多角化=情報の希釈」を確認(機構screenと一致)。
- **Student-t は honest 小改善(t8 −0.36)だが thin-tail**: 利得の110%が上位<10井に集中、井別RMSE変化の
  中央値≈−0.02、**発散井(>30)を除くと −0.36→−0.06 に消失**。exp132/133/124 のLB非転移シグネチャ。

### t8 の downside(層別, 全773) — 「正常井で悪化しないか?」の検証

| 層(baseline RMSE) | 井数 | base | t8 | Δ |
|---|---|---|---|---|
| 0–8(易) | 521 | 4.772 | 4.794 | **+0.022 悪化** |
| 8–12 | 119 | 9.893 | 9.922 | **+0.029 悪化** |
| 12–18 | 75 | 14.686 | 14.605 | −0.082 |
| 18–30 | 42 | 23.582 | 23.189 | −0.393 |
| >30(発散) | 16 | 41.924 | 38.391 | −3.533 |

- **易井(RMSE<12)=全体の83%で t8 はわずかに悪化**。さらに良好井を破壊する例(6.85→17.06ft, 3.02→10.36ft)。
- 機序: robust kernel は**GRの引き戻し力を全井一律に弱める** → (a)GRが誤誘導の発散井は救うが
  (b)GRが正しく錨打ちの良好井は漂流して**新規発散**。net thin-tail + 新規破壊。
- 「testが正常井ばかり」仮定では t8 は LB わずか悪化(<12: +0.023, <15: +0.007)。**free option でなく賭け**。

### Pass B(window 多点照合)= 機構screenで上界NO-GO のため安価ライブは打ち切り。multichan(多角emission)の
ライブ大幅悪化が「多角化 emission は効かない」を既に直接実証しているため、window単体の確認は冗長と判断。

## 3. アンサンブル(凸ブレンド) — ユーザ仮説「手法ごとに良/悪井が違うなら全部ブレンド」

t8 standalone の downside(易井税+破壊)は **凸ブレンドなら構造的に消える**([[exp152]]: 凸ブレンドは
誤差≤max(arm)・破滅井を新生しない)。baseline+t5+t8 の per-point 予測を保存し最適凸ブレンドを評価中。

### 結果(全773, 64 seed) → 図 [blend.png](blend.png)

| 構成 | pooled | vs baseline |
|---|---|---|
| baseline単体 | 11.008 | — |
| t8単体 | 10.802 | −0.206 |
| baseline+t8 最適(t8重み0.75) | 10.780 | −0.228 |
| **3-way 最適(base0.10 / t5 0.30 / t8 0.60)** | **10.736** | **−0.272** |

- ブレンド曲線は**端でなく内点に最小**(t8重み~0.75) → カーネルごとに良/悪井が違い、混ぜると両端を上回る=
  **アンサンブルの利得は実在**(ユーザ仮説は方向として正しい)。
- ただし downside は**部分的にしか消えない**: 最適blendは75%がt8なので易井(RMSE<8, 67%)に **+0.015の税**が残り、
  最悪破壊も t8 +15.8ft → blend +11.8ft と**減るが残る**。利得は依然 8–30ft の中〜難井に集中(thin-tailを薄めた版)。
- **重要**: これは全部 PF arm 内部(~11ft)の話。deployed の本命は U2Net/HGB/blend(~8.2–9.1)で **PFは出していない**。
  PF arm を −0.27 改善しても、それを ship しない限り LB はほぼ動かない。手法多様性の本命は [[exp152]](8.019)。

## 4. 提出(LB転移の実地確認) — ユーザ判断で提出

honest CV で利得が出た2変種を提出して LB 転移を見る。ベース=exp011 deployed(可視井=物理 / 隠し井=PF)、
**変更は PF 尤度カーネルのみ**(`gauss` は exp011 と **bit一致**を検証済, max|diff|=0)。

- [submission_t8_nb.ipynb](submission_t8_nb.ipynb) — PF を Student-t(ν=8), 128 seed。honest 10.73(−0.36)。
- [submission_3way_nb.ipynb](submission_3way_nb.ipynb) — PF 3-way凸ブレンド 0.1·gauss+0.3·t5+0.6·t8, 64 seed。honest 10.74(−0.27)。
- どちらも外部attach不要・CPU・出力 submission.csv。sample(3井)で実行検証済(14151行, id一致, NaN無, ~16-19s/井)。

### CV→LB 転移の公平な定量化(boot_transfer.py / [boot_transfer.png](boot_transfer.png))

★**重要な訂正(ユーザ指摘)**: 「thin-tail=非転移」と決めつけるのは誤り。現状PF自体が CV11.08→LB9.15(−1.93)=
**public 52井が favorable draw(テール過少, ~21%ile)**で、private 148井は full分布(~11)へ回帰する(cv_lb_scores 既述)。
つまり **thin-tail は「小標本での高分散」であって「期待値ゼロ」ではない**。bootstrap(773井から非復元抽出):

| 変種 | full-773 Δ(=private期待値の最良推定) | P(改善)@52井 | P(改善)@148井 | P(明確悪化>+0.2)@52 |
|---|---|---|---|---|
| t8(128seed) | **−0.353** | 68% | **84%** | 10% |
| 3-way blend(64seed) | **−0.272** | 76% | **91%** | 6% |

- 期待Δは全標本サイズで**一貫して負=改善は実在**。public LB(52井)は分散大(t8 p5−2.1〜p95+0.3)で
  **flat/微悪化に出るのは標本ノイズの範囲内**(exp132/133のpublic flat はこれで説明可, 真の改善否定でない)。
- **private(148井)では 84-91%で改善**=最終順位の private では高確率で効く。**blendはt8より安全**(downside分散小)。
- ★**project 既定ルール「最終提出を public LB で選ぶな(重テール罠)」と整合**。判断軸は honest CV(堅実に負)であって noisy public LB でない。
  → 提出後 public LB が flat でも**却下しない**(public は favorable draw)。private 視点では正当な候補。

## 結論(仮説3点)

1. **多角的照合(窓/多チャネル/勾配)= NO-GO(確定)**。機構screen(全773・漏れ無し・oracle上界)で
   1点照合を鋭くせず、ライブ multichan も +2.66 悪化。非一意性は粒度でなく信号(スケール不変赤色雑音)の問題。
2. **ロバスト化(Student-t)= honest 期待改善は実在(t8 −0.35)**。利得はテール寄りで易井に薄い税(+0.02)+稀な破壊を
   伴うが、bootstrapで private(148井) **P(改善)84%**=「thin-tail=非転移」は誤りで**期待値は堅実に負**。public LBは
   高分散で flat に出うる(favorable draw)が、project ルール通り **honest CV で判断**=正当な候補。→ 提出。
3. **アンサンブル(凸ブレンド, ユーザ案)= 利得実在(3-way −0.27)かつ t8より安全**(downside分散小・破壊緩和・
   private P(改善)91%)。ユーザ直感が定量的に裏付けられた。ただし PF arm 内部(~11ft)で deployed(U2Net/HGB ~8.2-9.1)
   には PF不出ゆえ LB 寄与は限定的。robust の productive 活用は **robust-likpf を stack 特徴へ**([[exp143]]路線, 未検証)。

### 私(Claude)の判断バイアスの記録
当初「thin-tail→非転移→NO-GO」と過度に悲観した。ユーザ指摘「CV>LB自体がthin-tail由来、公平に評価せよ」が正当で、
bootstrapで**期待改善は実在・private高確率転移・public flatは標本ノイズ**と訂正。"thin-tail"は分散の話であり期待値否定でない。

## ファイル
- `mechanism_screen.py` (v2 全帯域同定力) / `mechanism_screen_v3.py` (v3 PF忠実レベル) / `plot_mechanism.py` → `mechanism_screen.png`
- `run_pf_likelihood.py` (ライブPF, exp149継承+尤度変種: baseline/t3/t5/t8/multichan/window) / `run_all.sh`
- `blend_run.py` (baseline/t5/t8 の per-point 予測保存) / `blend_analyze.py` → `blend.png` / `blend_summary.json`
- `build_submissions.py` → `submission_t8_nb.ipynb` / `submission_3way_nb.ipynb` (提出用, gauss bit一致検証済)
- `analyze_transfer.py` (dSSE-tail / excl-div / spatial-holdout)
- 結果: `results_cheap.txt` / `pf_likelihood_per_well.csv` / `mechanism_*_summary.json`
