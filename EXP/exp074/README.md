# exp074 — 「大きなスパイク(マーカー)だけ」のGRマッチングの上限(exp073続き)

## 問い

exp073 で **完全(全曲線)GRマッチング**は点単位で上限が低い(eval残差 std 11.6API、honest 13.4ft、
1/3失敗)と分かった。ユーザの問い:

> GR の中でも完全マッチングでなく **「大きなスパイクだけ」** のマッチングが気になる。
> 大きな distinctive スパイク(マーカー層)は横ノイズに埋もれず HW↔TW で転写され、
> 少数の鋭いマーカーで対比すれば上限は高いのでは?

真TVT が分かっている train 773井で、スパイクの **転写忠実度** と **スパイク基準マッチングの上限** を測る。

## 手法

GR の anomaly = `GR − rolling_median(baseline_win=41ft)`。スパイク = anomaly の局所極値で
prominence > 閾値(高GR/低GR 両極性, `scipy.signal.find_peaks`)。`prominence` の大小 = マーカーの強さ。

- **[1] スパイク在庫**: 型井あたりの強スパイク数・最大prominence・**dominance = top1/top2 prominence**。
- **[2] 転写忠実度**(build section, 真TVT既知): 型井の各スパイクが同じ真TVTで HW にもスパイクとして
  現れるか。prominence ビン別に **transfer率 / NULL率 / lift / 位置誤差 / 振幅比**。
  NULL = 誤整列(TWを+30ftずらす)での偶然一致率。**lift = transfer − NULL = 真の地質転写の正味**。
- **[3] honest シフトマッチ上限**: build / eval で δ* を探索(真値=0)。3モード比較 = **full曲線 /
  prominence加重 / スパイク位置のみ**。既定 ±40ft 探索(exp073準拠)。
- **[3b] 単一マーカー hard anchor**(ユーザ仮説の最強形): eval内で最も distinctive な単一スパイクで
  TVT を決める。**oracle**(真TVTで正しいTWマーカーに対応付け)/ **naive**(最大prominenceのTWマーカーに
  対応付け=correspondence未知)。
- **[4] lateral マーカー可用性**: eval の TVT帯(±wander)に強スパイクが在るか。

実行: `python3 exp074_spike_matching.py [--prom 40 --baseline-win 41 --match-tol 2 --shift-range 40 --tag default]`
(ローカル ~19秒)。出力: `summary_default.json`, `per_well_default.csv`, `per_spike_default.npz`, `fig_default.png`。

**★この結論は 4レンズの敵対的監査 + 8変種ロバスト性スイープを通している**(下記「検証」)。

## 結果(773井フル, ±40)

### [1] スパイク在庫
- 型井あたり強スパイク数 中央値 **38**、最大prominence 中央値 **154 API**。
- **dominance(top1/top2 prominence)中央値 = 1.10**(93%の井で <1.5)。
  ⇒ **マーカーは振幅で一意識別できない**(最大スパイクが2番目より1割しか大きくない)。後で効く。

### [2] ★転写忠実度 — 大スパイクほど合うか?(ユーザ仮説の直接検証)
| prominence | n | transfer率 | NULL率 | **lift** | 位置誤差中央 | 振幅比 |
|---|---|---|---|---|---|---|
| 15–25 | 25393 | 43% | 33% | **+10** | 2.0ft | 1.26 |
| 25–40 | 21752 | 55% | 33% | **+23** | 1.5ft | 1.01 |
| 40–60 | 13139 | 62% | 36% | **+25** | 1.0ft | 0.89 |
| 60–90 | 6151 | 65% | 37% | **+28** | 1.0ft | 0.82 |
| 90+   | 2915 | 70% | 33% | **+37** | 1.0ft | 0.77 |

- **lift(真の転写)は prominence で単調増(+10→+37 pts)** = **大きいスパイクほど HW↔TW で位置一致する**
  (ユーザ仮説◯)。位置誤差中央も 2.0→1.0ft と改善。
- ★**生の transfer率(43→70%)で語ってはいけない**: 誤整列NULLでも偶然 ~33%、別井対応でも ~10% 一致する。
  意味があるのは NULL 差し引きの lift。lift が単調増だから転写は本物。
- **NULL対照(決定的)**: prominence単調性は **正整列(δ=0)でだけ**現れ、誤整列(δ=±30)は bin間フラット(~33%)、
  別井対応(permutation)は ~10% フラット → **アーティファクトでなく真の地質転写**。
- 振幅比 0.77–1.26: 大スパイクは HW で TW の ~77% に減衰(横方向で弱まるが残る)。
- **最大マーカー登録誤差: RMSE 2.15ft / 中央値 1.0ft / 2ft以内 80%**(全773井で相手が8ft内に在る)。
- ⚠ 位置誤差中央値は「探索窓±8ft内で相手が見つかったスパイク」条件付き(生存者バイアス)。
  未マッチは transfer率/lift 側で失敗計上済み。

### [3] honest シフトマッチ上限(TVT推定誤差 RMSE, ft) — 完全 vs スパイク
| zone | full曲線 | prominence加重 | スパイク位置のみ |
|---|---|---|---|
| build | **4.85** | 8.12 | 11.59 |
| eval | **10.30** | 9.07 | 25.53 |
| eval(+persist事前±15) | 3.46 | 3.26 | — |

- **build では full曲線が最良**(4.85ft)。スパイクに絞ると情報が減り悪化。
- **eval では prominence加重が full をわずかに上回る(9.07 vs 10.30, +1.24ft)が、これはテール低減のみ**:
  paired bootstrap で pooled RMSE 差は有意(P=0.998, 95%CI[+0.41,+2.08])だが、**井単位では full が勝つ方が多い
  (full勝ち55 / promW勝ち32 / 87井が相違)**。promW は少数の破滅的失敗(±40張り付き)を救うだけで、
  過半の井ではむしろ僅かに悪い = **本質的な上限改善でなくテール頑健化**。
- **スパイク位置のみ は全 zone で大幅劣後**(eval 25.53)。
- ⚠ eval_full の絶対値は探索幅依存(±30→7.2 / ±40→10.3)。±40 が honest(±30 は失敗テールclipで楽観化)。
  TW参照を5ft平滑すると exp073 の 13.4 と一致(本exp は非平滑)。**persistence(15.9)と同列の「上限」として読むなら ~10–13ft**。

### [3b] ★単一マーカー hard anchor(ユーザ仮説の最強形, n=653)
| 対応付け | RMSE | 中央値 |
|---|---|---|
| **oracle**(correspondence既知) | **9.84ft** | 4.3ft |
| **naive**(最大prominenceに対応) | **147.7ft** | 125ft |

- **完璧に correspondence が分かっても 9.84ft** = full曲線窓付き(~3.5–4.9ft)に劣後。
  単一マーカーは1点しか拘束できず、lateral の wander/不均質で精度が出ない。
- **naive は 148ft で破綻**: dominance≈1.10 ゆえ「最大スパイク=同一マーカー」の保証がなく correspondence が
  ほぼランダム。

### [4] lateral マーカー可用性
- 強スパイクが eval帯に在る井 = **97%**(帯内スパイク数 中央値4)。
  ⇒ **マーカーは在る。ボトルネックは可用性でなく correspondence(どれがどれか)。**

## 結論

ユーザの直感は **2つに分かれる**:

1. ✅ **転写忠実度は本物**: 大きな distinctive スパイクは真TVTで HW↔TW に忠実に転写される
   (lift が prominence で単調増 +10→+37 pts、最大マーカーは中央 1.0ft で登録、2ft以内80%)。
   「大スパイクは横ノイズに埋もれず転写される」は正しい。

2. ❌ **しかし「スパイクだけのマッチング」は完全マッチングを超えない**:
   - **単一マーカー hard anchor は oracle(完璧対応)でも 9.84ft** ≈ full曲線、naive は 148ft で破綻。
   - **スパイク位置のみマッチは 25.5ft**(full 10.3 に大幅劣後)、build でも full が最良。
   - prominence加重 full は ~1ft 改善だがテール低減のみ(過半の井ではむしろ悪化)。
   - **ボトルネックは『どのマーカーがどれか』= correspondence/association**。マーカーは97%の井に在り、
     位置忠実度も高いのに、**dominance≈1.10 で一意識別できない**ため転写忠実度を使えない
     (= correspondence を知るには結局 full曲線の文脈が要る → スパイク単独の優位が消える)。

### 総括
- **スパイクの位置忠実度は高いが、それを使うには correspondence が必要で、それこそが解けない問題**。
  ⇒ スパイクは「単独の絶対測位」には使えず、**full曲線マッチングの頑健化(prom加重で少数テールを救う)**か、
  **correspondence が別途確立済みのとき(build区間=full曲線が既に4.85ftで登録)のアンカー**としてのみ有効。
- これは exp073 の「GRは絶対測位でなく level補正に使え」を **スパイクに絞っても同じ**と示すもの。
  distinctive な大マーカーですら単独では絶対測位できない(correspondence の壁)。
  [[exp073-gr-match-ceiling]] / exp066-070「WHICH=幾何でGRでない」と整合([[exp066-which-is-geometry-not-gr]])。

## 検証(敵対的監査 + ロバスト性スイープ)

- **4レンズ敵対監査**(各エージェントが Bash/python で実データ再計算し反証を試行):
  - A(アーティファクト): NULL対照で転写の prominence単調性は **真の地質転写**(誤整列で消失)と確認 → hold。
  - B(コードバグ): look-ahead/eval mask/off-by-one/NaN/grid端を監査、**バグなし**。exp073 の 13.43 を独立再現し
    7.22(±30)→10.3(±40)→13.4(TW平滑) の差を完全分解 → C5 はバグでなくパラメータ差。
  - C(統計): **「promW>full」は±30では非有意(CI が0跨ぎ)** と指摘 → ±40で再評価しテール低減効果と確定。
    **dominance だけでは spike劣後を十分説明しない**(アンカー不足+無情報コスト)と指摘 → 本文反映。
  - D(完全性): ユーザ仮説の最強形(単一マーカーanchor)が未測定と指摘 → **[3b] を追加実装**(oracle 9.84/naive 148)。
- **8変種スイープ**(prom∈{25,30,40,60}, baseline∈{21,41,81}, tol∈{1,3}): 転写の prominence単調性=**全変種でTrue**、
  spike位置 ≫ full(常に劣後)、dominance 1.10–1.17 = **結論は全変種で頑健**(`summary_sw_*.json`)。

## 生成物
- `exp074_spike_matching.py` … 解析スクリプト(パラメータ化, `--shift-range`/`--smooth-eval` 等)
- `summary_default.json` / `per_well_default.csv` / `per_spike_default.npz`
- `fig_default.png` … 6パネル(転写vs NULL vs lift / 位置誤差 / 登録誤差 / eval完全vsスパイク / build / 可用性)
- `summary_sw_*.json` … ロバスト性スイープ
