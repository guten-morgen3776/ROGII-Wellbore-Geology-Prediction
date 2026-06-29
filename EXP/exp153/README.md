# exp153 — 近似式 / 問題の単純化（迂回路）の徹底調査

## 施策（ユーザ依頼・再指示）

> 「**近似式を見出す / 問題を単純化する**」という迂回路を指示したのに、結果がアンサンブルなのはおかしい。
> もっとちゃんと調査せよ。

→ **アンサンブルを一切使わず**、純粋に「clean な近似式 / 問題の単純化(reframe)」だけを、honest 773 CV で
徹底的に押した（5角度 × workflow `rogii-approximation-simplification`）。

## 結論（先に）

近似式の方向は確かに探索不足だった。押した結果、**exp116(12.15) を clean に上回る式が1つ見つかった = honest CV 11.935**
（diffuse, 転移~1:1）。**だが近似式は ~11.9 が天井**で、重モデル(8〜10)には届かない。理由を決定的に実測した:
**支配誤差=井別レベルoffset L\* は「空間 pure-nugget」かつ「GR不可視」**で、どんな clean covariate でも回収不能。
重モデルが床を越える唯一の手は likpf(PF GR照合の弱信号)を**結合**することで、それは式でなくアンサンブル的squeeze。
**→「なぜアンサンブルになるか」の答え=近似式の天井が11.9で、8へは弱い直交信号の結合でしか到達できないから**（逃げでなく式の到達限界）。

## 近似式/単純化の到達階層（honest 773 CV / 予測LB）★[exp153_hierarchy.png](exp153_hierarchy.png)

| 近似式 / reframe | 形 | honest CV | 予測LB | clean? |
|---|---|---|---|---|
| persistence | δ=0 | 15.9099 | 15.88 | ◯ |
| 地層分類 reframe | 地層→band TVT（geosteerで95%同層→persistenceに退化） | 15.88 | ~15.88 | ◯(無価値) |
| **exp116 ディップ式**（既存最良 clean） | `δ = −0.6·(ΔZ − b·ΔN)` | 12.15 | **11.989(実測)** | ◯ |
| EGFDL単一地層 GR勾配補正 | exp116 + α·EGFDL-grad | 12.153 | ~11.99(利得無) | ◯ |
| レベル単一化 `L_well+S(MD)` | 最適 L=0 = exp116 | 12.1526 | ~11.99 | ◯(診断) |
| **★新最良 3項式** | `δ = 0.56·(b·ΔN−ΔZ) + 0.66·likpf_lev + 0.19·idw_lev` | **11.935** | **~11.8** | ほぼ◯ |
| HGB / U2Net / stack（重） | — | 10.41 / 9.30 / 8.23 | 9.97 / 9.16 / 8.40 | ✗(draw-luck) |
| oracle ディップ+真レベル | 形式族の上界 | 7.62〜8.34 | — | — |

数値は独立再現済（[exp153_best_formula.py](exp153_best_formula.py): 12.171→11.995→11.935, coefs[0.56,0.66,0.19]）。

## ★唯一の clean な勝ち: 3項グローバル線形式（−0.21ft over exp116）

```
δ(MD) = 0.56·(b_pred80·ΔN − ΔZ)  +  0.66·likpf_level  +  0.19·idw_level      （delta空間）
TVT_pred = TVT_PS + δ
```
- 全項 leak-free・test利用可: ΔZ=Z−Z_PS / ΔN=MD−MD_PS（既知幾何）、b_pred80=近傍平面ディップ（exp116, LOO）、
  likpf_level=likpf(PF GR照合 honest OOF)の井別平均（exp143）、idw_level=近傍IDWレベル残差（弱）。
- 係数は**グローバル**にgroup-5fold OOFで fit（井別自由度なし＝3スカラのみ）。**fully diffuse**（median−0.06/421of773改善/
  worst-50除外でも−0.11生存）＝thin-tailでなく転移~1:1見込み。
- **gainは likpf_level がほぼ全て**（単独で11.99, 真レベル残差とのcorr0.215=唯一の clean lever）。idw項は−0.05のノイズ級。
- ⚠「simple」の注: likpf は128-seed lik-PFの**井別1スカラ要約**＝代数閉形式でなく前計算手続きの出力。**純閉形式は依然 exp116(12.15)**。
  この3項式は「clean & 解釈可能だが likpf スカラ1本だけ非代数」な最良。

## なぜ ~11.9 が天井か — 井別レベルoffset L\* の不可約性を決定的に実測

誤差分解（exp116式 12.1526² = between² + within² = **9.40²(レベル) + 7.70²(形状)**）＝**レベルが68%の支配成分**（独立再現67.4%）。
この L\* を消す2経路は両方 死んでいる:

1. **空間補間(IDW/group/krige) → 不可**: L\* は空間 **pure nugget**。最近傍 corr(L\*)=**−0.008**、LOO型井group平均との
   corr=**0.082**（独立再現）、semivariogramは全PS距離帯でフラット＝sill。だから全空間レベル推定子が L=0 に負ける。
2. **GRレベル登録(型井GR照合) → 不可**: corr(GR-shift, L\*)=**0.069**（高被覆190井でも0.053）。std一致(9.2≈9.1)だが
   **方向は無相関＝純ノイズ**＝exp073/090/122/151のGR過少決定の壁（dominance≈1.10, sd_post≈一様）を clean に再現。

likpf だけが corr 0.215 を持ち床を 12.15→11.94 へ動かす。それ以上の clean covariate は無い（corr≤0.07 ⇒ 88ft²の
between分散の<0.25%しか消せない、任意の単純レベル推定子の天井=12.1435）。**∴ 近似式は ~11.9 で確定的に床。**

## 各 reframe の結果（全て honest 773 CV で実測, NO-GO は機序付き）

- **EGFDL単一地層 reframe**（[exp153_vec_gradient.py](exp153_vec_gradient.py)）: 仮説どおり**posednessは劇的改善**（EGFDL限定 in-window
  dominance **1.845** vs 全列1.10、naive照合の破滅 282→50井）。**だが床は多峰性でなく** ①oracle天井4.36 ②cross-well GR忠実度12API(=exp073)
  ③13%の井は eval TVTが型井EGFDL範囲外。勾配補正の真残差corr=0.033(R²0.001)。**スコアには無価値**だが、「**geosteer地層に絞ると
  GR照合の一意性が大きく上がる**」は本物の構造的知見。
- **レベル単一化**（[exp153_level_collapse.py](exp153_level_collapse.py)）: exp116 が最適レベル単一化(L=0)。全 simple レベル推定子に L=0 が勝つ。
- **地層分類 reframe**（[exp153_leakfree.py](exp153_leakfree.py), [README_formation_reframe.md](README_formation_reframe.md)）: eval 95.2%がPSと同層
  (84.8%がEGFDL)→ラベルほぼ定数=persistence。oracle地層でも band化が連続信号を壊し悪化。

## 転移の角度（正直に定量）

clean式は転移~1:1（exp116 LB−CV −0.16）、重アンサンブルは脆い（full64 LB11.673失敗/exp124 thin-tail）。
**だが**: CV11.9の式がCV8.4のアンサンブルをprivateで上回るには、アンサンブルがCV→private で**+3.5ft以上劣化**する必要。
実測の劣化は+0.4〜0.8ft（exp124/144）。**∴ 期待値では式はアンサンブルを超えない**（式~11.8 / アンサンブル~8.4-8.8）。
式の価値は**スコアでなく robustness 保険**（信頼できる床）。

## 採否・次手

- 🔵 **知見（スコアレバーは弱い）**。近似式の天井=**11.935**（exp116から−0.21の clean win, 転移堅牢）。だが deployed 8.4 には遠い。
- **deploy判断**: 3項式は単体提出する価値なし(8.4に負ける)・arm価値も無い(likpfは重stackに既含=共線)。**純粋に robustness 保険**としてのみ。
- 純閉形式が欲しいなら **exp116(12.15/LB11.989)** が依然それ。
- **残る唯一の生きた割れ目**=likpfと直交し corr>0.22 を持つ leak-free な井別レベル信号。空間/GR/地層は全て死亡(corr≤0.07)。
  exp130/134のヒール建値tie を「マッチRMSEでなく between-レベルcorr」で測るのが最後の未検プローブ（前例的に corr~0.02-0.23 で再び壁の公算）。

## 成果物
- [hierarchy_plot.py](hierarchy_plot.py) → [exp153_hierarchy.png](exp153_hierarchy.png)（到達階層＋床の機序）。
- [exp153_best_formula.py](exp153_best_formula.py)（3項式11.935, 独立再現）/ [exp153_level_collapse.py](exp153_level_collapse.py)（pure-nugget+GR不可視）/
  [exp153_vec_gradient.py](exp153_vec_gradient.py)（EGFDL reframe）/ [exp153_leakfree.py](exp153_leakfree.py)（地層分類）ほか exp153_*.py 群。
- sub-README: [README_dip_plus_gr_level.md](README_dip_plus_gr_level.md) / [README_level_collapse.md](README_level_collapse.md) / [README_minimal_formula.md](README_minimal_formula.md) / [README_formation_reframe.md](README_formation_reframe.md)。
