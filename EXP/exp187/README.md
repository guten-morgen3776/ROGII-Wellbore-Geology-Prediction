# exp187 — 最終手段: exp179 light の selector-PF を我々の exp169 Blend C に差し替え

> ユーザ依頼(2026-07-04): exp179 light(lb7295 + de-shrink + projection = **実LB 7.211**)の GBDT・後処理は据え置き、
> **lb7295 内の弱い selector-PF(sub_2)だけを我々の強い exp169 Blend C に差し替える**。我々の Blend C の方が優れる
> ので LB を更新できるはず。実装は exp187。

## lb7295 の構造と差し替え点

`lb7295 = 0.55·sp45 + 0.45·fleongg`、`sp45 = projection(0.3·sub_1 + 0.7·sub_2)`。
- **sub_1** = LGB×3+CB×2 ridge stack(GBDT, honest 10.365)= 据え置き。
- **sub_2** = 128-seed PF lik-ens + 14-beam + selector(公開の selector-PF, honest 10.445)= ★**我々の exp169 Blend C(CV 9.77 / LB 8.593)に差し替え**。
- **fleongg** = 3-LGB + likpf ridge stack(honest 9.302)= 据え置き(自前 likpf, sub_2 と独立)。
- 後処理 = **exp179 light**(de-shrink α1.10 + exp094 projection deg4/raw_w0.40)= 据え置き。

## ★OOF 見積り(swap は改善する)

sub_2(10.445)→ Blend C(9.778)で線形近似 `lb7295' ≈ lb7295 + 0.55·0.7·(BlendC−sub_2)`:
- **lb7295' honest CV = 8.846**(lb7295 9.136 から −0.29)。
- +de-shrink1.10+projection: **8.728**(exp179 light base 9.059 から −0.33)。
- exp179 light は CV9.059→実LB7.211(favorable draw LB−CV≈−1.85)。CV −0.33 が draw で乗れば **推定 LB ~6.9-7.1**(7.211 更新)。
- ⚠ Blend C は UK rescue を含み sub_2(純PF)より僅かに favorable度低い(−1.18 vs ~−1.5)ので draw は少し弱まりうる。

## 実装(TIMEOVER 回避 = sub_2 を「差し替え」=公開selector-PFを計算しない)

★**exp179 aggressive は lb7295 + exp169 で 9h 超過**した。exp187 は **公開 sub_2(~2-3h)を計算せず Blend C(~1-2h)に置換**するので
lb7295 より軽くなり ≤9h に収まる見込み。NB 構成(cell18-19 の公開 sub_2 deploy を Blend C に置換, fleongg の likpf は独立で不変):
- **Part A**: exp169 Blend C(CELL_ENV/ENGINE/GATE_C/DEPLOY)→ `blendC_df`。
- **Part B**: lb7295 cells 1-17(setup + sub_1 GBDT)。
- **inject**: `sub_2 = blendC_df`(公開 sub_2 を捨て Blend C を使用)。
- **Part C**: lb7295 cells 20-37(sp45=proj(0.3·sub_1+0.7·BlendC)+ fleongg + 0.55/0.45 blend)。
- **Part D**: exp179 light 後処理(de-shrink α1.10 + projection)。

## 提出NB(`submission_exp187_swap_nb.ipynb`, 48セル)

- **new/changed 部の smoke PASS**: Part A(exp169 Blend C)→ blendC_df(14151, mean 11903.6=exp178 Blend C と一致)/ Part D(de-shrink+projection)= 合成 lb7295' で全点処理・NaN0。
- lb7295 中間(cells1-17=sub_1 GBDT / cells20-37=fleongg)は **koolbox 必要=Kaggle でのみ実行**(=あなたが 7.211 を出した公開NB そのまま・不変)。
- ⚠**留保**: (1)namespace(exp169 先行→lb7295 が自前関数を再定義=[[exp178]] パターン, ローカル未検証=koolbox)。(2)TIMEOVER は公開 sub_2 を捨てる分軽い見込みだが 100% 保証でない(逼迫時 Part A `N_SEEDS`=64)。(3)est LB ~6.9-7.1 は線形近似の見積り(sp45 内部 projection の非線形で多少ズレるが方向は明確)。

## ★実 public LB(2026-07-05)= 7.618 = 🔴改悪(swap は逆効果)

exp179 light(lb7295 unchanged)7.211 → exp187(swap)**7.618, +0.41 悪化**。OOF 見積り(CV −0.33改善→LB改善)は**外れた**。

**★機序(UK が public を罰する法則がまた効いた)**: Blend C(selector + **UK rescue**)は sub_2(純PF selector)より
**CV は良い(9.77 < 10.445)が favorable度は低い**(Blend C LB−CV −1.18 vs 純 selector-PF ~−1.5)。
swap で **CV は −0.33 改善したが favorable draw が −1.85→−1.1 に減衰(−0.74)** → 差引 **LB +0.41 悪化**。
= [[exp185]]/[[exp178]] と完全同一機序(**我々の CV 優位は UK 依存、UK は [[exp175]] 軸2 で public を罰する**)。
**★教訓: lb7295 の "劣る" 純PF sub_2 は public では我々の Blend C(UK入り)より優れる**(CV では負けるが favorable draw が強い)。
もし swap 先を **UK抜きの純 selector-PF**(exp166, より favorable)にしていれば改善しえたが未検証。**exp179 light 7.211 が依然 public 最良**。
私の OOF 見積りは CV しか見ず favorability 変化を過小評価した(caveat には書いたが軽視)= [[exp185]] の推定器教訓の再発。

## ファイル
- `build_swap_nb.py` → `submission_exp187_swap_nb.ipynb`。
