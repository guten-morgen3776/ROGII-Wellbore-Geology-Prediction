# exp208 — typewell reference term の「localization 経路」調査（exp131 の未検証ギャップ）

## 背景・問い（2026-07-09, ユーザ依頼）

STRIDE writeup（Shrey Gandhi, LB≈5.7）は **typewell reference term**（既知区間で
自坑井GRと型井GRのレベルoffsetを較正して型井GRカーブをずらす）を「除去すると **−1.26ft**」
と報告。だが我々の [[exp131]] ① は同一演算を **NO-GO**（pooled マッチRMSE +1.0悪化, α*≈0.02,
corr(Δ_known,Δ_eval)=−0.115）と判定済み。さらに [[exp142]]/[[exp157]] は物理前提
（instrument offset）も否定（TLS=1.0, 共有型井 p=0.58, 環境R²=0.012）。

**しかし** exp131 は **固定＝真深度での GRマッチ残差RMSE(API)** しか測っていない。
writeup の term の価値は「**探索デコード内で、レベルズレが尤度の argmax を系統的に
誤った深度へ引きずる（localization bias）のを防ぐ**」点で、これは exp131 の固定深度診断が
**構造的に盲目**な経路。「一概に切り捨てられない」ため本 exp で localization 経路を正面から測る。

**現行PF確認済**: [pf_ref.py:37-38](../exp160/pf_ref.py#L37-L38) の emission は
`(gr_v[i] − typewell_GR(τ))/gs` で **per-well レベル補正なし**＝現行PFは exp131 の
「raw 型井」ケースそのもの。この term は deployed decode に**未実装の未検証レバー**。

## 調査軸

- **A. 機序の存在（emission localization 感度）**: レベルoffset Δ が emission-MAP の
  argmin TVT をどれだけ動かすか。dynamics 抜き proxy を λ(persistence prior 強度)で
  swept し、offset 補正の pooled RMSE 効果を見る（上界）。
- **B. ★決定的: 実PFオラクル**。型井GRに **真offset Δ_eval** を注入して実PF(numba_grid,
  128seed)を773で回し、pooled TVT-RMSE が baseline から動くか。動けば
  「exp131のNO-GOはデコードに拡張しない＝localization headroom 実在」。動かなければ
  「持続性priorが localization を減衰、term は我々のデータで無力」。
- **C. leak-free 転移**: Δ_known（全既知ラテラル, exp131）vs Δ_heel（PS近傍のみ）の
  corr(・, Δ_eval)。局所推定なら転移するか（exp130/131② の「定数でなく局所」教訓）。
- **D. leak-free PF**: 上で headroom & 転移があれば Δ_known/Δ_heel 注入PFで実利を測る。

## スクリプト

- `probe.py` … A(emission localizer λ-sweep) + C(offset 転移) + 図。dynamics 抜き proxy。
- `pf_ab.py` … B/D。実PF(numba_grid)を offset 注入して773 honest A/B。

## 結果

### C. offset 転移（`probe.py`, 769井, 確定）→ leak-free 較正は不可

| offset 種 | \|Δ\| median | corr(・, Δ_eval) |
|---|---|---|
| Δ_eval（真・オラクル） | **1.19 API** | — |
| Δ_known（全既知ラテラル, exp131①） | 2.86 API | **−0.110**（exp131 −0.115 再現） |
| Δ_heel150（PS近傍） | — | −0.111 |
| Δ_heel300 | 3.67 API | **−0.138** |
| Δ_heel600 | — | −0.123 |

- **真offsetは小さい**（median 1.19 API）のに leak-free推定は大きくノイジー（known 2.86 / heel 3.67）。
- **全推定が真offsetと反相関**。★「PS近傍で局所推定すれば転移する」仮説は**棄却**（heelはむしろ悪化）。
  → per-well 定数offsetの leak-free 較正は、全既知ラテラルでも局所でも不可。exp131 を再現・拡張。

### A. emission-MAP localizer（dynamics 抜き proxy, `probe.py`, 376万点, 確定）

| λ(prior強度) | raw | +Δ_eval(oracle) | +Δ_known |
|---|---|---|---|
| 0.0（GRのみ） | 334.1 | +6.4 | +10.8 |
| 0.001 | 15.67 | **−0.01** | +0.07 |
| ≥0.01 | ~15.61 | −0.01〜−0.00 | ~+0.00〜+0.02 |

- λ=0（純GR）は非一意で 334ft 破綻（GR-registration 天井の再現）。**持続性priorが入った瞬間に
  予測はpersistenceに支配**され、oracleでも −0.01ft。→ **memoryless proxy では localization headroom ≈ 0**。
- ★但しこれは**逐次累積を捉えない proxy**。実PF(下記smoke)は proxy と挙動が違うため、
  writeup が強調する「系列全体の自己修正」経路は実PFで測る必要（＝Part B）。

### B. ★実PF A/B（`pf_ab.py`, numba_grid 128seed, フル773 確定）

| arm | pooled | Δ vs raw | bootstrap 95%CI | 判定 |
|---|---|---|---|---|
| raw（現行PF） | **10.7248** | — | — | canonical 10.7248 完全再現✓ |
| **eval（真offset, oracle）** | **10.2959** | **−0.429** | [−0.883, −0.064] | **有意に改善** |
| known（exp131①, leak-free） | 11.3308 | +0.606 | [−0.200, +1.379] | 0跨ぎ（害寄り） |
| heel（PS近傍, leak-free） | 12.0292 | +1.304 | [+0.307, +2.275] | 有意に害 |

persist 15.9099（exp001一致=集計健全）。**oracle が −0.43ft 有意改善**＝exp131 の固定深度テストが
盲目だった **localization headroom は実在**。memoryless proxy(−0.01)と実PF(−0.43)の差＝逐次累積。

### B'. oracle headroom の機序・頑健性（`analyze.py`, `analyze.png`）

- **機序確認**: per-well oracle gain を真offset |Δ_eval| で層別 → pooled Δ が
  0-1API **−0.19** / 1-2 **−0.08** / **2-4 −1.44** / 4+ +0.15。★**中〜大offset井(2-4API)で局所化
  バイアスが大きく、そこを直すと大改善**（機序と完全整合）。極大offset(4+)は型井対応自体が破綻し不応。
- **集中度（fat-tail）**: oracle改善58% / 悪化42%。net SSE削減の **127% が上位2%(15井)** から
  ＝**少数の高offset井が牽引**、中央井では小〜微負。→ −0.43 は「全井が薄く良くなる」でなく
  「一部の高offset井が大きく救われる」型。

## 結論・採否

🟡 **メカニズムは実在（writeup は正しい）／ 🔴 我々のデータでは leak-free 実現不可（exp131 のNO-GO判定は deployment では維持、但し"理由"を更新）**

1. **writeup の typewell reference term のメカニズムは本物**。真のGRレベルoffsetを直すと
   PFの深度localizationが改善し **oracle −0.43ft 有意**（高offset井で −1.44）。exp131 が
   「固定・真深度の残差」しか測れず**構造的に盲目だった探索localization経路**を実PFで実証。
   →「一概に切り捨て」は誤りだった（ユーザ指摘が正しい）。
2. **但し leak-free では実現不可**。真offsetは小（median1.19API）かつ pre-PS から予測不能
   （corr −0.11〜−0.14, 全推定が反相関; 局所heelはむしろ悪化）。leak-free注入は害
   （known +0.61 / heel +1.30）。→ **exp131 の NO-GO は deployment では維持**。但し理由は
   exp131 の「直すべきバイアスが無い」ではなく、**「直せば0.43効くバイアスは在るが、その量を
   leak-free に推定できない」**へ更新（＝より正確な機序理解）。
3. **writeup の −1.26（leak-free実現値）> 我々の oracle上界 0.43**。差の推定原因: 彼らの型井に
   より大きく安定した系統offsetがある/彼らの persistence prior が我々(MOM=0.998, 非常に硬い)より
   弱く localization 感度が高い。我々のPFは prior が硬いため offset の効きが小さい。

### 未消化（任意の次手）
- **D. prior強度sweep**: PN/MOM を緩めると oracle headroom が伸びるか（writeup の大きい数字＝
  弱prior仮説の検証）。伸びても leak-free 推定不能は不変なので deployment 価値は限定的。
- **E. joint推定**: per-well emission bias を pre-PS 定数でなく**デコード中に marginalize**
  （persistence prior が level↔depth 縮退を破る）。唯一考えうる realizable 経路だが大工事・投機的。

