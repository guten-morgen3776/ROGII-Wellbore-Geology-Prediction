# exp012 — PF + 信頼度ゲート付き persistence ブレンド(＋フル773検証での重要な訂正)

> 動機: [exp009](../exp009/) で PF-only(物理モデルNBの隠れ井エンジン)が honest pooled CV **9.445**(160井)で
> DWTスタック 10.40 を上回ると報告。PF は 25.6% の井で persistence に負ける高分散なので、信頼度ゲートで両取りを狙った。
> 元エンジン: [exp011/predict_min.py](../exp011/predict_min.py)。
>
> ★**結局フル773検証で前提が崩れた**(下記§4)。本READMEは①当初設計(160井) → ②フル773での訂正、の順で記す。

## 0. 最重要の結論(フル773で確定)

| 手法 | honest pooled CV (773井, リーク排除) | 出典 |
|---|---|---|
| flat persistence | **15.9099** | exp001 と完全一致 → 集計が公式773 CV と同一の確証 |
| **生PF (exp011)** | **11.0791** | ← 160井の 9.45 は**部分集合の楽観**だった |
| PF + global縮小 c≈0.78 | **10.57** | exp012 採用ゲート(−0.51) |
| PF + seed_std ゲート(ratio最良) | 10.50 | global への上乗せ ≈0(+勝ち井害増) |
| DWT スタック | 10.40 | docs(773 OOF) |
| **cloud-plane スタック(本線最良)** | **9.98** | [exp007](../exp007/) |

- **生PFのhonest CVは 160井 9.45 → フル773 11.08**。persistence は 160/773 でほぼ一致(15.60/15.91)するのに
  PF だけ大きくズレた = seed=0 の160井が **PFの失敗テールを取りこぼした楽観サンプル**(per-well Δ=0 の整合性検証でバグでないと確認)。
- **gated PF(~10.5)は DWTスタック10.40・cloud-plane9.98 に及ばない**。exp009 の「PFがスタックを上回る」は**部分集合の幻**で反転。
- **フル773では seed_std による per-well 信頼度ゲートは global 一律縮小への上乗せがほぼゼロ**(10.50 vs 10.57、しかも
  勝ち井ダメージ増)。160で見えた綺麗な分離(AUC0.82)は**部分集合の産物**。ゲートの実体は「PFは系統的に自信過剰→一律縮小」。
- **含意**: PF-gated は **standalone の提出改善にはならない**。価値は **アンサンブル多様性**(GBDTと直交する逐次状態空間モデル)のみ。

## 1. 調査(実装前) — PFが persistence に負ける度合い
160井 leak-free([analyze_loss.py](analyze_loss.py))→ フル773でも傾向は同様:

| 指標 | 160井 | フル773 |
|---|---|---|
| PF が persistence に負ける井 | 41/160=25.6% | 187/773=24.2% |
| 損害集中(最悪10井/30井 の余剰SSE) | 65% / — | 41% / 66% |
| オラクル天井 hard / soft | 7.85 / 6.90 | 8.98 / 8.47 |

## 2. 当初設計(160井) — seed_std ゲート ※後に部分集合特異と判明
PF を計装([gen_diagnostics.py](gen_diagnostics.py))し観測17信号で「PF負け」分離力を実測。160井では:
- **乖離量(dev)は無価値**(AUC0.38、勝ち井でも大)。最良信号 = **`seed_std_mean`(seed間不一致, AUC0.689)**。
- 特に「大負け井 vs 大dip勝ち井」分離が seed_std で最良(160井 AUC**0.82**、勝ち中央1.3/負け3.7)→ `c_hi=1.0`で勝ち井保護。
- 160井 honest CV: 9.445 → **8.831(k=0.20)**、大dip勝ち井(PFwin+22〜+63)を c=1.0 で温存、勝ち井最悪+2.12ft。

## 3. ★フル773検証 — 信号分離の劣化([calibrate.py](calibrate.py)/[final_gate_select.py](final_gate_select.py))
| 信号 | AUC(大負け vs 大dip勝ち) 160 | フル773 | 勝/負 中央値比 |
|---|---|---|---|
| `seed_std_mean` | 0.822 | **0.728** | 2.8x → **2.1x** |

フル773ゲートフロンティア(反復5-fold by-well CV):
| ゲート | CV pooled | 勝ち井最悪Δ | 評 |
|---|---|---|---|
| **global縮小 c≈0.78** | **10.57** | 11.4 | **採用**(1パラメータ・最頑健・勝ち井害最小) |
| ratio logistic(seed_std/dev) | 10.50 | 11.2 | −0.07だが勝ち井返上SSE↑ |
| seed_std shrink c_hi=1.0(160の推奨) | 10.85 | 14.6 | フルでは弱い |
| seed_std shrink c_hi=0.9 | 10.57 | 19.9 | 同pooledでも勝ち井害が global より大 |

→ **seed_std を入れる正当性が消えた**(global を pooled で抜けず・勝ち井害は増)。採用ゲート = **純 global 縮小**。

## 4. 本番実装([predict_min_gated.py](predict_min_gated.py))
- exp011 と PF/物理の数値完全同一、計装は `seed_std_mean` 算出のみ(診断印字用)。
- ゲート: `c = clip(GATE_C_HI − GATE_K·relu((seed_std−μ)/σ), c_lo, c_hi)`。
  **フル773較正の確定値: `GATE_C_HI=0.78, GATE_K=0.0`(= 純 global 縮小 c=0.78), `μ=2.1759, σ=2.3771`**。
  `GATE_K>0`(c_hi=1.0) で seed_std ramp を再有効化可能だが**非推奨**(§3)。
- コードパス忠実性([validate_impl.py](validate_impl.py)): 3井で seed_std・blend・raw_pf が診断と **Δ=0** 一致。
- 実機確認: 全井 c=0.780 適用を確認(force_hidden, ローカル3井)。

## 5. 学び / 次の一手
- **教訓**: honest CV は**必ず全数(773)で**。persistence アンカーが一致しても **PF のような重テール手法は部分集合が楽観化**しうる
  ([[rogii-exp005-honest-cv]]/[[rogii-exp010-edge-extrap]] と同系の罠を PF でも踏んだ)。160は seed=0 で偶然PF易。
- **PF-gated は standalone では本線(cloud-plane 9.98)に勝てない**。追うなら **cloud-plane スタックへ gated-PF を
  アンサンブル材料として混ぜる**(直交モデルの多様性)。ただしスタックは既に弱PF特徴(w_pf=0.07)を含むので上積みは要実測。
- 提出するなら **cloud-plane(9.98)が依然最良**。exp012 の global縮小は「PFを使う場合の最良前処理」止まり。

## ファイル
| file | 役割 |
|---|---|
| [predict_min_gated.py](predict_min_gated.py) | 本番。PF + global縮小(既定)/seed_stdゲート(任意) |
| [analyze_loss.py](analyze_loss.py) | 負け分布 + オラクル天井 |
| [gen_diagnostics.py](gen_diagnostics.py) | PF計装→per-well観測信号(`diagnostics_s32.csv`/`_s128.csv`/`_s128_full.csv`) |
| [final_gate_select.py](final_gate_select.py) / [calibrate.py](calibrate.py) | ゲート候補CV比較 / 較正 |
| [validate_impl.py](validate_impl.py) | 本番コードパス忠実性(Δ=0) |
| [gate_design.workflow.js](gate_design.workflow.js) | 多エージェント設計+敵対検証(160井ベース; 結論は§3で更新) |
