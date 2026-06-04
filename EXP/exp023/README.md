# exp023 — `physical-model-less-overfitting-noise.ipynb` のリーク排除 773井 honest CV

> 対象NB: [`pub_nb/physical-model-less-overfitting-noise.ipynb`](../../pub_nb/physical-model-less-overfitting-noise.ipynb)
> 解説md: [`docs/pub_nb_physical_model_less_overfitting_analysis.md`](../../docs/pub_nb_physical_model_less_overfitting_analysis.md)
> ハーネス: [`exp023_cv.py`](exp023_cv.py)

## 目的

公開NB `physical-model-less-overfitting-noise.ipynb`(= `lb8-781-rogii-sel15-spread3` の **PF seed を 128→64** に
半減した版)の**隠れ井エンジン**が、リークを排した公式同等指標(773井 pooled RMSE)で実際いくつ出るかを測る。

- 本物の隠しテストでは可視井向け物理モデル(`tvt_from_contacts`, 真TVT+train限定列を読む)は**発火しない**ので、
  本番で効くのは **セレクタ機構**(井ごとに PF スケール選択 + ビーム弱混合 + persistence 保持を出し分け)のみ。
- exp023 はそのセレクタを**忠実移植**し、train 773井を擬似隠れ井として採点する。

## リーク規律

- 予測器が見るのは `TVT_input`(評価帯 NaN)・`Z,MD,GR`・typewell のみ = 本物の TEST 列と同じ。
- 真の `TVT` 列は**採点だけ**に使用。`tvt_from_contacts` 物理モデルは走らせない。
- **検算**: flat persistence の pooled が exp001 の **15.9099** と一致 → ハーネスの集計が公式773CVと同一であることの確証。
- **軽い楽観の注意**: セレクタの閾値・ビン→variant 対応は NB に焼き込まれた固定定数で、著者が whole-well CV
  (=この train 773井)で調整した可能性が高い。よって `selector` 行はごく軽い楽観を含む。部品行
  (pf_scale_*, pf_mean, beam, persistence)はリークなし。両方を併記して切り分ける。

## 実行

```bash
EXP/exp008/.venv/bin/python EXP/exp023/exp023_cv.py 773 64 500 9
# 引数: N_WELLS N_SEEDS N_PARTICLES N_PROC
```

所要 ~37分(9プロセス, 2.9s/well)。

## 結果(773井フル, 64-seed, 評価点 3,783,989, リーク排除 pooled RMSE)

| 手法 | pooled RMSE | per-well 中央値 | persistence 勝率 | 備考 |
|---|---|---|---|---|
| flat persistence | **15.9099** | 10.665 | — | アンカー。**exp001 と完全一致** → 集計=公式773CV(リークなし確証) |
| **SELECTOR(NB本番エンジン)** | **10.3680** | **5.859** | **78%** | ★本命。CI [9.348, 11.429] |
| pf_scale_12(単一最良) | 10.9487 | — | — | 大scale=保守。単一スケールでは最良 |
| pf_scale_8 | 11.0018 | 5.690 | 75% | NB の `tvt_pf` 既定 |
| pf_scale_5 | 11.0649 | — | — | |
| pf_scale_3(最攻) | 11.1979 | — | — | 小scale=攻め=最悪 |
| pf_mean(均等平均) | 11.5221 | — | — | 尤度加重なし=劣る |
| beam 14-config | 15.6972 | — | — | persistence 並=単体ほぼ無価値 |

**他施策比**(773 CV, [cv_lb_scores.md](../../docs/cv_lb_scores.md)): exp019 stack 9.5119 < exp007 cloud-plane 9.9754
< **exp023 selector 10.3680** < DWT baseline 10.4046 < exp012 gated 10.5688 < exp011 v12-PF 11.0791。
→ **本線(stack/cloud-plane)には及ばず、DWT baseline とほぼ互角(−0.04)、gated/raw PF には勝つ second-tier 単一モデル。**

### per-well 勝率 / 重テール

- per-well RMSE 中央値: persistence **10.665** / selector **5.859** / pf_scale_8 **5.690**。
- selector が persistence に勝つ井 **78%**、pf_scale_8 が persistence に勝つ井 **75%**。
- selector が pf_scale_8 に per-well で勝つのは **53%**(中央値は pf_scale_8 が僅かに良い) → セレクタの pooled 利得 −0.63 は
  **勝ち井を増やすのでなく大負け井の損失を削る**ことに由来(persistence hold が PF 運動ロック大負けの保険)。
- **重テール**: top-10井で全SSEの **26.3%**、top-25井で **40.4%**。最悪 5/10/25井を除くと selector pooled は
  **9.42 / 8.97 / 8.16** へ急落。最悪井例(井ごとビン別): `86454a6f`(n=7964, scale_12+beam, RMSE 59.8 / pers 70.3)、
  `1b1eba53`(scale_5, 56.3 / pers 70.6)、`91b301ce`(scale_12, 39.6 / pers 35.3=ここは pers に負け)。

### セレクタ variant の分布(773井がどのビンに落ちたか)

| code | variant | 井数 | 評価点数 |
|---|---|---|---|
| 0 | pf_scale_5_hold_0.2 | 198 | 714,241 |
| 1 | pf_scale_3_hold_0.15 | 60 | 331,368 |
| 2 | pf_scale_12_beam_0.2_hold_0.15 | 138 | 570,966 |
| 3 | pf_scale_5_hold_0.15 | 119 | 661,564 |
| 4 | pf_scale_5_beam_0.05_hold_0.05 | 51 | 222,861 |
| 5 | pf_scale_12_beam_0.2_hold_0.05 | 207 | 1,282,989 |

→ 6ビンすべて使われる。評価点で最大は **code 5(保守 scale_12 + beam 0.2 + hold 0.05)= 全体の34%**(縦変動大の長い井)、
次いで code 0(おとなしい井, scale_5)。GLOBAL フォールバック(`pf_scale_8_hold_0.2`)に落ちる井は 0(全井が code 0–5 に収まる)。

## 考察

- **このNBの実力 = 773 honest CV 10.37**。親 `lb8-781` の public LB **8.781** は **52井小標本が重テール壊滅井を取りこぼした
  favorable draw**(top-10井で SSE の26%)で、過信禁物。private は honest CV ~10.37(CI [9.35, 11.43])へ回帰する見込み。
- **セレクタは v12 単一PF(11.08)からの確かな前進(−0.71)**だが、本線 cloud-plane(9.98)・PF+KNN stack(9.51)には届かない。
  利きの正体は **「攻めるほど pooled で損する PF」を井ごとに保守側(大scale)+ persistence hold で抑える**こと。
- **本線への移植候補**: セレクタの `hold_w`(persistence 保持)と `scale` 出し分けは、本線スタックの PF 成分([[rogii-exp019-stack]])に
  注入できる可能性。特に「縦変動大の井で保守 scale + hold」は PF 重テール抑制の汎用レバー。
- **検証品質**: PF/beam/selector は NB と**バイト一致のロジック**で移植(多エージェント adversarial 検証で確認)。
  リーク規律も監査済(真TVTは採点のみ・物理モデル不使用・予測入力=本物TEST列のみ)。集計は flat=15.9099 で公式CVと一致。

## ファイル

- [`exp023_cv.py`](exp023_cv.py) … リーク排除ハーネス(PF/beam/selector 忠実移植・部品併記・well-bootstrap CI)
- [`run_773.log`](run_773.log) … 実行ログ
- `exp023_cv_results.csv` … per-well 結果(wid, n, code, variant, sse_*/rmse_*)
