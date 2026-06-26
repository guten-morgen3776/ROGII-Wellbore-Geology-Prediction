# exp133 — ramp(自ビルド×型井 距離合体)を「最良PF=selector-PF」に組込・honest CV

## 施策（ユーザ依頼）
exp132 で単純PFの尤度参照を ramp(距離ソフト合体)にすると honest −0.49 改善したが、利得は thin-tail
(発散井救済主体)だった。本exp: **最良PF=selector-PF**(公開 `sel15-spread3`)に ramp を組込み honest CV。
狙い=「**128-seed lik-ensemble + persistence-hold(=最強の発散抑制)の上でも ramp の利得は生き残るか**、
それとも selector が既に発散を処理して冗長化するか」。

### セットアップ
- **selector-PF 忠実再現**([pub_nb/lb8-781-rogii-sel15-spread3](../../pub_nb/lb8-781-rogii-sel15-spread3.ipynb)):
  井別に n_eval・z_span(幾何, leak-free)で変種選択 → 128-seed lik-ensemble(scale∈{3,5,8,12}選択) +
  beam14config + **hold(=last_known_tvt へ persistence退避, 変種別0.05〜0.2)**。`apply_variant`で合成。
- **ramp を PF尤度参照に組込**: `eg = w(d)·GR_build + (1−w(d))·GR_typewell`(自ビルド非カバーTVTは型井fallback,
  `w(d)=clip(1−d/2400,0,1)`, d=ヒール横距離)。**selector/hold/beam/gs は不変** → ramp の純効果を分離。
- 2 arm: `tw`(型井参照=selector-PF忠実baseline) / `ramp`(PF参照のみ合体)。全773 honest 128 seed,
  堅牢実行(6チャンク独立並列/BLAS固定/逐次fsync, `sel_pf_ramp.py`)。サニティ persist pooled=15.9099完全一致。

## 結果: honest 773 pooled RMSE (128 seeds)
| | RMSE | vs tw |
|---|---|---|
| persist | 15.9099 | sanity ✓ |
| **tw (selector-PF, 型井)** | **10.3714** | best-PF baseline |
| **ramp (selector-PF, 合体参照)** | **10.0547** | **−0.3167** |

### 2×2: ramp利得は selector の上でどれだけ残るか
| | tw | ramp | Δ |
|---|---|---|---|
| 単純PF (exp132) | 11.2741 | 10.7844 | −0.4897 |
| **selector-PF (exp133)** | **10.3714** | **10.0547** | **−0.3167** |

- **selector 単独の効果**: 単純PF tw 11.27 → selector tw 10.37(**−0.90**)。hold/128seed/scale選択が発散を大きく処理。
- **その上に ramp が更に −0.32**(単純PF利得 −0.49 の **~65% が生き残る**)。→ **ramp は selector と冗長でなく加算的**。

## ★転移性診断 (exp124教訓)
| | 改善井 | pooledΔ | **発散井(tw_rmse>30, n=11)除外後Δ** | median per-well Δ | top10井SSE削減寄与 |
|---|---|---|---|---|---|
| ramp on selector-PF | 407/773 | −0.3167 | **−0.1176** | −0.0021 | 118.9% |

- **−0.32 のうち ~63%(−0.20) はまだ 11発散井の救済**(selectorが最悪は処理済だが残る11井を ramp が更に救う)。
  発散井除外で −0.12 まで縮小、**median per-well Δ=−0.002(中央の井はほぼ無改善)**、top10井がSSE削減の118.9%。
  = **依然 thin-tail**(`sel_ramp_compare.png` b で0に鋭いピーク、c で高RMSE井が対角線下に逸脱)。
- ただし単純PFより thin-tail はやや緩和(改善井 377→407, excl-div −0.08→−0.12)。**残った −0.12 の diffuse部は中位以上の
  難井に薄く分布**(median0だが中堅難井で改善)。

## 結論・採否
🟡 **ramp は最良PF(selector-PF)の上でも honest −0.32 効く(leak-free/sanity一致)が、利得は依然 thin-tail**。
- ✅ selector が発散の大半を処理した後でも、ramp の自ビルド近傍参照が**残る発散井を更に救い**つつ中堅難井に薄い
  diffuse効果(excl-div −0.12) → selector と冗長でなく加算的。機序=ヒール近傍の divergence guard
  ([[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]/[[exp132-pf-combined-reference-thin-tail]])。
- ⚠️ −0.32 の ~63% は 11発散井集中・median≈0。[[exp124-blend-search-joint-hgb-gate]]で同型thin-tailが LB+0.43
  逆噴射した前科。ただし本件は gate のCV過学習でなく**参照変更の構造的guard**で、selector上でも残り改善井が過半(407/773)
  ゆえ exp124 ほどの逆噴射リスクは低いと見るが**未確定**。
- **次手**: selector-PF(ramp) はPFアームの改善。①このPFアームが最終blend(exp041/093系, LB8.64)に直交利得を足すかは
  別途(PF単体改善はblend価値に直結せず=[[exp093-blend-orthogonality-ceiling]])。②thin-tail転移は提出でしか判定不能
  →selector-PF(ramp)単体 or blend差替で軽い提出が筋。RAMP_D=2400やgs再較正等の微調整は余地。

## ファイル
`sel_pf_ramp.py`(selector-PF+ramp 堅牢ランナー)、`analyze.py`(2×2+thin-tail診断+作図)、
`sel_results.csv`/`sel_per_well.csv`、`sel_ramp_compare.png`。

## 提出ノートブック
- [submission_selPF_ramp_nb.ipynb](submission_selPF_ramp_nb.ipynb)(builder: `submission_selPF_ramp.py`)。
  cell0にアタッチ表(コンペデータのみ・外部不要・CPU・出力submission.csv)。`USE_RAMP`トグルで
  ramp(True, CV10.05)↔型井baseline(False, =公開sel15-spread3, **LB8.781アンカー**)を同一コードでA/B。128 seed。
  可視井=物理モデル/隠れ井=selector-PF(ramp)+beam14。ローカルsmoke(FORCE_HIDDEN)で14151行・NaN0確認済。LB測定待ち。

## LB結果（2026-06-26）→ 🔴 改善なし＝ramp/合体参照は LB改善に NO-GO 確定
- **selector-PF(ramp) LB = 8.817**。selector-PF typewell baseline = 公開 sel15-spread3 LB **8.781**（exp023/親NB）→ **+0.036（±1.6ノイズ内＝改善せず、点推定僅か悪化）**。
- **honest CV −0.32（tw10.37→ramp10.05）が LB へ転移せず**。exp133 で診断した通り、利得の ~63% が 11発散井救済（excl-div −0.12, median −0.002）の **thin-tail** で、しかも selector の hold/128seed が既に発散を処理済 → test hidden井では ramp 救済が冗長/不在。
- → **ramp（自ビルド×型井 距離合体）を PF参照に使う路線は、honest CV では効くが LB（=実 private 近似）では効かない＝NO-GO 確定**。最良PF(selector-PF)上でも同じ。[[exp124-blend-search-joint-hgb-gate]] 同型の thin-tail 非転移。
- 次手の含意：PFエンジン改善でも thin-tail 利得は LB に乗らない。LB を動かすのは多数井に diffuse に効く施策（exp041 gate 系）であることを再確認。
