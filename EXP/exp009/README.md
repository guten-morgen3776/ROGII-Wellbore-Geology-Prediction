# exp009 — PF-only honest pooled CV(物理モデルNB の隠れ井エンジン検証)

> 動機: 公開NB [`pub_nb/rogii-wellbore-tvt-physical-model.py`](../../pub_nb/rogii-wellbore-tvt-physical-model.py)
> が報告 LB **9.15**(未確認, DWT NB 9.8 より良い)。このNBの**本番エンジンは PF-only**(物理モデルは
> train限定列+id が要るので隠しテストでは発火しない)。「PF が本当に強いのか / 易しい public+ノイズか / リークか」を
> **リーク排除の pooled CV** で切り分ける。
> 全体考察は [`docs/pub_nb_tvt_physical_model_analysis.md`](../../docs/pub_nb_tvt_physical_model_analysis.md)。

## ハーネス([pf_only_cv.py](pf_only_cv.py))

- NB の PF / beam コードを**そのまま移植**。flat persistence も併走。
- **リーク規律**: 予測器は `TVT_input`(評価帯NaN), `Z, MD, GR`, typewell のみ参照(=本物の TEST 列)。
  真の `TVT` は**採点だけ**。物理モデル(`tvt_from_contacts`)は走らせない。
- 評価帯 = `TVT_input.isna()`。pooled RMSE(全井の評価点を一括, 公式集計と同じ)。
- 坑井単位で `ProcessPoolExecutor` 並列(spawn安全, 各workerが自分でCSV読込)。well-bootstrap で 95%CI。
- 実行: `../exp008/.venv/bin/python pf_only_cv.py [N_WELLS=80] [N_SEEDS=32] [N_PARTICLES=500] [N_PROC=8]`

## 結果(160 井, 785,634 点プール)

| 手法 | pooled RMSE | per-well 中央値 | 備考 |
|---|---|---|---|
| flat persistence | 15.599 | 10.48 | アンカー(773井 15.91 とほぼ一致 → 標本は代表的) |
| **PF 128-seed**(NB忠実) | **9.445** | 5.61 | 95% well-bootstrap CI [8.15, 10.68] |
| PF 32-seed | 9.512 | 5.95 | seed数依存は小 |
| beam 14-config | 15.238 | 9.85 | persistence と同等 = 無価値(NBが捨てるのは正しい) |

- PF が persistence を **74.4%** の井で上回る。大幅改善(>5ft)71井 vs 大幅悪化 14井。
- **DWT スタック honest CV 10.40 を ~0.95ft 下回る**(同じ pooled・773井基準, apples-to-apples)。
- 裾: PF-SSE 上位5井=全体の27.1%。除くと PF 8.19 vs pers 15.07(裾は支配的でない)。
- 運動ロック失敗井: `52f1e77a`(PF 28.6/pers 14.2), `368131f9`(PF 27.2/pers 20.9) = 誤った dip にロック。

## 結論

- **PF-only は本物で honest CV ~9.45**。LB 9.15 はノイズでもリークでもなく **PF が実際に強い**ことの帰結
  (CV 9.45 → 強NBの LB<CV ~0.6 で LB ~8.9–9.5、9.15と整合)。
- DWT スタックが PF を **w_pf=0.07 + exp ramp + SavGol + ΔTVT縮小回帰** で希釈 → PF の sustained-dip 勝ち筋を捨てている。
- **次**: ①773井フルで確定 ②DWT OOF と同harnessで per-well 比較 ③本線へ PF 厚く統合(w_pf↑/直接ブレンド)。

## 既知の注意

- N_SEEDS=128 は NB 忠実だが遅い。方向確認は 32 で十分(9.51↔9.45)。
- macOS spawn: エントリは `if __name__=='__main__'` ガード内(順守済)。
- 標本は seed=0 の固定ランダム160井。persistence アンカーで代表性を確認している。
