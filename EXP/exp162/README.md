# exp162 — 公開NB `rogii-lb7295-public-rebuild`(LB 7.295) の **全体 honest CV** を leak-free 再構成

> 依頼(ユーザ): `pub_nb/rogii-lb7295-public-rebuild.ipynb` は LB 7.2〜。「LBにオーバーフィットしてるだけ」
> という認識だが、**部品(boosters)の CV しか測られておらず、全体としての CV が未測定**。全体の正確な CV を出す。
> 学習済み重みは Kaggle 上にある(ローカルに無ければ言う)→ **すべてローカル/pip で入手でき、欠落なし**。

## TL;DR ★結論: **honest(=private相当) CV = 9.14 ft**、LB 7.24 との差 −1.9ft は **PF重テールの favorable public draw**（contact override リークではない=2026-06-30 実測で否定）

- **最終 honest 773-CV = 9.136 ft** vs **public LB 7.244/7.295 → 差 −1.9 ft**。
- **9.14 は当チームの自前ベスト(honest ~8.0–8.6: [[exp152]] 8.02 / [[exp093]] 8.24)より ~1ft 悪い**。
  つまり LB 7.2 を追っても実体は private ~9.1 で、**既存ブレンドに負けている**。ユーザ仮説「LBオーバーフィット」は的中。
- 全再構成は**敵対的 faithfulness 監査(11エージェント workflow)で検証**済。sp45 系の数値は独立に bit 再現。
  persistence pooled = **15.9099**(=[[exp001]])で集計が公式773CVと同一であることを確認。

### ★★訂正 (2026-06-30, 実測で確定): 差の主因は override リークでなく **favorable public draw**

当初(下記§)は honest 9.14 vs LB 7.295 の差を **overlap-well contact 上書きリーク**(cell17/36/38)に帰属させ、
監査も「public LB を +1.5〜2.5ft 膨張」と見積もった。**ユーザが contact 上書きを除いた版**
([pub_nb/rogii-lb7295-public-rebuild-NO-OVERLAP-OVERRIDE.ipynb](../../pub_nb/rogii-lb7295-public-rebuild-NO-OVERLAP-OVERRIDE.ipynb), `make_no_override_nb.py` 生成・差分=元cell17/36/38のみ)
**を提出 → public LB 7.244 ≈ 元 7.295(Δ−0.05=52井ノイズ内)**。

→ **contact override は public LB の要因ではない**(public 52井に train-overlap 井が ~無く `wid in train_wells` がほぼ発火しなかった公算)。
当初の「リーク膨張」帰属と監査の +1.5〜2.5ft 見積りは **過剰推論で誤り**(overlap井がpublicに在ると仮定したため)。
**正しい主因 = PF/selector 重テールの favorable public draw**: 本NBは sub_2(PF+selector, sp45の0.7)+fleongg(likpf)が重く、
**52井 public は失敗テールを取りこぼし honest/private へ転移しない**(プロジェクト既知の PF 系パターン:
[[exp011]] LB−CV −1.93 / exp012 −1.63 / exp023 −1.59 / exp160 −1.80, [[exp135]] worst5%=SSEの51%)。
honest 9.14(=private 148井 期待)は不変・正しく、**LB 7.2 は draw のミラージュ**で private で ~9-10 へ回帰見込み
=既存の thin-tail ブレンド([[exp152]] 8.02 / [[exp075]] 8.640)に private で負ける。
**教訓**: 「もっともらしいリーク量の推論」を実測なしに信じない。ユーザの「実際に override 抜いて出す」判断が正しかった。
(override は private では確かに no-op なので honest CV から除外したこと自体は妥当。誤りは public 寄与の帰属のみ。)

![honest CV decomposition](fig_honest_cv.png)

## 提出物の実構造（submission.csv）

```
final = gold_overlay( contact_override( 0.55*sp45 + 0.45*fleongg ) )
  sp45    = projection( 0.3*(LGB/CB ridge-stack + PP)  +  0.7*(PF lik-ensemble + beam + selector) )
  fleongg = (sp45と同特徴 + 128-seed likpf) -> 5-booster ridge-stack + PP(likpf_scale5 を 40% 混合)
```

| layer | 役割 | leak? | honest CV 上の扱い |
|---|---|---|---|
| sp45 sub_1 (cell6-16) | LGB×3+CB×2 ridge stack + PP(pf_ancc 9%) | leak-free | 再現(OOFは artifact pkl) |
| sp45 sub_2 (cell4,17) | 128-seed PF lik-ens + 14-beam + selector | leak-free(*) | 773井で再計算 |
| projection (cell20) | per-well robust deg-4 で tvt+Z-anchor を整形 | leak-free | 再現 |
| fleongg (cell23-33) | 同特徴 + likpf の GBDT stack | leak-free | faithful-class 再学習 |
| **contact override (cell17 in-loop & cell36)** | overlap井を train contacts で上書き | **LEAK** | **除外**(privateでno-op) |
| gold overlay (cell38) | 既知prefix backtest で微調整 | leak-free(nudge) | **headlineから除外**(小・非転移) |

(*) sub_2 は cell17 では overlap井に physical 上書き(リーク)が乗る。honest では**全井を未知扱い**で selector パスのみ
（自分の typewell=入力 + TVT_input prefix + GR/Z/MD のみ使用、上書き無し）。

## honest 773-CV（pooled RMSE on TVT, leak除外, 全773井）

| 段階 | honest CV (ft) |
|---|---|
| flat persistence（[[exp001]]照合の検算） | **15.9099** ✓ 完全一致 |
| sp45 sub_1（GBDT ridge-stack + PP, sg平滑後） | 10.365 |
| sp45 sub_2（PF lik-ens + beam + selector） | 10.445 |
| 0.3·sub1 + 0.7·sub2 ブレンド | 9.547 |
| **sp45 full（+ projection cell20）** | **9.359** |
| fleongg（3-LGB + likpf ridge-stack + PP, sg61） | 9.302 |
| **最終 0.55·sp45 + 0.45·fleongg** | **9.136** |
| （参考）blend最適 w_sp45≈0.45–0.50 | 9.131 |
| public LB（overlap-override リーク込み） | 7.295 |

- sub1(GBDT絶対測位 10.37)と sub2(PF/beam横引き 10.45)は**直交性が高く**、0.3/0.7 ブレンドで 10.4→9.55 と大幅改善。
  projection で 9.36。fleongg(likpf)は 9.30。最終ブレンドで **9.14**。
- fleongg 内訳: 3-LGB ridge stack OOF(ΔTVT)=9.235 → PP で 9.302。単一 lgb0 のみだと 9.446。

## 監査(adversarial faithfulness audit, 11-agent workflow)の確認事項

- sub1/sub2/sp45full/leak/fleongg/final の6軸を独立エージェントが notebook セルと逐一照合 → **全て faithful**。
- sub_2 honest CV(10.4452)と persistence(15.9099)は監査側でも**独立に bit 再現**。リーク列(`hw['TVT']`/contacts/Geology)
  を sub_2 が一切参照しないことを grep 確認。
- **override = ground-truth contact リーク**（`tvt_from_contacts` が `hw_tr['TVT']`=答えで per-well offset を当てる）。
  `wid in train_wells` ゲートゆえ private では発火せず **exact no-op**。監査の public LB 膨張見積り **+1.5〜+2.5 ft**。
- gold = nudge 部は leak-free だが、**shipped cell38 は内部で override を再適用**している（`_gold_reapply_guarded_contact_override`)。
  honest 再構成は両者を分離済で影響なし。

## fleongg の忠実度（faithful-class, bit-exact ではない）

監査が指摘した差分は**すべて honest CV を保守側(やや悪く)に振る**＝最終 9.14 は私の構成では上限寄り:
- likpf 列: 真の fleongg は `likpf_scale_{3,5,8,12}_d + mean_d`。本構成は `s5/s8/s12`（exp137 cache col 33/34/35）。
  - `s3_d` は cache col 32 で**回収可能**(差 ~−0.0〜−0.05, s3≈s5)。`mean_d` は cache に無く非回収(差 ~−0.0〜−0.1)。
- CatBoost×2 を省略(3-LGB のみ, 16GB RAM 制約)。差 ~−0.05〜−0.20。
- → 真の fleongg は概ね 9.15–9.25、真の最終は概ね **9.05–9.13**。結論（~9.1, LB大幅膨張)は不変。
- bit-exact 版が必要なら **Kaggle で本NBを train-from-scratch 実行**(CLAUDE.md方針: 重いGBDTはKaggle)。cell33 `cv_final` が出る。

## 環境・手順（再現）

- Python: `~/.pyenv/versions/3.13.0/bin/python`（pandas/sklearn/lightgbm/catboost/joblib, `pip install koolbox`）。
  numba は 3.13 で llvmlite ビルド不可 → likpf は exp137 cache から抽出(numba不要)。
- 16GB RAM: full-width CSV read は **chunked(low_memory)必須**、GBDT は **memmap-per-fold** で full 行列を RAM 常駐させない
  （`np.load(mmap_mode="r")` → `X[tr]` を fold毎に1コピー）。`low_memory=False` / full hstack は 16GB でハングする。
- スクリプト順: `step1`(sub1) → `step2`(sub2, ~1h, 8並列) → `step3a`(likpf整列) `step3b`(geom) → `step4`(sp45 full)
  → `step5b`(fleongg, memmap-per-fold, ~80分) → `step6`(最終) → `fig_honest_cv.py`。
- 重い成果は `EXP/exp162/results/`（`sp45_sub2_oof.npz`, `sp45_full_oof.npz`, `fleongg_oof.npz`, `final_blend_oof.npz`）。
- 監査結果: `audit_verdict.json`。中断/再開の詳細は `RESUME.md`。

## 注意
- `EXP/exp161` は**別セッションの実験**(offset-UK)。本作業は exp162。
