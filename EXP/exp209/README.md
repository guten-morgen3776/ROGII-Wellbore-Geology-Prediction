# exp209 — exp178 balanced の HGB アームを exp202(exp195)に差し替えてブレンド

> ユーザ依頼: exp178 balanced をベースに HGB アームを exp202 に差し替えてブレンド。実装 exp209。

exp178 の 3アーム多様性ブレンド `0.374·exp169C(PF) + 0.418·HGB + 0.308·exp176(CNN)`[pers −0.10]+ exp094 projection の
**HGB アームを exp170(UK特徴, LB 8.853)→ exp202(exp195特徴, LB 8.139)** に差し替える。pf/cnn/pers は exp178 の arms178.npz、
HGB だけ `EXP/exp202/oof_aug_top50.npz['d_sub1']` に置換（exp034 canonical 3,783,989点 1:1 整列済）。

## なぜ効くか — HGB arm が favorable 化
exp178 の弱点は HGB arm(exp170 UK)が **public-unfavorable(LB−CV +0.43, spatial 楽観が private でも継続)** だったこと
（private_safe が CV最良なのに public最悪の元凶）。exp202 は UK→exp195 差替で **HGB arm が favorable(CV8.35→LB8.139, −0.215)** かつ
**pf(8.593)より低い最良 arm**に化けた。→ ブレンドは HGB 寄りへ最適化され、public/private とも改善。

## 結果（[blend209.py](blend209.py), 773 Gram CV + anchored-corr LB + exp094 projection）

| 操作点 | w(pf/hgb/cnn)[pers] | CV+proj | 推定 pubLB+proj | 推定 privLB+proj(保守) |
|---|---|---|---|---|
| **balanced drop-in**(exp178 weights) | 0.374/0.418/0.308 [−0.10] | **8.009** | **7.487** | 7.995 |
| balanced 再最適 | 0.242/0.616/0.242 [−0.10] | 7.890 | 7.488 | 7.879 |
| min-CV / min-priv 再最適 | 0.132/0.682/0.286 [−0.10] | **7.875** | 7.570 | **7.862** |
| min-pubLB 再最適 | 0.437/0.552/0.161 [−0.15] | 7.989 | **7.400** | 7.982 |
| （比較）exp178 balanced(exp170 hgb) | 0.374/0.418/0.308 [−0.10] | 8.078 | 7.81(推定) | **8.23**(推定) |
| （比較）exp178 balanced 実測 | — | — | **8.014** | — |

- **drop-in で CV+proj 8.078→8.009、推定 pubLB 7.81→7.487、推定 privLB 8.23→7.995**。**public も private も改善**（HGB が favorable 化で private を押し上げなくなった）。
- 再最適は HGB 重み 0.55–0.68 へ増(HGB が最良 arm)。CV+proj 7.87–7.99、推定 pubLB 7.40–7.57。
- ρ(pf-hgb-cnn)≈0.73–0.76 で多様性利得は健在。凸性で破滅井を新生しない([[exp152]])。
- exp152(observed 8.160)を anchored-corr が +0.028 で再現＝モデル信頼可。

## 提出NB（[submission_exp209_balanced_nb.ipynb](submission_exp209_balanced_nb.ipynb)）
exp178 balanced NB の **HGB Part を exp202 の NB に差し替え**（weights=balanced drop-in）。30セル。
- **Part1**=exp202 HGB(exp195特徴)→`hgb_df` / **Part2**=exp169C PF→`pf_df` / **Part3**=exp176 CNN→`cnn_df` / **Part4**=delta ブレンド+projection。
- ★**アタッチ**: コンペデータ + **exp202_train_aug50.parquet(594MB, ★exp170版でない)** + exp176 U2Net 重み(`sca-u2net-r31-pf160`)。Accelerator=**GPU 推奨**、出力 `submission.csv`。
- 生成元 [build_submission_nb.py](build_submission_nb.py)。各 arm NB は検証済み verbatim(exp178 と同一 assembly パターン=smoke PASS 実績)。

## ★LB 実測（2026-07-09 提出, balanced drop-in）: public LB = **7.773**（team 最良更新）
- **exp178 balanced 8.014 → 7.773（−0.241）/ exp152 8.160 から −0.387** ＝ **team public LB 最良を更新**。
- **推定 pubLB 7.487 に対し実測 7.773（+0.286 楽観）** ＝ anchored-corr の ~0.2–0.3 楽観どおりで、予告「actual ≈ 7.7」を的中。
- CV+proj 8.009 → LB 7.773（gap **−0.236 favorable**）。HGB arm を exp202(exp195, favorable)に差替えたことで exp178 の public-unfavorable を解消。
- exp195「本線採用」の連鎖成果: exp195 feature → exp202 単一HGB 8.139 → exp209 blend **7.773**。
- ★次手: 再最適(HGB重み0.55, 推定pubLB 7.40→actual~7.7)は僅差だが HGB 依存増で private リスク。private 安全枠(exp152 or private_safe)を最終2枠の一方に残す運用は据え置き。

## ⚠ 較正の留保
- 推定 LB は anchored-corr で **~0.2 楽観**（exp178 balanced 推定7.81→実測8.014, +0.20）。→ **exp209 balanced の予測 actual public LB ≈ 7.7**（推定7.49 + 0.2）。それでも exp178(8.014)/exp152(8.160)を明確に更新見込み。
- private(保守): HGB の favorable(−0.215)を「favorable draw → CV回帰」と仮定した保守値。genuine 転移なら更に良い（楽観 privLB+proj ~7.91）。単一52井 public はノイズ ±1.6。
- 判定は提出で実測。

## 再現
```bash
EXP/exp008/.venv/bin/python EXP/exp209/blend209.py            # 差替ブレンド探索(CV/推定LB, ~10s)
EXP/exp008/.venv/bin/python EXP/exp209/build_submission_nb.py # 提出 NB 生成
```

## 関連
[[exp178-lb-optimal-3arm-blend]] [[exp202-exp195-feature-beats-uk-in-hgb]] [[exp152-u2net-stack-diversity-blend]] [[exp175-public-test-two-axis-reconstruction]] [[exp169]]
