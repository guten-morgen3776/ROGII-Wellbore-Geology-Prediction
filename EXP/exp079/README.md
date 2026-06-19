# exp079 — 水平井(予測 TVT)× typewell の TVT–GR 対応を可視化

## 施策(ユーザー依頼)

> exp059(ローカル最高精度の予測結果)について、水平井戸と垂直井戸の対応を可視化したい。
> つまり **TVT–GR 曲線を重ねる**。水平井の TVT は **教師ではなく予測結果**を使うこと。

geosteering の本質は「水平井が掘り進む地層の GR は、その地質的縦位置(TVT)で typewell の GR と一致するはず」
という対応。これを **予測 TVT で水平井 GR を縦に並べ、typewell の GR–TVT 曲線に重ねて**目視確認する。

## 使った予測 = exp059 確定ブレンド(honest tw-fold OOF, pooled 8.3049)

`d_blend = 0.90·d41 + 0.10·d_sub1`(exp059 README の最良 w=0.90)
- `d41`  : exp041 gated combiner の per-point OOF delta(`a_w·sel + b_w·uk`)。combiner で復元(~3s)。
- `d_sub1`: ridge-sp45 sub_1(LGB×3+CB×2+Ridge)tw-fold OOF delta。`EXP/exp059/sub1_oof_all.npz` から読込。

絶対 TVT(eval zone)= `last_known_tvt + d_blend`。
- `last_known_tvt` = 水平井 CSV の `TVT_input` 最終既知値(PS 直前のアンカー)。
- **検算済**: `last_known + target == 真 TVT`(代表井で max|Δ| ≈ 6e-4 ft = 丸めのみ)。
  さらに `EXP/exp034/exp034_components.npz` の点順 = 各水平井 CSV の `TVT_input` NaN 行(eval zone)を
  ファイル順に並べたものと **件数完全一致**(代表井で確認)→ per-well への割り当ては厳密。
- 再構成 pooled = **8.3049**(exp059 run_all.log と完全一致)。

## 図の見方(各井 3 パネル)

2 モードで出力(`--mode`, 既定 both):
- **`scatter`(`fig/{well}_overlay.png`)**: eval 点を散布(密度を見る)。
- **`connect`(`fig/{well}_overlay_conn.png`)**: ★**位置的に隣接(MD順)の点を線で連結**。
  TVT が地層に沿いほぼ連続(persistence)という性質を反映し、水平井 GR を「TVT 上の連続ログ」として
  typewell ログと形状比較できる。GR 欠損(NaN)/ MD 跳び(>3ft)で線を切る(隣接でない点は繋がない)。
  ※水平井は横方向にほぼ一定 TVT を進むため、連結線は「縦に細い帯 + GR の横ジグザグ」になるのが正常。

各パネル共通:
- **左(全体)**: typewell GR–TVT 全域。橙の帯 = eval zone が占める TVT 帯。
- **中(ズーム=主役)**: eval 帯に拡大した GR–TVT 重ね合わせ。
  - 青線 = typewell GR(垂直参照井)、点線 = 地層トップ(ANCC/EGFDL…)。
  - 灰 = 水平井 known(GR vs 既知 TVT)、緑 = 水平井 eval(GR vs **真** TVT, 参照)、
    **赤 = 水平井 eval(GR vs 予測 TVT)= 主役**。
  - **赤が typewell 青線・真値緑に重なるほど予測が正確**。
- **右(TVT vs MD)**: 坑井に沿った TVT。known / 真 / 予測 / persistence と PS 点。RMSE を併記。

## 出力(代表井 = honest per-well RMSE の best3 / median3 / worst3)

per-well RMSE 分布(773 井, `per_well_rmse.csv`): best **0.96** / median **5.25** / worst **55.58**。

| 区分 | well | blend RMSE | persistence RMSE |
|---|---|---|---|
| best | 404c4384 | 0.97 | 3.60 |
| best | 2f8e53c3 | 0.98 | 3.29 |
| median | 20096916 | 5.25 | 10.46 |
| worst | 91b301ce | 34.90 | 35.32 |
| worst | 1b1eba53 | 55.58 | 70.64 |

## 観察(可視化からの定性的所見)

- **good 井(RMSE≲1)**: 赤(予測)・緑(真)の GR–TVT 雲がほぼ重なり、いずれも typewell 青線の上に乗る。
  予測 TVT が水平井 GR を正しい地層位置へ縦配置できている = geosteering 対応が成立。
- **median 井(RMSE~5)**: 赤と緑は概ね重なるが縦に薄くずれる(level offset)。それでも persistence より明確に改善。
- **worst 井**: 赤の雲が緑から縦に大きく分離 = 予測 TVT が真のドリフトを **過小評価**(右パネルで予測がほぼ
  persistence 付近に留まる一方、真値は深部へドリフト)。GR–TVT 対応の不成立が一目で分かる典型失敗。
  [[exp066-which-is-geometry-not-gr]]/[[exp073-gr-match-ceiling]] と整合(絶対測位は GR 単体では決まらない)。

## ファイル

- `reconstruct_pred.py` — exp059 ブレンド per-point OOF を復元し `pred_cache.npz` にキャッシュ。
- `plot_overlay.py` — 代表井(無引数)or 指定井の対応図を scatter / connect の 2 モードで `fig/` に出力。
- `pred_cache.npz` — well / blend_delta / d41 / d_sub1 / target(npz 点順)。
- `per_well_rmse.csv` — 全 773 井の honest per-well RMSE(昇順)。
- `fig/{well}_overlay.png` — 散布版。`fig/{well}_overlay_conn.png` — **連結線版(MD隣接連結)**。

## 使い方

```bash
EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py                       # 代表井 both(散布+連結)
EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py --mode connect        # 連結線のみ
EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py 000d7d20 1b1eba53     # 指定井 both
```
