# exp107 — 局所(近傍井のみ)バリオグラム vs 全773井グローバルバリオグラム

> ユーザ提案: 現状は train773井で1本のグローバルバリオグラムを作り「空間相関は全域で均一」と仮定している。
> その仮定がズレるなら、**近傍井のみから局所バリオグラム**を作れば地域ごとの相関構造を捉えられて局所ズレに強いのでは。
> トレードオフ=近傍だけだと標本が少なく不安定。**バリオグラム作成の近傍井数 K_vgm は、クリギング予測の近傍井数 K_pred(=4, exp029確定)と別でよい**。
> K_vgm と 局所⇔グローバル収縮 α を調整して検証する。

honest 全773井 CV で検証(K_pred=4固定)。掃引→確定→**敵対検証(再計算+実装公平性+「効く変種は無いか」を3スケプティック)**。

## 結論(先に)
**NO-GO(本線はグローバル据え置き)。だが当初報告の penalty +0.42 は fit アーティファクトで、訂正後は +0.07。**
- 局所バリオグラムは pooled RMSE(競技指標)で **グローバル(10.6414)に勝てない**。
- ★**ただし当初の「純局所 +0.42ft 悪化」は私の実装アーティファクト**(後述)。**clean fit(井別detrend+range cap)で penalty は ~6倍縮小し +0.073ft**(α=0.5 で +0.017)。それでもグローバルに負ける。
- ★**唯一プラスは「90%グローバル+10%局所」(K_vgm=20, α=0.1)= 10.6137(−0.028ft)。但しノイズ規模で脆い**(α=0.2 で +0.08 に反転)→ 実質「ほぼグローバル」。LB非転移の公算大([[exp093-blend-orthogonality-ceiling]]/exp024系)。
- **理由**: このデータの空間相関は概ね均一([[exp025]]: 6地層は全域で同一形状 cross-corr0.98、[[exp106-geology-surface-estimation-error]]: 誤差は irreducible なクロスウェル nugget 支配でクリギングσは既に校正済)。
  exploit すべき「地域ごとの相関差」がほぼ無く、局所化は**推定分散を増やすだけ**。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp107/exp107_compute.py --procs 8   # 掃引(EGFDL単独proxy): K_vgm×α → exp107_well.csv
$PY EXP/exp107/exp107_confirm.py --procs 8   # 本番6地層blend確定 + 局所param診断 → exp107_confirm_well.csv
$PY EXP/exp107/make_fig.py                   # fig_local_vs_global.png(訂正版)
# 敵対検証(エージェント生成): exp107_skeptic.py(clean fit), exp107b_variants.py/exp107b_confirm.py(変種探索)
```
検算(全て): **flat pooled=15.9099**(exp001/公式一致)・**global final=10.6414**(exp029一致)=ハーネス健全。

## 設計
- K_pred=4 固定。各 target 井で K_vgm 最近傍井の点群から地層別に**局所**バリオグラムを推定(対象井除外=leak-free)。
- 安定化ノブ α: 局所経験セミバリオグラムを グローバル曲線へ収縮 `γ=α·γ_local+(1−α)·γ_global`(α=0=global, α=1=純局所)。
- 速度: 6地層は完全平行([[exp106-geology-surface-estimation-error]])なので掃引は代表EGFDL単独、勝ち候補のみ本番6blendで確定。

## 結果

### 掃引(EGFDL単独, full773): 局所ほど(α↑)単調悪化・K_vgmで救えない
| K_vgm | α=0(≈global健全性) | α=0.5 | α=1.0(純局所) |
|---|---|---|---|
| 4 | 10.374 | 10.911 | 11.201 |
| 20 | 10.372 | 11.127 | 11.643 |
| 50 | 10.372 | 11.210 | 11.666 |
(α=0 行が global基準 10.369 に一致=収縮/refit機構は健全。K_vgm=50 でも純局所は悪化=不安定だけが原因でない)

### 確定(本番6地層blend, full773)— 訂正版
| config | final RMSE | Δ vs global |
|---|---|---|
| **global(基準, exp029一致)** | **10.6414** | — |
| 当初 local k20 α1(**fit artifact**) | 11.064 | +0.423 |
| **clean local α1**(井別detrend+range cap) | **10.715** | **+0.073** |
| clean local α0.5 | 10.659 | +0.017 |
| **最良 90%glob+10%loc(k20 α0.1)** | **10.614** | **−0.028**(ノイズ規模・脆い) |

## 敵対検証で判明した重要訂正
| 当初(私の報告) | 検証 | 訂正後 |
|---|---|---|
| 純局所は +0.42ft 悪化 | **PARTIAL: 実装が不公平だった** | range無cap(→6840ft)+cloud全体1平面detrend で**地域trendがsill/rangeに混入**(sill 172→409=2.4x, range 2859→6840ft=grid cap)。**clean fit で penalty は +0.073 に縮小(~6倍小)** |
| 全局所変種が悪化 | **headline CONFIRMED(pooled)** だが fat-tail | pooled では確かに負ける。但し**井別は390-383で局所が微勝・中央Δ≈0**。pooled損失は**少数井の暴走に集中**(1井 896d15b9 が 26.6→87.3ft, 純損失SSEの85%)=ユーザ予想の「不安定」が的中 |
| 効く局所変種は無い | **PARTIAL** | range-only/nugget-only/distance-weighted/大K_vgm は全滅。** heavy shrink(α≈0.1)のみ −0.028ft**(6config が global を僅かに上回るが α∈[0.05,0.15]の狭い谷, α=0.2で+0.08反転)=ノイズ規模で robust GO でない |

## 機序(なぜ局所が勝てないか)
1. **局所バリオグラムは推定が不安定&バイアス**: 小近傍はラグ範囲を張れず、地域 dip(1次トレンド)が「構造」に混入して **sill/range が過大**(中央 sill 409 vs global 172、range 6840ft=grid cap)、**nugget は10%の井で0に潰れる**(CV 1.27)。RMSE 目的は**少数の分散暴走井**を強く罰する(fat-tail)。
2. **そもそも exploit する地域差が乏しい**: [[exp025]] で6地層は全域同一形状、[[exp106-geology-surface-estimation-error]] で誤差は **irreducible なクロスウェル nugget(~6-8ft)+ アンカー距離**が支配しクリギングσは既に校正済。空間相関の「地域ごとのズレ」は小さく、局所化の上積み余地が原理的に小さい。
3. [[exp021]]の異方性(方向依存)バリオグラムが悪化したのと同根(1次元 well-track 幾何が局所推定を汚す)。

## スコアへの含意
- **本線は global 据え置き**(局所化は pooled で負け、clean fit でも +0.07)。ユーザの直感(均一仮定のズレ)は筋が良いが、**このデータでは均一仮定がほぼ正しい**ため利得が出ない。
- 唯一の −0.028(90%global+10%local)は **noise/脆く、LB非転移の公算**(exp024 CV−0.99→LB+0.13 反転・exp093/027 と同パターン)。提出枠を使う価値は低い。やるなら typewell-group holdout で固定global超えを必須条件に。

## 一行サマリ
局所(近傍井のみ)バリオグラムは honest 全773 CV で **NO-GO**: pooled RMSE で global(10.6414)に勝てない。★ただし当初の penalty +0.42 は私の fit アーティファクト(range無cap+cloud全体detrend で地域trend混入)で、**clean fit では +0.07**。損失は少数井の分散暴走に集中(ユーザ予想の不安定が的中)。唯一 90%global+10%局所が −0.028(ノイズ規模)。本データは空間相関がほぼ均一([[exp025]]/[[exp106-geology-surface-estimation-error]])で局所化の余地が小さい。
