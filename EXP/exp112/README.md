# exp112 — 同じ垂直井(typewell)を共有する坑井の空間的位置関係

> 依頼: [docs/typewell_duplication.md](../../docs/typewell_duplication.md) で「typewell は実は重複していて、
> 1本の垂直井を異なる深度で切り出したもの」と判明した。**ではその同じ垂直井を共有している
> 坑道(水平坑井)の空間的な位置関係はどうなっているのか**を調査する。

対象: train 773 井(`EDA/typewell_groups.csv` の 54 グループ)。test 3 件は train と同ID重複なので除外。

## TL;DR(5つの事実 + 1つの仮説)

1. **typewell group = 1つのコンパクトなフィールド**。同group内の坑井間距離 median **6,631ft**(≈1.25mi)
   ⇔ 異group間 **61,205ft**(比 **0.11**)。**100%** の group が最大ペア距離 **<25,000ft**(≈4.7mi)。
   同じ垂直井を共有する坑井は地理的に密集している。
2. **group はほぼ純粋な空間分割**。各坑井の**最近傍の 90%** が同group(k=5で81%, k=10で72%)。
   (X,Y) だけで group をほぼ復元できる = フィールド ≒ typewell group。
3. **境界帯で 10% の混在**。10% の坑井は最近傍が**別group**(中央 4,002ft)。隣接フィールド/別pad が
   別の参照井に割り当てられている境目。
4. **group 内は共通底TVTデータム**。group 内すべての typewell スライスは**下端 TVT(tw_tvt_max)が完全一致(spread=0, 100%)**、
   上端のみ可変(top spread 380–1016ft)。= **1本の垂直井を共通の底アンカーから上に伸ばして切り出し**、group は
   **1つの絶対 TVT 軸**を共有する。
5. **坑井方位は双峰(anti-parallel)**。多くの group は azimuth が双峰(中央 pad から両方向へ掘る pad-development、
   az_std 中央 91°)。一部は平行(az_std 3–38°)。横方向長 median ≈6,000ft。
6. **(仮説・未検証)** group 境界をまたぐと TVT データムが跳ぶ。空間的に近い(<8000ft)坑井ペアでも、
   **別group なら共通底TVT が中央 ~210ft ズレる**(同group は 0ft)。exp029(nugget=井固有レベルoffset)/
   exp106(cross-well 面ズレ)で irreducible とされたレベルオフセットの一部は、この**フィールド別レジストレーション**で
   説明される可能性。→ 近傍プールを同group に限定する筋は**未検証**(下記「含意」参照)。

加えて: **滑らかな地域構造**。深さ Z は全域で東/南東に向かって滑らかに沈む(regional dip)。各 group は
その構造上の一点に座る。group 内では深い坑井ほど深い typewell スライス上端を割り当てられる。

## 図

- [fig_map_all.png](fig_map_all.png) — 全773坑井の平面マップ(線分=heel→toe, 色=group)。各 group が密集クラスタを成す。
- [fig_distance.png](fig_distance.png) — 同group内 vs 異group間の距離分布(比0.11)、各 group の空間的広がり(全<25,000ft)。
- [fig_datum_purity.png](fig_datum_purity.png) — (A)kNN同group純度90%、(B)近接ペアでも別groupは共通底TVTが~200ftズレ、(C)境界帯。
- [fig_typewell_slice.png](fig_typewell_slice.png) — 共通底datum(下端spread=0)/上端のみ可変、坑井深さ vs スライス上端。
- [fig_azimuth.png](fig_azimuth.png) — group 別の坑井方位ローズ(双峰=両方向掘り)。
- [fig_regional_dip.png](fig_regional_dip.png) — 平面位置→深さ Z の地域トレンド(東/南東へ dip)。

## 数値の要点

| 指標 | 値 |
|---|---|
| 同group内 坑井間距離 (mid, ft) | median 6,631 / p90 13,543 |
| 異group間 坑井間距離 (ft) | median 61,205 |
| group内 最大ペア距離 <25,000ft の group | **100%** |
| kNN 同group純度 | k=1 **90%** / k=5 81% / k=10 72% |
| 最近傍が別group な坑井 | 79/773 (**10%**, 中央 4,002ft) |
| typewell 下端 tw_tvt_max が group 内完全一致 | **100%**(spread=0) |
| typewell 上端 tw_tvt_min の group 内 spread | median 557ft(380–1016) |
| 近接(<8000ft)ペアの共通底TVT差: 同group / 別group | 0ft / **210ft** |
| group 内 azimuth std (双峰起因) median | 91° |

## モデリングへの含意(仮説、honest CV 未検証)

- **構造的に確立した事実**: 同 group 内の坑井は**同一の物理参照井・共通の絶対 TVT データム**で必ず co-register されている。
  別 group の坑井は独立に参照される(別の参照井)。10% の空間境界帯では、**地理的に最近傍でも別データム**の坑井が
  混入しうる。
- **候補レバー(未検証)**: クリギング/近傍ベース TVT 予測の近傍プールを**同 group に限定**(または別group近傍を減衰)すると、
  境界帯での「別データム近傍」混入を防げる可能性。ただし——
  - exp008: well 単位 ⇔ typewell-group 単位 CV のリーク差は **+0.29ft のみ**(型井共有は地理散在で二次的)。
  - exp107/exp108: 近傍プール限定・近傍 set ensemble は**いずれも NO-GO**(共有 cross-well nugget が支配)。
  - exp106: cross-well 面ズレは irreducible。
  → 「同group限定」は上記とは別軸(データム整合)だが、**期待は薄く、採否は必ず 773 フル honest CV で**判定すること
  ([CLAUDE.md](../../CLAUDE.md) ローカルCVの鉄則)。本 exp は**空間関係の解明まで**で、スコアレバー化は次 exp の課題とする。

## 再現

```bash
python3 EXP/exp112/build_master.py      # → master.csv(773井の空間+typewellスライス特徴)
python3 EXP/exp112/analyze_spatial.py   # → group_stats.csv, fig_map_all/distance/typewell_slice/azimuth/regional_dip
python3 EXP/exp112/analyze_datum.py     # → fig_datum_purity
```

## 結論

**同じ垂直井を共有する坑井群 = 1つのコンパクトなフィールド**(median 6,600ft 圏内に密集、最大 <25,000ft)。
typewell group は地理でほぼ復元でき(最近傍90%)、group 内は**共通底アンカーから切り出した 1 本の垂直参照井 =
共通絶対 TVT データム**を共有する。坑井は中央 pad から両方向へ掘られる pad-development の幾何。地域全体は東へ滑らかに
dip する単一の構造。重複の正体は「フィールドごとに 1 本の参照垂直井を、各坑井の地質区間に合わせて
下端共通・上端可変で切り出して配布」したものだと、空間・TVT 両面から整合的に説明できる。
