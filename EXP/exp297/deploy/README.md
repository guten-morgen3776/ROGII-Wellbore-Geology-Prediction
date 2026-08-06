# exp297 deploy — C354 の推論可能性(★2026-08-04 訂正: 資産は手元にあった)

**調査・設計の全記録は [exp296/deploy/README.md](../../exp296/deploy/README.md) に集約**
(exp296/exp297 で必要な資産は同一のため片方にまとめた)。
yiyu への依頼文 → [HANDOFF_TO_YIYU_ROUTE_B.md](../../exp296/deploy/HANDOFF_TO_YIYU_ROUTE_B.md)

## 要点

- ★★**訂正: C354 の推論資産は 69ファイル全て手元にあった**
  (`yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets/`、1.1GB)。
  当初「無い」と判断したのは CV610 パッケージ(109MB)だけを見ていた誤り。
  → **ルートA(我々の NB で完結)が可能**。ただし手元にあるのは **old(quarantined)版**
  (C354 単体 6.9563 / strict は 6.9715、残差相関 0.990)。
- old 版で測り直すと **exp297 B1 = 5.9909**(strict 版 5.9947 と Δ−0.0038 = MDE 以下)。
- ルートB(yiyu の kernel に我々のアームを足す)も依然として有効な選択肢として残る。
- ★**実測の結論: L2s(彼らの4アーム + 我々の TabM + 我々の M2(e233)、m2_nested を落とす)= 773CV 6.0003**
  は、我々のエンジンで測った exp297 B1 **5.9947** と **Δ 0.0056 = MDE(0.0132)以下で区別できない**。
  → **本 exp の 5.9947 は、彼らの kernel 側で実質的に再現できる**。

## 我々が渡すもの(Tier2)

| データセット | 用途 |
|---|---|
| `rogii-exp283-m2lib` | M2(exp233)。**重み不要・その場フィット** |
| `rogii-exp292-tabm`(101MB) | TabM 10モデル + 前処理 |
| `rogii-exp276-geo-assets` (+ `rogii-cnn-sdf-v31`/`v351`) | TabM が食う 421特徴の生成 |

★**渡す必要が無いと判明したもの**: 我々の CNN-SDF(彼らの GSN と ρ 0.994、併存も差替も悪化)/
ModelB441(−0.006 = MDE 以下)。詳細は [exp296/deploy/README.md §4](../../exp296/deploy/README.md)。

## 我々のエンジンで測った B1 の定数(参考・ルートA用に保存)

```python
BLEND_ARMS  = ("modelb441", "warp", "hmm", "sdf_arm", "tabm", "m2", "c354")
BLEND_W     = (0.013599, 0.033982, 0.014496, 0.356085, 0.184273, 0.166745, 0.23082)
BLEND_CUBIC = (1.1061678612916757, -0.0036946502083096506, 0.00012487995270491818)
```
