# exp018 — persistence / PF / KNN-offset の住み分け検証(773井)

> 依頼: persistence・PF・KNN(exp004 offset井空間予測)の3手法を 773井で比較し、それぞれが
> いつ強い/弱いかを検証。ブレンド([predict_gated_seedmax.py](../exp017/) の PF×persistence に KNN を足す)の検討材料。

## 接地(3手法とも eval帯 = TVT_input.isna() = diagnostics と同一集合, 検算済 |Δsse_pers|=4e-9)

| 手法 | pooled RMSE (773) | per-well 中央 rmse | 出典 |
|---|---|---|---|
| persistence | 15.9099 | 10.67 | exp001 |
| **PF** | **11.0791** | 5.63 | exp011 / [diagnostics](../exp012/diagnostics_s128_full.csv) |
| **KNN-offset** | **12.2919** | 8.31 | exp004 `build_reference`+`predict_well`(leak-free) |
| **ORACLE best-of-3** | **7.5735** | — | 各井を真の最良へ振った天井(任意ルータの上限) |

成果物: [build_compare3.py](build_compare3.py)(3手法 per-well 材料)/ [analyze3.py](analyze3.py)(住み分け解析)/ compare3_master.csv。

## どの手法が最良か(773井)

- **PF が最良: 489井(63%)** / **KNN: 224井(29%)** / persistence: 60井(8%)。
- KNN は最良 29% だが **oracle sse の 42% を保持**(=難しい高誤差井で最良 → 効きが重い)。
- pairwise 勝率: PF は KNN に 66% 勝つが、**KNN も PF に 34% 勝つ**(住み分けが実在)。

## いつ強い/弱いか(共変量ビン別 pooled と best%)

### true_drift_max(井の本当の構造ドリフト量)— 最も支配的
| | pooled pers | pooled PF | pooled KNN | best% pers/PF/KNN |
|---|---|---|---|---|
| flatQ1(平坦) | **5.84** | 8.95 | 6.82 | 21 / 43 / 36 |
| driftQ4(大ドリフト) | 26.35 | **15.62** | 19.03 | 2 / 77 / 21 |

→ **persistence は平坦井のみ強い**(flatQ1 で 5.84, 他は最悪)。**PF は全ドリフト帯で主力**、特に大ドリフトで支配(77%)。
KNN は全帯で 21〜36% を取る。

### seed_std_max(PF 自己不確実)— KNN ルーティングの観測可能信号
| | pooled PF | pooled KNN | best% pers/PF/KNN |
|---|---|---|---|
| pfconfQ1(PF自信) | **7.91** | 10.16 | 7 / **76** / 18 |
| pfunsureQ4(PF不安) | 14.56 | 14.26 | 12 / 46 / **42** |

→ **PF が自信を持つ井では PF 圧勝(best 76%)。PF が不確実な井では KNN best% が 18%→42% に跳ね、PF とほぼ拮抗**。
= 「**seed_std_max が高い → KNN を検討**」という観測可能なルーティング信号(exp017 のゲート信号がそのまま使える)。

### その他
- **nbr_dist(オフセット密度)**: KNN は近傍が遠いほど絶対精度劣化(near 11.40 → far 14.19)だが PF も並行に劣化
  (遠い井は皆難しい)→ nbr_dist 単独は KNN 優位の綺麗な信号にならない。
- **gs_clean / knn_known_rmse**: PF/KNN の絶対精度に弱く効くが best% を綺麗には分けない(exp015 の「粗さは弱信号」と整合)。

## ★相補性(ブレンドの核心)

- **PF と KNN は直交**: 誤差 per-well rmse の **Spearman = +0.156**(=失敗モードが別物)。
- **PF が persistence に負ける 187井のうち、KNN が persistence を上回り救済: 127井(68%)**。
- **PF 破綻 top-10 井(余剰sse最大)で KNN が 9/10 で最良**(中央 rmse: PF **35.0 → KNN 7.4**, pers 10.1)。
  → exp015 で「自信満々に誤る破綻井は PF 自己信頼度では捕捉不能、必要なのは独立予測器の不一致」とした結論を**直接実証**:
  その独立予測器 = KNN で、PF の最悪破綻をほぼ全て直す。
- 両方とも persistence に負ける井はわずか 60(=真に平坦/予測不能)。

## 含意 / 次の一手

- **3手法は強く相補的**(oracle best-of-3 = **7.57** ≪ PF 11.08 / KNN 12.29 / 本線 cloud-plane 9.98)。住み分けが明確で、
  **PF×KNN のブレンド/ルーティングが最大のレバー**。
- **観測可能な舵**: `seed_std_max`(PF不確実)が高い井で KNN へ寄せる。exp017 の seed_std_max ランプは
  「PF→persistence」だったが、本質は「**PF→KNN**(独立な構造予測)へ寄せる」べき(persistence より KNN が救済する)。
- ただし素朴な hard ルータ(KNN if known-fit良 & 近傍近)は 11.25 で PF 単体に未達 → **真の honest ブレンド/スタック設計が必要**
  (oracle 7.57 の頭上は大きいが、deployable に落とすのは別問題)。次exp: PF の per-point 予測をキャッシュし、
  PF・KNN・persistence の honest スタック(seed_std_max / knn_known_rmse / nbr_dist をゲート特徴に)を 773 honest CV で。
