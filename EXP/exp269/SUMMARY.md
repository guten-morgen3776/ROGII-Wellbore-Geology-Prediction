# exp269 総括 — ModelB **v5**: exp265 アンカー × ⑦d CNN-SDF sg pass

**全数値は 773井 honest OOF・`GroupKFold(5, groups=well)`・drift 空間 pooled RMSE の実測値**(2026-07-23 完走)。
設計は [README.md](README.md)、分析は [eval_v5.py](eval_v5.py) → [eval_v5.json](eval_v5.json) / [eval_v5.png](eval_v5.png)。

---

## TL;DR

1. **⑦d(SDF sg pass)を deploy アンカー exp265 に足すのは CV null。** v5 − v5base = **+0.0074**(CI[−0.071,+0.087]、P=0.44)。
   設計書 §2.2 の予測帯 −0.09〜−0.17 は**外れ**。
2. **理由は交互作用**(=+0.726、CI[+0.499,+0.961]、有意): **exp265 アンカーは既に SDF を w=0.40 で含む**ので、
   sdf_sg を足しても新情報がほぼ無い。弱アンカー exp249 では ⑦d が **−0.719**(P=1.000)効く = SDF 情報自体は価値があるが exp265 が回収済み。
3. **本命 v5(6.7901)≈ v5base(6.7827)≈ exp265 アンカー(6.7946)。** → v5 as-specified は exp265 に CV で何も足さない。
   deploy して exp265 の LB 6.004 を超える理由は CV 上は無い。
4. ★**予想外の副産物**: **v5na(exp249 アンカー + SDF 特徴)= 6.6014** が exp265(6.7946)より −0.19 良い。
   「中立アンカーに 4 アームを特徴として与え GBDT に非線形ブレンドさせる方が、事前最適化した線形 exp265 ブレンドより良い」可能性。
   ★ただし **v5na は confound(best-epoch + fold-peer + sdf_base_d 露出)が最大**の構成で、§0.5 が警戒したもの。CV では魅力的だが LB 未検証。

**exp269 の確定結論: 設計どおりの ⑦d は deploy アンカーで null(exp265 が SDF を既に内包)。これ自体が価値ある negative result。**
v5na の 6.60 は別の問い(アンカー設計)を開くが、CV confound が大きく LB 実測が要る。

---

## 1. 変種テーブル(全て 773井 honest OOF)

| variant | anchor | ⑦d(+sdf sg) | 列数 | **RMSE** | level | swing | 学習 |
|---|---|---|---:|---:|---:|---:|---:|
| v4(既存, exp262) | exp249 | no | 368 | 7.3204 | 5.290 | 5.061 | 流用 |
| **v5base** | exp265 | no | 368 | **6.7827** | 4.842 | 4.750 | 41分 |
| **v5(本命)** | exp265 | **yes** | 411 | **6.7901** | 4.835 | 4.768 | 38分 |
| **v5na** | exp249 | **yes** | 411 | **6.6014** | 4.692 | 4.643 | 43分 |
| (参考) v3base | exp249 | no | 329 | 7.5529 | 5.536 | 5.138 | — |
| (参考) exp265 アンカー単体 | — | — | — | **6.7946** | — | — | — |

---

## 2. ★中心の A/B(井単位ペア bootstrap, n=10000, seed=20260723)

| 比較 | 測る効果 | Δ | 95%CI | P |
|---|---|---:|---|---:|
| **v5 − v5base** | ★**⑦d @ exp265(中心量)** | **+0.0074** | [−0.071, +0.087] | 0.44 |
| v5na − v4 | ⑦d @ exp249(弱アンカー) | **−0.7190** | [−0.959, −0.480] | 1.000 |
| v5base − v4 | アンカー差替 exp249→exp265 | −0.5377 | [−0.812, −0.260] | 1.000 |
| **交互作用** | (v5−v5base)−(v5na−v4) | **+0.7264** | [+0.499, +0.961] | — |

**読み**:
- 中心量 v5 − v5base は **CI が 0 を跨ぎ P=0.44** = ⑦d は deploy アンカーで**効果ゼロ**(むしろ符号は僅かに悪化側)。
- 弱アンカーでは ⑦d が −0.72 効く。**差は交互作用 +0.73(有意)**に集約 = 「exp265 が SDF を既に w=0.40 で含むので二度目の露出は無駄」。
  → 設計書 §2.3 / §0.5 が予告した「強アンカーほど ModelB の上積み余地が減る」が**そのまま実測された**。

---

## 3. なぜ予測(−0.09〜−0.17)が外れたか

設計書 §2.2 は「アンカー線形除去後の残差 sd(sdf@exp265 3.37ft)」から −0.12 を予測した。だが:
- この残差 sd は **level 軸の話**で、exp265 に w=0.40 で入った SDF の情報は base 特徴(full249)+ アンカーで既にほぼ尽くされていた。
- ★[exp259](../exp259/README.md)(cseg は full249 と冗長で利得ゼロ)と同型: **アームが既にアンカー/base に内包されていると、sg pass で再露出しても効かない**。
- 敵対レビュー([README §0.5](README.md) の訂正)の「exp265 に w=0.40 で入った SDF の限界寄与は未測定で小さいかもしれない」という懐疑が**当たった**。

---

## 4. ★v5na = 6.60 の扱い(慎重に)

v5na(exp249 アンカー + SDF を特徴として露出)は exp265(6.7946)より **−0.19** 良い。これは
「SDF をアンカーに焼き込む(exp265→v5=6.79)」より「中立アンカーで GBDT に特徴として非線形ブレンドさせる(v5na=6.60)」方が良い、
という**アンカー設計の別問題**を示唆する。

★**ただし v5na は本 exp で最も confound 露出が大きい構成**([README §0.5](README.md)):
- SDF を sdf_base_d + sdf_sg 43列として**学習 GBDT 特徴に全井露出**(best-epoch on val 選択 + fold-mismatch peer)。
- しかも**弱アンカーで最大レバレッジ**の条件。
- [exp248](../exp248/README.md)/[exp250](../exp250/README.md): favorable アームの feature 化が CV↑ LB↓ に**逆転した実測前例**(blend 転移 ≠ feature 転移)。

→ **v5na=6.60 は CV では魅力的だが、LB 転移が最も不確実。**採否は confound を割り引くか LB を測るまで保留。

---

## 5. 実装記録(すべて検証済)

exp262 の 7 スクリプトを exp269 に fork。改修は限定的で、全ゲート通過:

| 対象 | 改修 | 検証 |
|---|---|---|
| [build_sidecars.py](build_sidecars.py) | P_SDF / EXP265_W / SDF注入(fallback+module 両経路) / resolve_anchor(sdf,exp265) / argparse | ✅ **sdf 8.083019 / exp265 6.794628 / persistence 15.9099 / `_true_abs` bit一致** |
| [train_modelb.py](train_modelb.py) | `add_cross_sdf`(25列)inline + need_sdf / anchor dict(landmine 回避) / sdf sidecar読 / 行順ゲート / anchor_label禁止assert | ✅ v5=411/v5base=368/v5na=411、**全5ゲート max\|Δ\|=0** |
| [build_cross_features.py](build_cross_features.py) | `add_cross_sdf` パリティ(with_sdf) | ✅ **verify-against-trainer 63列 bit一致**(blend035 の exp249sg ハードコード名も一致) |
| [eval_v5.py](eval_v5.py) | 集計・bootstrap・level/swing・P1 λ掃引・図 | ✅ v4=7.3204 再現 |

★列仕様 v5=411: base249 + sg17 + memb29 + warp_sg17 + hmm_sg17 + sdf_sg17 + cross(warp17+hmm21+sdf25) + hmm_base_d1 + sdf_base_d1。
★`add_cross_sdf` 25列 = sdf_symmetric9 + tri_origin8 + quad_stack6 + sdf_raw2。既存 dual_origin/tri_stack/src_stack_* は不変。

**所要(実測、M5 ローカル逐次)**: sidecar exp265 sgmember 17分 + sdf sg 12分 / 学習 v5base 41分・v5 38分・v5na 43分 / **全体 12:41→15:12 = 2.5h**。
RSS ピーク 5.7GB(411列 memmap 6.2GB)。事前推定どおり(exp262 の実測ベース)。

---

## 6. 判定と次手

★**設計どおりの v5(exp265 アンカー + ⑦d)は CV null。** → §7 に決定を記す(結果監査中)。

- P1(学習ゼロ代理): λ·exp265 + (1−λ)·v4 の最適 λ*=0.75 → 6.7231。ModelB(v4=exp249土台)は exp265 と脱相関する情報を持つが、
  **v5base(exp265 を土台に再学習)はその利得を取れない**(6.7827)= 強アンカー土台では ModelB が anchor を再生産するだけ。
- ★**純リークは LB 中立**([README §0.5](README.md))なので、CV null は「deploy でも exp265 と同じ」を意味する見込み。
  唯一 LB を動かす exp248型 population mismatch は v5 では起きにくい(v5≈exp265 なので出力がほぼ同じ)。

---

## 7. 決定(結果監査 = 2レンズ敵対監査を反映)

★**結論: ⑦d は CV-null。exp265(LB 6.004)を team 最良として据え置く。v5 は提出しない。v5na は追わない。**

### なぜ(監査の一致点)
1. **⑦d の null は「失敗した測定」ではなく機序で説明できる確定結果**。v5−v5base=+0.007(P=0.44)+ 交互作用 +0.726(有意)
   = **exp265 が SDF を w=0.40 で既に飽和させている**。→ 「SDF を再注入する」攻め筋を高い確度で閉じた = **これが exp269 の価値**。
2. **v5 スタック全体がアンカーに何も足していない**: v5 6.7901 vs exp265 アンカー 6.7946 = **−0.0045(seed ノイズ床 ±0.04-0.09 内)**。
   v4 で −0.163 あった「ModelB のアンカー超え」が v5 では ~0 に潰れた。→ **CV 上、v5 を deploy する理由が無い**。
3. **v5na=6.60 は "同じ SDF 信号を危険な経路で通しただけ"**。監査の分解:
   - v5na−v4 = −0.719 のうち **−0.538 = SDF がアンカー経由で入る分**(= v5base−v4 の大きさ、exp265 が LB 6.004 に 80% 転移させた実証済みの経路)。
   - 残り **−0.181 = feature-化のみの surplus**(GBDT 非線形選択 + fold-peer/best-epoch confound、大半 LB 中立)。
   - ★**cross-anchor**: v5na は exp249 アンカー(deploy 基線 LB 6.385)上。CV 6.60 < exp265 6.79 は土俵違い + LB 中立 confound で膨張。
     期待 LB ≈ **5.9-6.0 = exp265 6.004 とほぼ tie**、明確な勝ちではない。**同じ信号を、実証済みの blend 経路でなく exp248-リスクのある feature 経路で通しただけ**。

### exp248 との決定的な違い(v5na が破滅しない理由・でも勝てもしない理由)
SDF は **public-favorable**(gap −1.78)で、exp248 を殺した UK族(gap +0.9〜+1.96)とは**符号が逆**。
favorable アームの feature-化は population-mismatch ペナルティを持たない([exp202](../exp202/README.md) が positive 前例)。
→ **v5na は破滅しない**が、利得は exp265 が既に回収済みなので**上回りもしない**(tie 期待)。

### 次手(監査の推奨)
| 案 | 評価 |
|---|---|
| **(a) ★採用**: ⑦d null を exp269 の結論として確定、exp265 据え置き、提出しない | **推奨**。CV + 交互作用で既に決定的。null 確認に提出枠を使わない |
| (b) v5 を LB 提出 | ✕ negative EV。upside≈0、唯一 LB を動かす exp248型は downside のみ、deploy 工数 2.5-4.5h |
| (c) v5na を LB 提出 | ✕ dominated。同じ SDF 信号を危険な経路で。期待 tie。やるなら先に **v5lite(sdf_base_d 1列)/ P5(fold-id probe)** で confound を bound |
| (d) **P1 凸ブレンド** λ·exp265+(1−λ)·v4(λ*=0.75 → CV 6.7231) | ○ 唯一の positive-EV な安手。**LB 実測済みの2つ(exp265 6.004 / v4 6.385)を混ぜるだけ・学習ゼロ・feature-化リスク無し**。ただし within-family blend で +0.07 は控えめ、public 52井転移は不確実 |

★**戦略的含意**: [exp257](../exp257/README.md)/[exp265](../exp265/README.md)「blend 利得は脱相関から」に照らすと、**SDF はもうスタックで飽和**。
次の実利得は SDF 再注入ではなく**新しい脱相関アーム**([exp260](../exp260/README.md) GRU 等)から来る。

### 監査が残した正直な限界
- v5/v5na の CV は sidecar confound(fold-peer + best-epoch、未相殺)で膨らんでおり、**P4/P5 無しに private 選定へ使うべきでない**(→ (a) を補強)。
- 「confound は LB 中立」は exp262 の哲学で妥当だが、この sidecar について**測定はしていない**(assumption)。ただし (a) はそもそも v5 を使わないので影響しない。
- P1 の −0.07 は within-family blend なので LB 転移は不確実。使うなら**投機的な1提出**として。
