# exp132 — 単純PFの参照を「②合体版(自ビルド×型井)」に差し替え、精度比較

## 施策（ユーザ依頼）
exp131② で「自ビルド×型井 距離合体」が**マッチRMSE**を改善した(leak-free, 定数w=0.5で−0.53)。
これを**単純PF(exp011 predict_min)の尤度参照に差し替え**、TVT予測精度(honest 773 pooled RMSE)を
typewell-PF と比較する。ユーザ注意:「**PF最適とマッチRMSE最小は一致するとは限らない**」→ 多数の合体政策を試す。

### セットアップ
- canonical PF([exp011/predict_min.py](../exp011/predict_min.py))の**尤度参照 `eg` だけを差し替え**、運動モデル
  (MOM0.998等)/gs/lik-ensemble は固定 → 参照の効果を純粋分離。全773 honest, **12-seed** lik-ensemble。
- 参照 = `eg = w(d)·GR_build(tvt) + (1−w(d))·GR_typewell(tvt)`(自ビルド非カバーTVTは型井fallback)。
  `d`=評価点のヒール(ビルド区間)からの横方向距離。
- **重み政策**: `tw`(=型井, baseline) / `build`(w=1) / `w025/w050/w075`(定数) / `ramp`(=clip(1−d/2400)) /
  `switch1000/1500`(d<T でハード切替) / `optbin`(exp131のper-bin最適w*)。
- 堅牢実行: 6チャンク独立プロセス並列・BLASスレッド固定・per-well逐次fsync(`pf132.py`)。
- 敵対レビュー2件: 予測経路leak-free / canonical PF忠実 / A/B公平 を確認。**`optbin`は汚染**
  (w*がexp131で評価ゾーン真TVTにフィット=tuning leak)→判定除外。
- **サニティ: persist pooled = 15.9099**(公式773 flat-persistenceと完全一致=集計が公式CVと同一)。

## 結果: honest 773 pooled RMSE (12 seeds)
| 戦略 | RMSE | vs tw | 備考 |
|---|---|---|---|
| persist | 15.9099 | — | sanity ✓ |
| **tw (typewell PF)** | **11.2741** | — | baseline |
| build (純自ビルド w=1) | 11.7902 | **+0.52** | ❌悪化 |
| w075 | 11.5230 | +0.25 | ❌ |
| w050 (マッチ最適) | 11.2672 | −0.007 | ≈tie |
| w025 | 11.0944 | −0.18 | |
| switch1500 | 11.0936 | −0.18 | |
| switch1000 | 10.9500 | −0.32 | |
| **ramp (距離ソフト)** | **10.7844** | **−0.49** | ✅最良(honest) |
| optbin | 11.0469 | −0.23 | [汚染・除外] |

### ★「PF最適 ≠ マッチRMSE最適」は実証された(ユーザの読み通り)
- マッチRMSE最適だった **w=0.5 は PF ではほぼタイ(−0.007)**。近傍マッチ最強の **純build(w=1) はむしろ +0.52 悪化**
  (遠方で型井より劣る/非カバーな自ビルドに尤度を押し付け発散誘発)。
- PF最適は **ramp**(ヒール近傍=自ビルド・遠方=型井へ滑らかに切替)。平均(w=0.5)でなく**距離で配分**が要。

## ★転移性診断 (exp124教訓: 利得が少数発散井集中=thin-tail だとLB非転移)
| 戦略 | 改善井 | pooledΔ | **発散井(tw_rmse>30)除外後Δ** | median per-well Δ | top10井のSSE削減寄与 |
|---|---|---|---|---|---|
| ramp | 377/773 | −0.49 | **−0.08** | +0.000 | 123.7% |
| switch1000 | 308/773 | −0.32 | −0.07 | +0.000 | 153.9% |
| w050 | 406/773 | −0.007 | +0.32 | −0.017 | — |
| build | 383/773 | +0.52 | +1.39 | +0.000 | — |

- **ramp の利得 −0.49 のうち ~83%(−0.41) は ~10-15の発散井救済**。発散井を除くと −0.08 まで激減、
  **median per-well Δ=+0.000(中央の井は無改善)**、累積SSE削減は最初の~10-15井で100%到達(`pf132_compare.png` c)。
  = 典型的 thin-tail([[exp124-blend-search-joint-hgb-gate]]/[[exp012]]/[[exp024]]と同パターン)。
- **ただし ramp/switch1000 だけは「発散井を除いても悪化しない」**(excl-div −0.08/−0.07)。他(build/w050/w075/
  w025/switch1500)は bulk を犠牲に tail だけで勝つ(excl-div +0.13〜+1.39)。**ramp は中央を傷めず tail を救う唯一の安全策**。
- **機序**: 自ビルドの近傍参照(同一ツール・鋭い局所特徴)が PF を**ヒール近傍で発散させない divergence guard**として働く。
  遠方では型井へ譲る。これは[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]](発散が主因)/
  [[exp126-pf-divergence-rescue-selection-vs-gr]](発散救済)の系譜で、参照側から発散を抑える新ルート。

## 結論・採否
🟡 **方向性ポジティブだが要慎重検証**。
- ✅ **ramp(距離ソフト合体)が typewell-PF を honest −0.49 改善**(leak-free, sanity完全一致)。「PF最適≠マッチ最適」も実証。
- ⚠️ 利得は**thin-tail(発散井救済)主体**で excl-div −0.08。exp124 で同型のthin-tail CV利得が **LB +0.43 逆噴射**した
  前科がある。**ただし機序が違う**: exp124はgateのCV過学習、本件は参照変更による構造的divergence guard
  (test側の発散井も同機序で救えるなら転移しうる)。ramp/switch1000は bulk中立なので exp124ほどの逆噴射リスクは低いと見るが、未確定。
- 留保: **12 seeds**。lik-ensemble自体も発散抑制機構ゆえ、128 seeds では tw baseline が改善し ramp 優位が縮む可能性。
- **次手**: ①ramp/switch1000 を 128 seeds で再確認(tail利得が seed数で消えないか) → ②残れば軽い提出で LB 転移を実測
  (thin-tail転移は提出でしか判定不能, exp124教訓)。gsの再較正など PF特異チューニングは余地として保留。

## ファイル
- `pf132.py` 堅牢ランナー(チャンク並列/逐次書込/`--combine`)、`analyze.py` 診断+作図、
  `pf132_results.csv`(pooled)、`pf132_per_well.csv`(井別)、`pf132_compare.png`(4パネル)。

## 提出ノートブック
- [submission_simplePF_ramp_nb.ipynb](submission_simplePF_ramp_nb.ipynb)(builder: `submission_simplePF_ramp.py`)。
  cell0にアタッチ表(コンペデータのみ・外部不要・CPU・出力submission.csv)。`USE_RAMP`トグルで
  ramp(True)↔型井baseline(False, =canonical exp011)を同一コードでA/B。128 seed。
  可視井=物理モデル/隠れ井=単純PF(ramp)。ローカルsmoke(FORCE_HIDDEN)で14151行・NaN0確認済。LB測定待ち。

## LB結果（2026-06-26）→ 🔴 改善なし（thin-tail 非転移 確定）
- **simple-PF(ramp) LB = 9.220**。simple-PF typewell baseline = exp011 LB **9.15** → **+0.07（52井ノイズ±1.6内＝改善せず、点推定は僅か悪化）**。
- **honest CV −0.49（tw11.27→ramp10.78）が LB へ転移せず**。exp132 で診断した通り、利得が ~10-15 発散井救済に集中（excl-div −0.08, median 0）する **thin-tail** だったため、52井LBに乗らなかった。
- [[exp124-blend-search-joint-hgb-gate]]/[[exp012]]/[[exp024]]「少数発散井のCV利得は非転移」の系譜どおり。私が提出前に出した thin-tail 警告が的中。
- ⚠提出は128seed・honest CVは12seed計測でやや非対称だが、結論（改善なし）は揺るがない。
