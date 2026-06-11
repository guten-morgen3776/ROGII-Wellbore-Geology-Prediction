# exp043 — 4エポック学習ログの分析 + early stopping 設計

対象ログ: [`lb-15-481-cnn-sdf-train.log`](lb-15-481-cnn-sdf-train.log)（元 NB を Kaggle で実行した 4 epoch × 4 fold の出力）
生成 NB: [`lb-15-481-cnn-sdf-train-earlystop.ipynb`](lb-15-481-cnn-sdf-train-earlystop.ipynb)

![per-fold curves](out/cv_curves_per_fold.png)

（上図は **元の 4 エポックログの実数値**から描いたもの。上段=train loss / val SDF loss、下段=val RMSE。
赤点=各 fold の best epoch、灰破線=persistence 15.91。生成 NB を回すと最大 20 エポックまで延びる。）

## 1. ログ実数値

| fold | ep1 | ep2 | ep3 | ep4 | best | train loss ep1→ep4 | val SDF ep1→ep4 |
|---|---|---|---|---|---|---|---|
| 0 | 15.71 | **15.42** | 15.73 | 15.43 | 15.42 (ep2) | 0.360→0.224 | 0.253→**0.227** |
| 1 | 15.32 | 15.04 | 15.06 | **14.55** | 14.55 (ep4) | 0.349→0.224 | 0.268→**0.214** |
| 2 | 16.07 | 16.41 | 17.12 | **15.48** | 15.48 (ep4) | 0.367→0.218 | 0.241→**0.218** |
| 3 | 16.36 | 15.14 | 14.90 | **14.74** | 14.74 (ep4) | 0.360→0.219 | 0.249→**0.213** |

**Average CV = 15.05 ft**。1 epoch ≈ 65s、4 fold×4 epoch 合計 ≈ 1065s（約18分）。

## 2. loss の下がり方からの読み取り

1. **train loss は単調減少（0.36→0.22）で ep4 でも下げ止まっていない** → モデルは **未学習（underfit）**。
2. **val SDF loss は 4 fold すべて ep4 が最小**。過学習の兆候（val が上昇に転じる）はまだ無い＝**伸びしろが残っている**。
3. **best RMSE は 4 fold 中 3 fold が最終 ep4**。つまり **4 エポックでは打ち切りが早すぎる**。
4. **val RMSE は val SDF loss よりはるかにノイジー**。
   - fold2 は `16.07 → 16.41 → 17.12`（2 連続悪化）→ ep4 で `15.48` に急落。
   - fold0 は `15.71 → 15.42 → 15.73 → 15.43`（上下動）。
   - 原因 = RMSE は **Viterbi デコード（argmin 経路）＋ 1ft 逆写像**を通した**非平滑な指標**。SDF 場が少し動くと
     最適経路が別の谷に飛び、RMSE が階段状に跳ねる（GR エイリアスで谷が複数あるため）。val SDF loss は
     画素単位の連続量なので滑らか。

## 3. 結論 → early stopping の設計

- **「早く止める」より「もっと回す＋止め時を自動化」が正しい**。4 エポックは underfit なので、単純に early stop を
  足すだけでは（まだ改善中なので）何も起きないか、ノイズで誤発火するだけ。
- 採用した設定（NB に実装済み）:
  - `EPOCHS = 4 → 20`（伸びしろを使えるよう上限を上げる）。
  - **early stopping: 監視 = val RMSE（競技指標に一致）、`patience = 5`、`min_delta = 0.01 ft`**。
    - patience を **5** と大きめにしたのは §2-4 のノイズ対策（fold2 は 2 連続悪化があるので patience<3 だと
      本物の改善前に誤って止まる）。
    - `min_delta=0.01`：0.01ft 未満の改善は patience をリセットしない（ノイズで延命しない）。
  - best チェックポイント（`fold_{k}_best.pth`）は **val RMSE が厳密に更新したら都度保存**。これは元コードと同じで、
    `infer.py` がそのまま best を読むので **推論側は無改変**。
  - 各 epoch の `train_loss / val_sdf_loss / val_rmse / lr` を `training_history.json` に**逐次保存**
    （fold 途中でクラッシュしても描画できる）。
- **補助指標**: 監視は RMSE だが、より滑らかな **val SDF loss** も記録・プロットして「まだ学習が進んでいるか」を
  目視判断できるようにした。実運用では「val SDF loss が下げ止まる ＝ 本当の収束」を併読するのが安全。

## 4. 追加した可視化

学習後セルが `training_history.json` を読み、2 枚の PNG を出力:
- **`cv_curves_per_fold.png`**: fold ごとに（上）train/val-SDF loss、（下）val RMSE（best 赤点・persistence 基準線）。
- **`cv_curves_combined.png`**: 全 fold を重ねた train loss と val RMSE。

## 5. 注意・限界

- これは **学習を速く回すための整備**であって、**手法の天井（≈persistence）を変えるものではない**
  （[EXPLAINER.md](EXPLAINER.md) §10：GR エイリアス壁＋オフセット井 X,Y 未使用）。エポックを増やせば
  CV は 15.05 から多少改善しうるが、PF(11.08)・空間スタック(8.6) の桁には届かない見込み。
- CV 分割は型井 GR 完全一致ハッシュ止まり（exp042 の 54 群より非保守的）なので、CV はやや楽観の可能性
  （元 LB 15.585 との +0.4 ギャップと整合）。エポックを伸ばして CV を詰めるほど、この楽観ぶんが LB で
  目減りしうる点に注意。

## 6. 答え合わせ — early-stop 実行結果（[`rogii-exp043.log`](rogii-exp043.log)）

§3 で立てた「4 エポックは underfit、`EPOCHS 4→20` + early stop で伸びる」という予測を、ユーザが実際に
Kaggle で回して検証した。**結論: underfit 診断は正しかったが、解消しても CV は動かなかった。**

| fold | best Val RMSE | best ep | trained ep | (4ep版 best) |
|---|---|---|---|---|
| 0 | 15.24 | ep3 | 8 | 15.42 |
| 1 | 14.47 | ep15 | 18 | 14.55 |
| 2 | 15.63 | ep3 | 8 | 15.48 |
| 3 | 14.82 | ep6 | 11 | 14.74 |

**Average CV 15.041 ft（4ep版 15.05 から −0.01 = 横ばい）**。

1. ✅ **予測の前半（underfit）は的中**: train loss は ep を伸ばすと降下を続け（fold1 0.39→0.19）、
   **val SDF loss も降下継続**（fold1 0.27→0.21）。ep4 で打ち切るのは確かに早すぎた。
2. ❌ **予測の後半（だから CV が伸びる）は外れ**: fold1 は ep15 まで回しても 4ep 値から **−0.08** のみ、
   fold2/3 はむしろ別 seed で +0.1 前後悪化。平均は完全横ばい。**学習予算は律速ではなかった**。
3. ★**目的関数とメトリクスの乖離が正体**: 画素 MSE（val SDF loss）を下げても、Viterbi デコード後の
   軌跡 RMSE（val RMSE）は persistence 床で頭打ち＋ノイジーのまま。これは §2-4 で予兆していた
   「SDF 場が動くと最適経路が別の谷へ飛ぶ（GR エイリアスで谷が複数）」現象が、**epoch 全域で持続する
   構造的天井**だと確定したことを意味する。詳細・図・exp045 との関係は [README.md](README.md) §追補2。
