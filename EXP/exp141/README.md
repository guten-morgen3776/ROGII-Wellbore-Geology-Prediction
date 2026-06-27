# exp141 — exp075 単一HGB を wid-fold で測り直し（U2Net 10.18 vs HGB の公平比較）

## 施策（ユーザ依頼）
exp140 で新公開 SCA-U2Net の honest CV=10.18 が exp075 単一HGB(10.41)を上回った。だが両者は
**CV分割の粒度が違う**:
- exp075 HGB = **typewell-group fold**(同フィールド井を train/val で厳しく分離)
- exp140 U2Net = **wid単位 GroupKFold**(同フィールド近傍井が train/val に跨る = 緩い)

そこで「U2Net の勝ちは CV粒度の人工物か」を検証するため、**同じHGB・同じ特徴・同じ後処理のまま
fold粒度だけ wid に替えて**測り直す。実装は exp071/exp075 のハーネス流用（`train_hgb_oof` の fold map
引数を差し替えるだけ）。

### プロトコル
| tag | 分割 | 性質 |
|---|---|---|
| `tw` | typewell-group 5-fold（exp075 既存キャッシュ `oof_*.npz` 再利用） | 厳しい |
| `widA` | 標準 `GroupKFold(5)` on wells `[155,155,155,154,154]` | 緩い(均等) |
| `widB` | **exp140 が復元した実分割**（`per_well_rmse.csv` の excl_fold）`[169,89,212,149,154]` | **U2Netと同一分割** |

評価=raw HGB OOF と apply_pp(persistence shrink) の pooled TVT RMSE。**raw 同士が U2Net 10.18 と最もフェア**。
サニティ: persistence pooled = 15.9099 ✓。

## 結果（pooled TVT RMSE, 773井）

| 特徴セット | protocol | raw HGB | apply_pp |
|---|---|---|---|
| combined_top50 | tw | 10.4687 | **10.4059** |
| | widA | 10.6475 | 10.5867 |
| | **widB（U2Netと同一分割）** | **10.8543** | 10.7320 |
| combined_top30 | tw | 10.4709 | 10.4142 |
| | widA | 10.6045 | 10.5446 |
| | widB | 10.9965 | 10.8701 |

参照: **U2Net exp140（wid-fold=widB分割, raw）= 10.18** / exp075 tw raw = 10.47。

## 結論 = 🔴 「CV粒度の人工物」仮説は反証。U2Netの勝ちは本物で、実は **もっと大きい**

1. **wid-fold は HGB を楽にしない。むしろ悪化**: tw 10.47 → widA 10.65 → widB 10.85（top50 raw）。
   予想した「同フィールド井リークで緩くなる」効果は出ない。
   - 機序: 支配誤差は per-well レベルオフセット([[exp105-good-vs-bad-well-discriminator]]/[[exp106-geology-surface-estimation-error]])で
     **irreducible**。連続な空間特徴の木モデルは同フィールド近傍井から held-out 井**固有**のオフセットを引けない
     (field IDを引ける特徴がない)→ 漏れ利得≈0。逆に typewell-fold は丸ごと一フィールドを抜く=HGBに最も有利な分割。
   - widB は著者の GroupKFold で**不均一**[169,89,212,149,154]=難井が大fold(212)に偏り更に悪化(widA<widB)。
2. **同一分割(widB)での真のフェア比較**: 全く同じ773井 hold-out 分割で、
   **U2Net raw 10.18 vs HGB raw 10.85 → U2Net が 0.67ft 勝ち**（top30 は 10.18 vs 11.00 = 0.82ft 勝ち）。
   さらに U2Net は HGB の**最良プロトコル(tw 10.41)すら −0.23 上回る**。
3. → 「HGBより良い」は **CVのいたずらでなく実差**。原因は exp140 の議論どおり
   **(a) 特徴配合の違い**(U2Netは DTW多scale / multi-scale NCC / likpf 4-scale / 生GR系列を持ち、HGBは持たない。
   逆にHGBは exp075最強の e70近傍構造ドリフトを持つ) と
   **(b) 系列(along-hole)表現**(窓512 seq2seq でノイズの多い method-channel を近傍文脈で平滑、eval zoneの平坦TVT構造に直結)。

## 注意・留保
- U2Net は重み固定(wid-GroupKFold学習)ゆえ **tw-fold で測り直せない**。最もフェアな比較は widB(同一分割)で、そこでも U2Net 完勝。
- これは standalone 精度の話。**blend価値は別**（直交性が出るかは未検証, [[exp093-blend-orthogonality-ceiling]]/[[exp124-blend-search-joint-hgb-gate]]）。
- feature leakage(空間imputerが全井で自己除外のみ)は HGB/U2Net 共通ゆえ比較では相殺。

## 再現
```
EXP/exp008/.venv/bin/python EXP/exp141/run_widfold.py   # widA/widB の HGB OOF(~70分, 各oof_*.npzにcache)
```
出力: `results.csv`, `fig_protocol.png`, `oof_{set}_{widA,widB}.npz`。
