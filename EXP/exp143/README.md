# exp143 — likpf(128-seed lik-PF) を HGB に注入する因果テスト

## 目的（exp137 からの接続）

exp137 で「U2Net(honest 9.30) が単一HGB(10.41) を ~1ft 上回る」ことを確認。続く診断で：

1. **誤差分解（[[exp137]] error_decomp）**: U2Net優位の **76% が between-well(井ごとDCレベルoffset)** 成分。
   平滑では原理的に縮まない成分で、MD平滑プローブも ~0.01ft で無効（continuity/平滑は勝負所でない）。
2. **PF特徴の突き合わせ**: U2Netの最重要特徴 = `likpf_s12/s8/s5`（128-seed 尤度加重PFアンサンブル、
   `likpf_s12_d` は全56中ablation 1位 +0.22ft）。**HGB(exp075 combined_top30) には likpf も pf_ens も無く**、
   単一 `pf_ancc_delta` に依存（HGB全体2位 imp0.109）。役割が真逆（HGB主力pf_anccはU2Netで死特徴）。

→ **仮説**: U2Netの強さは「likpf という特別に強いPF特徴」を持つから（特徴の差）か、それとも
conv が likpf を活かすアーキの差か。**HGB に likpf を足して直接検証**する（ユーザ依頼）。

## 設計（クリーン A/B・同一 harness）

- **BASE** = combined_top30（exp075/exp071 と完全同一: `train_hgb_oof`[tw-fold warm_start早停] → `apply_pp`[pf_ancc 9%混合 + ramp]）
- **PLUS** = combined_top30 + {`likpf_s5_d`, `likpf_s8_d`, `likpf_s12_d`}
- 変えるのは **likpf 3列の有無のみ**。fold / pp / HGBパラメータ / eval点(3,783,989) すべて固定。
- likpf は `EXP/exp137/features_cache.pkl`（公開SCA-U2Net NB産、delta空間）から抽出。
  **eval点整合は md_since 一致で検証**（幾何量, PF実装非依存）→ 全773井一致を確認済。
- 評価 = pooled RMSE と **between/within 分解**。判定:
  - HGB+likpf の **between が 8.08 → 6.97(U2Net) に近づく** → **特徴(likpf)が主因**。
  - between が動かない → likpf は行独立HGBでは活きない → **conv アーキが likpf を解錠**している。

## 事前の手がかり

- `likpf_s12_d` の **corr_target = 0.748**（HGB主力 `pf_ancc_delta` の 0.56 より強い）。生相関では likpf が優位。
- ただし「相関が強い」≠「pooled RMSE / between を改善する」（[[exp093-blend-orthogonality-ceiling]] の直交性天井・共線の教訓）。

## 結果

ベースライン完全再現（raw **10.4709** = exp075 `r_raw` 厳密一致 / pp **10.4142**）。likpf 3列を足すだけで：

| model | between (DC) | within | total | between% |
|---|---|---|---|---|
| persistence | 13.0952 | 9.0354 | 15.9099 | 67.7% |
| HGB base(top30) | 8.0823 | 6.5675 | 10.4142 | 60.2% |
| **HGB +likpf** | **7.2790** | **6.1597** | **9.5355** | 58.3% |
| U2Net refined | 6.9735 | 6.1598 | 9.3045 | 56.2% |

**likpf注入の効果 ΔRMSE = −0.8787**（10.4142 → 9.5355）。内訳: between 70.4%（8.082→7.279, −0.803）/ within 29.6%（6.567→6.160, −0.408）。

## 結論 ★特徴(likpf)が主因、アーキ/連続性ではない

- **likpf 3列を HGB に足すだけで U2Netとの差 1.11ft のうち 0.88ft(=79%)が消えた**（10.41→9.54、U2Net 9.30 の目前）。
- 効果の **70% が between(井ごとDCレベル)** 成分＝**U2Net優位が乗っていた当の成分**を直接回収。
- **within は 6.1597 で U2Net(6.1598)と完全一致** → 「MD方向conv/連続性」の井内成分アーキ優位は **ゼロ**。
  平滑が効かない([[exp137]] error_decomp ~0.01ft)のと整合：勝負所は連続性でなく per-well レベルで、それを決めるのは likpf 特徴。
- **正体 = 128-seed 尤度加重PFアンサンブル `likpf`**。HGBが単一 `pf_ancc_delta` しか持たず likpf を欠いていただけ。
  ユーザ仮説（地層系は同等→残る容疑はPF系→PF特徴差）が的中。生相関でも `likpf_s12` corr_target=0.748 > `pf_ancc` 0.56。
- 機序: 128 seed を尤度加重平均し PF最大の失敗要因「seed発散」([[exp096]])をならす → 井ごとレベルが安定 → between低下。
- **残差 0.23ft**（U2Netがまだ僅か上, 全て between=level 成分; within は同点）= 足さなかった `likpf_s3`/`pf_ens`(16-seed) や
  他特徴/微小アーキ寄与の可能性。**主役ではない。**
- **★[[exp141]] の訂正**: 「per-wellレベルoffsetはirreducibleで木は引けない(漏れ利得≈0)」は部分的に誤り。
  level は **likpf 特徴で 0.80ft 回収可能**。壁は「木の限界」でなく「HGBがlikpfを持っていなかった」こと。

## 副産物・次の一手

- **HGB+likpf = 9.54 は新・最良級の単一モデル**（重いU2Net 9.30 をほぼ安価に代替）。だが honest CV 利得の **LB転移は別問題**
  （[[exp124]]/[[exp132]]/[[exp133]] の thin-tail 非転移の前科）。**利得がdiffuseかthin-tailか**の井別分布チェックが必要。
- 追検証候補: `likpf_s3`/`pf_ens` も足して残差0.23ftがどこまで縮むか（特徴 vs アーキの残り分離）。
- ブレンド価値: HGB+likpf を exp041/exp119 blend に足したときの直交利得（likpf は exp075 d_sub1 と相関するため要実測）。

## 成果物

- [exp143_run.py](exp143_run.py) … A/B 再学習 + between/within 分解 + 図。
- `oof_base_top30.npz` / `oof_plus_likpf.npz` … 各 d_sub1（apply_pp 後）キャッシュ。
- [exp143_decomp.png](exp143_decomp.png) … between/within 棒グラフ。
- [run.log](run.log) … 実行ログ。
