# exp152 detour — PER-WELL GATED BLEND (stack ⊕ U2Net) ⇒ 🔴 NO-GO (zero realizable gain)

## 施策
Headline は stack(proj_aug 8.151)⊕ U2Net kitchen-sink(u2net_ks 8.579)の **大域凸ブレンド w≈0.347 → honest CV 7.977**。
これを exp041 の「per-well gated combiner」レシピ(LB に **over-transfer** した設計)で井別重み w(well) に
拡張すれば、大域 w を上回れるか。

**アーキ(exp041 verbatim)**:
- per-well oracle 重み w* = argmin_w ‖target − ((1−w)·stack + w·u2net)‖²(井別1次LS, clip[-0.5,1.5])
- **DIFFUSE GBDT**(depth3/leaf15, exp124 の shallow 罠を回避)で leak-free 特徴 → w* を回帰
- **NESTED-CV**(gate は train fold のみで学習)、per-fold global w_g へ **λ で縮小**
- per-well 十分統計(See,Seg,Sgg,n)で任意 w の pooled SSE を厳密化

**leak-free 特徴(4セット, surface/geology は除外)**:
1. `consist_new`(11): 2腕の井別 mean/std/absmean、disagree mean/rms/std、su_corr、n
2. `+pf`(26): pf_diag.pkl の disagree/width/neff/loglik/C(confidence)の井別 mean/std/p90
3. `+041`(38): exp041 train table の **予測整合性12列のみ**(seedstd*, disagree_rms, sel_uk_corr…)
4. `all+geo`(53): + 良性幾何(md_total/frac_eval/zdip*/tortuosity/gr_std/tw_len…)

## 結果(`exp152_gated_blend.py` / `.log`, 全773 honest, typewell-group 5-fold leak-free)

| | pooled RMSE |
|---|---|
| persistence sanity | 15.9099 ✓ |
| stack proj_aug | 8.1512 |
| u2net_ks | 8.5790 |
| **大域 w\* = 0.347(headline blend)** | **7.9768**(per-fold refit OOF 7.9781) |
| per-well oracle(clip)天井 | 6.8866 |
| per-well oracle(unconstrained) | 6.4520 |

**nested-CV gated(全4特徴セット × λ∈{0,.2,.3,.5,.7,1.0})**:
- **最良は常に λ=0.0(=大域 w)で tw-OOF 7.9781**。λ>0 はどの特徴セットでも **単調悪化**(λ=1で +0.07〜+0.12)。
- shallow GBDT(exp124型)も悪化(λ.3/.5/.7 = 7.982/7.989/7.998)。

**diffuse_screen(gated vs 大域-w)**: `median_perwell_delta=0.0, n_improved=0/773, excl5/20/50_gain=0.0` → **利得そのものが存在しない**(λ=0 が選ばれ gated==global)。

参考(転移する側): **大域-w blend vs stack** は median −0.091 / n_improved 428/773 / excl50 −0.100 = **DIFFUSE**(headline blend は健全に転移見込み)。

## 結論 🔴 NO-GO（per-well gating は stack⊕U2Net で梃子にならない）
- per-well oracle 天井 6.89 と大域 7.98 の間に ~1.1ft の余地はあるが、**leak-free 特徴では全く回収できない**(nested で λ=0 が最適=gate は OOS で害のみ)。
- exp041(sel⊕uk, −0.27 over-transfer)との差: あの梃子は「地質aware な多数井の穏やかな再加重」で diffuse。
  対して stack⊕U2Net の **最適混合比は井間でほぼ一定**で、井別 oracle 余地は予測不能な **per-well level offset**
  (irreducible, exp105/106/141 leak-free OOS R²~0.16)に支配される。consistency/PF 特徴は offset を当てられない。
- exp124(shallow joint gate)の thin-tail 罠を回避した正しい diffuse 設計でも、**そもそも回収可能な信号がゼロ**。
  → headline は **大域 w の凸ブレンド(7.977)のまま**。per-well 化の上積みは無い。

## ファイル
- `exp152_gated_blend.py` … 本体(oracle重み/十分統計/nested gate/diffuse_screen) / `.log` … 全出力
