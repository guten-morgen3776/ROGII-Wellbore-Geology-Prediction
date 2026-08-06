# UPF structural cloud リーク監査 — 「cached 版はリークか?」の決着

> 対象: [yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/)
> の nested UPF10。
> 動機: [exp289](README.md) でチームメイト報告「17次元 path を ModelB に足すと CV・LB とも改善」を
> 検証するにあたり、その 17列に含まれる UPF が **cached 版か strict 版か**でスコアの意味が変わるため。
> 監査日: 2026-07-31

---

## 0. 結論(先に書く)

| 問い | 答え |
|---|---|
| cached UPF は**ターゲットリーク**か? | ❌ **違う**。コードに自井除外があり、実測でも cached と strict の情報量は同じ |
| 私(Claude)が前回「自井が最近傍になるから答えを引ける」と書いたのは | ❌ **誤り**。`_struct_local_plane_s` が `cloud_well != self_well` で自井を弾いている(§2) |
| では 07-29 handoff の「全 3,783,989行が変化 / 最大差 38.5ft」は何か | **リークの大きさではなく PF のカオス性**。KQ=60 の近傍は中央値 **5本**の井しか占めていないので、donor が1本入れ替わると平面フィットが飛ぶ(§4) |
| cached 版に残る本当の問題は | **nested 衛生**(train 行が val fold の面に依存)と **fold map の不整合**(07-09 の旧分割のキャッシュを geo5 に流用)。どちらも「間接的で小さい」(§5) |
| strict と deployment の関係 | ★**strict は test より厳しい**。test 井は 773 train 井すべてを donor にできるので、**cached の方が deploy 条件に近い**(§5-3) |
| exp289 の方針は変わるか | **変わる**。「cached ならリークだから CV 改善は虚報」という事前登録 P7 は**取り下げる**(§7) |

★**訂正**: 前ターンで私は「struct cloud は val 井の EGFDL 面を (X,Y) 引きできる辞書であり、
held fold を除外しない cloud は PF に答えを直接引かせる」と書いた。**これは誤り**である。
コードは query の時点で自井を除外しており、その除外は cached 版にも入っている。
以下、何が事実で何がそうでなかったかを順に示す。

![リーク監査](exp289_struct_cloud_leak_audit.png)

---

## 1. 疑った根拠(ここまでは全部「事実」)

### 1-1. cloud の材料は train にしか無い列

`_init_struct_cloud`(および strict 版の `build_strict_cloud`)が読むのはこれだけ:

```python
frame = pd.read_csv(DATA/"train"/f"{wid}__horizontal_well.csv",
                    usecols=["X", "Y", *FORMATION_COLS])
# FORMATION_COLS = ["ANCC","ASTNU","ASTNL","EGFDU","EGFDL","BUDA"]
```

我々の [input/](../../input/) で列を実測すると、**この6列は train にしか存在しない**:

```
train/*__horizontal_well.csv : MD X Y Z ANCC ASTNU ASTNL EGFDU EGFDL BUDA TVT GR TVT_input
test /*__horizontal_well.csv : MD X Y Z                                    GR TVT_input
```

### 1-2. `EGFDL` は target そのもの(773井で再検算)

[[exp116-tvt-egfdl-z-identity]] の恒等式 `TVT = EGFDL − Z + C` を **train 772井**(有効行100以上)で検算:

```
TVT − (EGFDL − Z) の残差 sd :  max 0.008849 / mean 0.006571 / p99 0.007508  (ft)
C の異なる値の数            :  87            (773 ではない = 井ごとでなくフィールド共通のデータム)
```

→ 残差は **0.01ft 量子化ノイズそのもの**([[data-xyz-quantized-001ft-derivatives-are-noise]])。
**EGFDL 面を知ることは TVT を知ることと等価**。C が 87種しか無いのは
[[exp112-typewell-group-is-compact-field]] の「共通底データム」と整合する。

### 1-3. cached→strict で数値が大きく動いた(向こうの実測)

[HANDOFF_20260729](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/results/HANDOFF_20260729_CV610_STRICT_GEO5_REBUILD.md):

```
all 3,783,989 rows changed in at least one dimension
10-feature RMS difference:       2.0095
mode_range RMS difference:       3.8050 ft
top2_gap  RMS difference:        3.7831 ft
maximum absolute difference:    38.5069
```

**1-1 + 1-2 + 1-3 を並べると「cloud は答えの辞書で、除外しないとリークする」と読めてしまう。
私はそう読んだ。だがこれは §2 で崩れる。**

---

## 2. ★コードを読んだ結果 — 自井除外は最初から入っている

cloud を引く関数は
[pf_torch_motion_prior_exact.py:785-808](../../yiyu_/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/upf_fg2_deploy/pf_torch_motion_prior_exact.py)
のこれ1本だけ:

```python
def _struct_local_plane_s(xy, self_well, form="ANCC"):
    ...
    k = min(KQ + SUBW + 5, len(cloud_s))          # KQ=60, SUBW=60 → k=125
    _, j = tree.query(xy, k=k)
    for i, ji0 in enumerate(j):
        ji = ji0[(cloud_well[ji0] != self_well) & np.isfinite(cloud_s[ji0])][:KQ]
        #        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ ★自井の点をすべて弾く
        ...
        coef, *_ = np.linalg.lstsq(mat, cloud_s[ji], rcond=None)   # 近傍60点に平面
```

呼び出し側は2箇所だけで、**どちらも `w.well_id` を `self_well` に渡している**:

```
901:  s   = _struct_local_plane_s(xy, w.well_id, form=form)   # _struct_rates
1297: s_q = _interp_finite(_struct_local_plane_s(xy, w.well_id, form=form))  # _struct_surface_path
```

→ **自井の面が cloud 経由で自井の予測に入る経路は存在しない**。
これは cached 版・strict 版・deploy 版すべてに共通する(同じ関数を通る)。
strict 版が追加したのは「自井の**fold 全体**を donor から外す」ことだけである。

---

## 3. ★実測 — cached と strict で「cloud が知っていること」は変わらない

[audit_struct_cloud.py](audit_struct_cloud.py) で、原実装と同じ手順
(SUBW=60 で点群を作り、KQ=60 近傍に最小二乗平面)を再現し、
**cloud から読み出せる TVT ドリフト**を3つの donor 集合で測った。

読み出し方(PS 点でアンカーするので未知の C は不要):

```
drift_hat(i) = [ s_hat(i) − s_hat(PS−1) ] − [ Z(i) − Z(PS−1) ]
drift_true(i) = TVT(i) − TVT(PS−1)
```

**評価 120井 / cloud は 773井 / 評価ゾーン(PS以降)のみ**:

| donor 集合 | 意味 | ANCC 面 | EGFDL 面 |
|---|---|---:|---:|
| 自井を含む | **もし self 除外が無かったら** | **7.42** | **7.27** |
| 自井のみ除外 | **= cached / deploy** | 31.53 | 34.29 |
| 自fold全体を除外 | **= strict** | 31.74 | 31.58 |
| (参考)persistence | drift_hat = 0 | 15.39 | 15.39 |

読み取れること:

1. ★**自井除外は load-bearing**。自井を含めれば 7.42ft(persistence 15.39 の半分以下)まで落ちる。
   実際 **最近傍の点が自井のものである割合は 99.2%**。
   → 「もし self 除外が無ければリークだった」という私の直感自体は正しかったが、
   **除外は最初から入っている**。
2. ★★**cached と strict の差は無い**。ANCC で **−0.21ft**、EGFDL では **+2.71ft**(cached の方が**悪い**)。
   符号すら安定せず、persistence 15.39 に対して 1.3〜17.6% の範囲でばらつく = **系統的な優位が無い**。
   **cached が strict より「答えに近い」という事実は観測されない**。
3. 自井を抜くと **どちらも persistence(15.39)より倍以上悪い(31〜34ft)**。
   つまり他井の面から平面補間で読める TVT ドリフトは、単体では横引きにすら負ける。
   [[exp106-geology-surface-estimation-error]]「面推定誤差6-8ft」とも整合する
   (あちらは面の絶対誤差、こちらは PS からの積算ドリフト誤差なので値は違う)。

⚠ 但し書き: PF は cloud を**そのまま答えとして使わず** `dS/dMD` の rate prior として使い、
GR 尤度と合わせて事後を作る。上表は「cloud 単体が持つレベル情報」の測定であって
PF の性能ではない。ただし **cached vs strict の比較は同一手順の対照**なので、
「どちらが答えに近いか」の結論はそのまま成立する。

---

## 4. では handoff の「最大差 38.5ft」は何だったのか

**PF のカオス性**である。監査で同時に測った近傍の素性:

```
上位 KQ=60 点を占める donor 井の数 : 中央値 5 本
```

`SUBW=60`(1井あたり60点)に対し `KQ=60` なので、**平面フィットの支持は実質 数本の井**しかない。
fold を1つ外すと donor 井の約20%が消え、**最近傍の井そのものが入れ替わることがある**
(実測: 最近傍 donor が自 fold の井である割合 **20.0%**)。
平面が変われば rate prior が変わり、PF の粒子軌道は発散的に分岐する
([[warp-training-is-chaotic-1e-7-grows-to-percent]] と同型の現象)。

→ **「全行が変化」「最大差 38.5ft」は、リークの大きさではなく感度の大きさ**。
数値が大きく動いたことは、動いた方向が正しいことの証拠にはならない。

---

## 5. それでも cached 版に残る論点(3つ、いずれも小さい)

### 5-1. nested 衛生 — train 行が val fold の面に依存する

outer fold k の**学習行**の UPF は、cached では fold k の井の面を donor に含む。
LightGBM はその行で学習するので、間接的に val fold の情報に触れる。
**標準の nested プロトコル上は違反**で、yiyu の strict script の docstring もこの理由を挙げている:

> so downstream training features cannot carry information derived from
> outer-validation formation surfaces.

ただし §3 のとおり **val 行側の情報量は cached でも strict でも変わらない**ので、
この経路が CV を押し上げる余地は小さい。

### 5-2. fold map の不整合

cached の出所は `cv/artifacts/public_train19_lgb5fold_20260709/upf_level_cached_gap6_features.parquet`
= **geo5 ではなく 07-09 の旧 lgb5fold 由来**。
仮にその時点で何らかの fold 除外がされていたとしても、**geo5 とは別の分割**なので
除外の意味が geo5 上では保たれない。これは衛生上の瑕疵だが、§3 より実害は小さい。

### 5-3. ★strict は deployment より厳しい(見落とされがちな向き)

| 場面 | その井が使える donor |
|---|---|
| **test 推論** | **773 train 井すべて**(test 井の面は存在しないので自井は元々入らない) |
| CV / cached | 772 井(自井のみ除外) → ★**deploy とほぼ同条件** |
| CV / strict | 約 618 井(自 fold ~155井を除外) → ★**deploy より donor が2割少ない** |

さらに geo5 の group は **typewell GR-hash(~752 group)** なので、
**同じ typewell を共有する近接井は同じ fold に入る**。
strict はその近接井を donor から外すが、**test 井にとって近接 train 井は使える**。
→ **strict CV は保守側に振れており、cached CV の方が test の条件に近い**。

つまり「cached = 甘い / strict = 正しい」という単純な図式ではない。
**cached = deploy 忠実だが nested 衛生違反 / strict = 衛生は完全だが deploy より悲観的**である。

---

## 6. 我々の判断

1. ★**cached UPF を「リーク」として却下しない**。前ターンの判断を撤回する。
2. ただし **我々が自前で作る場合は own-fold-out(自 fold 除外)以上で作る**。
   理由はリークではなく、**チームの標準プロトコル(geo5 nested)に揃えて
   他アームと比較可能にするため**。§3 より、その選択でスコアが不利になることは無い。
3. **`upf_level_vs_full249_base`(10列目)は別問題**。これは**学習済みモデルの予測**を使うので
   本物の nested が必要であり、yiyu も outer5×inner4 で作っている。ここは cached ではない。
4. **334 の看板 7.071852 は「strict でない」とは言えるが「リークで水増しされている」とは言えない**。
   §3 の測定は「strict にしても情報量は落ちない」を示しており、
   実際 D チェーンは strict 化しても **6.093588 → 6.101265(+0.0077)** しか悪化していない。
   この **+0.008 という小ささこそが、リークが無かったことの独立の傍証**である。

---

## 7. exp289 の事前登録の修正

- ❌ **取り下げ**: 旧 P7「チームメイトの UPF が cached 由来なら CV 改善はリークで説明できる」。
  → §3 で否定された。**cached でも strict でも CV への効き方は変わらないと予測する**。
- ✅ **差し替え P7′**: **cached / strict のどちらで作っても、UPF10 の ModelB への寄与は
  同じ符号・同じオーダーになる**。両方作れる場合は差が |Δ| < 0.02 に収まる。
  根拠: §3(情報量が同じ)+ D チェーンの strict 化コスト +0.0077。
- ✅ **維持**: [§9 確認事項 #4](README.md) は残す。ただし目的が変わり、
  「リークかどうかの判定」ではなく **「我々が同じものを再現するために、
  どちらのディレクトリの sidecar かを知りたい」**という実務的な問いになる。

---

## 8. 再現手順

```bash
# 1. 恒等式 TVT = EGFDL − Z + C を 772井で検算
python3 - <<'PY'
import pandas as pd, numpy as np, glob
sd=[]
for f in sorted(glob.glob('input/train/*__horizontal_well.csv')):
    d=pd.read_csv(f, usecols=['Z','TVT','EGFDL'])
    m=np.isfinite(d.TVT)&np.isfinite(d.EGFDL)&np.isfinite(d.Z)
    if m.sum()>=100: sd.append((d.TVT-(d.EGFDL-d.Z))[m].std())
print(len(sd), max(sd))     # → 772  0.008849
PY

# 2. cloud の情報量を3 regime で測る(約8分)
python3 EXP/exp289/audit_struct_cloud.py --wells 120
python3 EXP/exp289/plot_leak_audit.py
```

出力: [artifacts/struct_cloud_audit.json](artifacts/struct_cloud_audit.json) /
[artifacts/tvt_egfdl_identity.json](artifacts/tvt_egfdl_identity.json) /
[exp289_struct_cloud_leak_audit.png](exp289_struct_cloud_leak_audit.png)

## 9. 参照した実体

| 内容 | 場所 |
|---|---|
| cloud 生成(deploy) | `code/upf_fg2_deploy/pf_torch_motion_prior_exact.py:748-782` `_init_struct_cloud` |
| cloud 参照(★自井除外) | 同 `:785-808` `_struct_local_plane_s` |
| 定数 | 同 `:603-604` `SUBW = 60` / `KQ = 60` |
| cached ビルダ(334 が使ったもの) | `code/cv/build_nested_upf10_geo5.py`(106行, PF を回さない) |
| strict ビルダ | `code/cv/build_upf10_strict_geo5_20260729.py`(277行, outer ごとに PF 再実行) |
| 334 が消費した sidecar | `results/canonical_folds/fold_{k}_SUMMARY.json` の `upf_source` |
| cached→strict の差分実測 | `results/HANDOFF_20260729_CV610_STRICT_GEO5_REBUILD.md` |
