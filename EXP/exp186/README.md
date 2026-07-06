# exp186 — PF base の precision(f32/f64)× 尤度クリップ cap 掃引 CV

## 目的
[exp180](../exp180/)→[exp184](../exp184/) で観測した **numba↔GPU-f32 の pooled CV 差(+0.09ft: numba 10.72 → GPU f32 10.81)**
を **cap / precision / RNG** の3成分に分解する。この差は「速度最適化のたびに一貫して符号が揃う」ことから
乱数ではなく**系統的な近似**が主因と推定される(純RNGなら 773 と 52 で符号は揃わない)。exp185 提案を実装。

## 尤度クリップ(cap)とは
PF の尤度は `eg=型井GR[TVT]; d=(観測GR−eg)/gs; dd=d²; lk=exp(-0.5·dd)`(ガウス採点)。
**cap は dd の上限**=「予測GRを大外しした粒子への罰の上限」。`if dd>cap: dd=cap`。
- **数値**: f32 は `exp(-0.5·dd)` が **dd≳138 で 0 にアンダーフロー**(f32 最小 ~1.2e-38)→ 高 cap は無効。f64 は `exp(-300)=5e-131` 等まで表せる。
  → **f32=cap120 / f64=cap600 という差は、この表現範囲の差から来ている**(exp011/numba は f64・cap600)。
- **ロバスト性**: 1点の大外し(断層/ノイズ)で粒子を一撃全滅させない下限。cap値は発散井の粒子淘汰の厳しさを左右。

## 手法
- `build_cap_engine(prec, cap, rng_seed)`: base カーネル([exp180](../exp180/)/[exp184](../exp184/) の KERNEL/REF/PROP=0)を
  **cap を prec から独立の引数**にして焼き込む(per-well + batched)。**lk の 1e-30 フロアは付けない**=pf_cuda base に忠実。
- 掃引 `CONFIGS`(seed128/particle512/scale5 固定):
  - **f32**: cap ∈ {60, 120, 138}(120=現行 / 138=underflow 限界近傍。それ以上は無効)
  - **f64**: cap ∈ {60, 120, 300, 600, 1200}(600=exp011/numba)
- 効果分解:
  - **cap(f64内)** = (f64,600)−(f64,120): 同 prec/RNG で cap のみ
  - **precision** = (f64,120)−(f32,120): 同 cap で f32↔f64(演算精度 + RNG 種類)
  - **RNG 残差** = (f64,600) − numba 10.7248(f64・cap600・MT・grid): 演算/cap を揃えた後に残る RNG アルゴリズム差
- 安全網: 各 config で batched⇔per-well **gate**(median|Δ|>30ft で per-well fallback)。

## ★anchor(engine 健全性)
`(f32, cap=120)` は **exp181/184 base = 10.8123** を再現するはず。カーネルは exp180/184 base と同一構造で
cap120 では lk フロア非活性ゆえ数値一致。ドライバが自動で Δ を表示(|Δ|<0.05 で OK)。**これが最優先チェック**。

## T4 vs P100(桁数は変わらない・速度が変わる)
- **精度(桁数)は GPU 種別で不変**: IEEE-754 で f32≈7桁 / f64≈16桁。**CV 値は T4/P100 で同じ**。
- 変わるのは **f64 の速度**: P100(Pascal・HPC)は f64=f32 の 1/2、**T4(Turing・推論)は f64=f32 の 1/32**。
- → **本実験は f64 を測るので P100 推奨**(T4 でも動くが f64 条件が遅い。pos は両モードで常に f64 なので実効差は 32x 未満)。

## 検証(prep/engine はローカル完走、GPU CV は Kaggle で anchor 照合)
- 非GPU部(env/prep/engine定義/prep-all)= CUDASIM 完走(`test_nb186_prep.py`: PASS、20井 persist12.88、build_cap_engine 全 prec×cap で定義OK)。
- 全カーネル(f32/f64 × cap {120,138,600,1200})が per-well+batched で **arg/shape エラーなく実行**(CUDASIM、値は scramble=既知アーティファクト)。
- **★GPU 値はローカル CUDASIM で検証不可**(runtime-built kernel の per-object scramble=[exp180](../exp180/) と同種、実GPU無害)。
  → 検証は **Kaggle CV の anchor(f32/cap120=10.8123)照合**で行う。

## ファイル
- `pf_cap_gpu.py` … cap パラメータ化 base エンジン(`build_cap_engine`)。
- `build_capsweep_nb.py` → **`submission_exp186_capsweep_nb.ipynb`**(自己完結ノート)。
- `test_nb186_prep.py` … 非GPU部 CUDASIM 完走確認(PASS)。

## Kaggle 実行手順
1. アップ → **Accelerator = GPU P100 推奨**(T4 可)、コンペデータのみ attach、Run All。
2. cell5 で各 (prec,cap) の CV + gate + 効果分解、cell6 で `exp186_capsweep.png`。
3. **★判定**: まず anchor(f32/cap120)が ~10.81 かを確認(engine 健全)。その上で:
   - f64 の cap 120→600 が 10.72 方向へ動けば **shift は cap という制御可能な系統差**。
   - (f64,600) が numba 10.72 に近ければ残る RNG 残差は小=**大部分が制御可能**と結論。
4. **実行ログ(.log)を共有 → こちらで分解を読み解く**。
- 目安時間: f32 3本(速い)+ f64 5本(P100 で各~8-15分)= ~1〜1.5時間(P100)。T4 は f64 がさらに遅い。

## 結果(Kaggle, seed128/particle512, batched)

| prec | cap | CV | 備考 |
|---|---|---|---|
| f32 | 60 | **10.7504** | 同RNGで cap120 より −0.062 |
| f32 | 120 | **10.8123** | ★anchor=exp181/184 と厳密一致(Δ=+0.00004)✅ |
| f32 | 138 | **10.8119** | cap120 と同一(飽和) |
| f64 | 60 | **10.7440** | 同RNGで cap120 より −0.062 |
| f64 | 120 | **10.8062** | precision 比較(vs f32=−0.0061) |
| f64 | 300 | **10.8060** | ↓ |
| f64 | 600 | **10.8060** | exp011/numba と同 cap。numba 10.7248 と +0.081 |
| f64 | 1200 | **10.8060** | cap120 と同一(完全飽和) |

### 効果分解(すべて同一 RNG stream での clean A/B)
| 成分 | 差 | 結論 |
|---|---|---|
| **cap(operating range 120→1200)** | **−0.0002**(≒0) | cap≥120 は完全に無効=既に実質「クリップ無し」 |
| **cap(120→60、より厳しく)** | **−0.062**(f32/f64 とも同一) | ★唯一の系統的 cap 効果=**厳しい cap がわずかに改善**(私の予想と逆向き) |
| **precision(f32→f64 @cap120)** | **−0.0061** | 無視できる=**f32 高速化は実質フリー**(pos は両モード f64 で保護済) |
| **RNG 残差(GPU f64/cap600 − numba)** | **+0.0812** | ★**+0.09 のほぼ全部がこれ**(cap/precision で cap600/f64/grid を揃えた後の残差=xoroshiro vs MT) |

### ★判定 = 私の「cap 主因」仮説は反証。shift = RNG 実現で制御不能
- **anchor 厳密一致**(f32/cap120=10.8123)→ engine 健全・分解は信頼可。
- **numba↔GPU の +0.09ft は cap でも precision でもなく、ほぼ全て RNG stream(xoroshiro vs MT)の実現差**(cap600/f64/grid を揃えた matched 比較で +0.081)。
  = [exp181](../exp181/)/[exp183](../exp183/) の **±0.2〜0.35 重テール draw ノイズと同じもの**で、**制御可能な系統ノブは存在しない**。
- **cap は operating range(120以上)で完全に無効**(f64 で 120=300=600=1200=10.806)。exp が dd>120 で既に無視できる小ささゆえ、上限を上げても何も変わらない。
- **唯一の系統的 cap 効果は cap=60(厳しく)で −0.06**(f32/f64 とも同一RNGで一致=本物)。ただし小さく、PF内部ノブゆえ [exp184] 同様 **thin-tail(LB 非転移)公算大**。
- **precision f32↔f64 は −0.006 のみ**=**f32 の速度選択(exp180)は正しかった**(精度低下は実質ゼロ、pos が f64 で守られているため)。

**位置づけ**: ユーザの「乱数の shift を制御できるか」への決定的回答=**否**。速度最適化で乗った +0.09 は cap/precision の
系統差ではなく RNG 実現(=honest CV の誤差棒 ±0.2)。numba の 10.72 を「正しい」として選ぶのは train draw への過学習
([exp181]/[thin-tail] と整合)。tail-variance を LB 転移込みで減らせるのは依然 rescue([exp168]/[exp169])のみ。
副産物: **cap≥120 は無効・cap=60 で −0.06(thin-tail 公算)・f32 高速化は実質フリー**。
