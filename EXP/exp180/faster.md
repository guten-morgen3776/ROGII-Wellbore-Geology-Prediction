GPU化の考察をまとめます。まず現行コードの並列構造を整理すると、勘所が見えてきます。

## 並列構造の整理

- 並列にできる軸: seed(128)× 粒子(500)= **64,000 並列**。井戸間も独立。
- 逐次の軸: 時間ステップ n(3,800〜6,000)。これはPFの本質なので崩せない。
- 現行 numba 版は seed 並列のみ(Kaggle だと4コア)で、粒子ループは各コア内で逐次。GPU なら 64K 並列を丸ごと吸収できるので、理論的な並列度の伸びしろは2桁以上あります。

最大の落とし穴は「時間ステップごとにカーネルを起動する」設計です。1ステップあたりの演算量が小さい(64K粒子×数十FLOP)ため、CuPy 等で素朴にベクトル化すると n×十数回 のカーネル起動オーバーヘッドとデバイス同期が支配して、思ったほど速くなりません。

## 推奨設計:時間ループをカーネル内に持つ fused kernel(numba.cuda)

**1 seed = 1 block、1 粒子 = 1 thread** とし、`pos / rate / w` を shared memory に常駐させて、時間ループ全体を1回のカーネル起動で回します。ホストとのやり取りは最初の転送と最後の `preds / logliks` 回収だけ。

各コンポーネントの置き換え:

- **尤度計算・伝播**: 完全に粒子独立なのでそのまま各スレッドが担当。グリッド `gg` は global memory 置きで十分(ブロック内の全粒子が近傍セルを読むので read-only キャッシュがよく効く。サイズが小さければカーネル冒頭で shared にコピーしても可)。
- **重み正規化・ESS・加重平均**: shared memory 上のブロック内 reduction(log₂512 = 9パス)。
- **systematic resampling**: `cumsum` を Hillis–Steele の inclusive scan で作り、各スレッドが自分の u_j = u0 + j/N で二分探索して祖先を決め、ダブルバッファ(`pos2/rate2`)に書いてからスワップ。逐次探索→二分探索の置換は選ばれる祖先が同じなので数値挙動は変わりません(cumsum の加算順序差による境界の揺れ程度)。リサンプリング実行判定は ESS ベースでブロック一様なので warp divergence の心配もなし。
- **粒子数**: 500 → **512 に丸める**と scan / reduction の実装が素直になります(粒子が2.4%増えるだけで、精度には微増方向)。

## 精度を落とさないための論点(ここが本題)

**(1) 乱数**。GPU では `numba.cuda.random`(xoroshiro128+)のスレッド別サブストリームを使うことになり、CPU 版とビット一致はしなくなります。ただしこの手法は「128 seed の尤度重み付きアンサンブル」なので、乱数系列の差は seed 実現分散に吸収されます。numpy → numba 移行時に「CV は seed 実現分散内で同等」と検証したのと同じ枠組みで、train 可視井の CV 比較をすれば十分です。ビット一致にこだわるなら Philox 系 counter-based RNG を CPU/GPU 共通実装する道もありますが、通常は不要です。

**(2) fp32 か fp64 か**。Kaggle の GPU は T4(fp64 スループットが fp32 の 1/32)か P100(1/2)。P100 なら fp64 のままで十分速く、これが最も安全です。T4 で fp32 化する場合の注意点:

- `dd` の cap 600 → `exp(-300)` は fp32 でアンダーフローします。**cap を 120 程度に下げる**(exp(-60)≈1e-26 で fp32 表現可)。毎ステップ正規化しているので、外れ粒子の重みが 1e-300 か 1e-26 かは正規化後ほぼゼロで実質同じです。
- `log_lik` の累積は fp64 のまま(スカラー1個なのでコストはゼロ同然)。
- **`pos` の絶対値が問題**。TVT ≈ 11,747 のオーダーに対し1ステップの増分は 0.01 オーダーで、fp32 の相対精度 ~1e-7 だと絶対誤差 ~1e-3 が毎ステップ乗り、数千ステップの累積で無視できなくなる恐れがあります。対策は (a) `pos` を初期値 `base0 = last_tvt + last_Z` からの**偏差**で持ち、絶対値が必要な箇所だけ fp64 スカラーと足す、(b) `pos` だけ fp64 にする(shared 4KB 増で済む)、のどちらか。(b) が実装が楽で、乗算の重い部分(尤度)は fp32 のままなので速度影響は小さいです。

実務的な進め方としては、**まず全 fp64 で GPU 化して CPU 版と CV 一致を確認 → その後 fp32 混合精度に落として再度 CV 差を見る**、の2段階が安全です。

## カーネルのスケルトン

```python
import math
import numpy as np
from numba import cuda, float32
from numba.cuda.random import (create_xoroshiro128p_states,
                               xoroshiro128p_normal_float32,
                               xoroshiro128p_uniform_float32)

TPB = 512  # 粒子数 = スレッド数/ブロック

@cuda.jit(device=True)
def _interp1_dev(gg, v, vmin, step):
    n = gg.shape[0] - 1
    t = (v - vmin) / step
    i = int(t)
    if i < 0:  return gg[0]
    if i >= n: return gg[n]
    f = t - i
    return gg[i] * (1.0 - f) + gg[i + 1] * f

@cuda.jit(device=True)
def _block_sum(val, buf):
    j = cuda.threadIdx.x
    buf[j] = val
    cuda.syncthreads()
    k = TPB // 2
    while k > 0:
        if j < k:
            buf[j] += buf[j + k]
        cuda.syncthreads()
        k //= 2
    r = buf[0]
    cuda.syncthreads()
    return r          # 全スレッドが同じ合計を受け取る

@cuda.jit
def pf_ens_kernel(md_v, z_v, gr_v, gg, vmin, step,
                  gs, last_tvt, last_Z, last_MD, ir, lo, hi,
                  rng, preds, logliks):
    s = cuda.blockIdx.x            # seed
    j = cuda.threadIdx.x           # particle
    g = s * TPB + j                # RNG state index

    pos  = cuda.shared.array(TPB, dtype=float32)   # 精度が心配なら float64 に
    rate = cuda.shared.array(TPB, dtype=float32)
    w    = cuda.shared.array(TPB, dtype=float32)
    buf  = cuda.shared.array(TPB, dtype=float32)   # reduction / scan 兼用
    pos2 = cuda.shared.array(TPB, dtype=float32)
    rate2= cuda.shared.array(TPB, dtype=float32)
    u0sh = cuda.shared.array(1,   dtype=float32)

    pos[j]  = (last_tvt + last_Z) + 2.0 * xoroshiro128p_normal_float32(rng, g)
    rate[j] = ir + 0.01 * xoroshiro128p_normal_float32(rng, g)
    w[j] = 1.0 / TPB
    ll = 0.0                       # thread 0 のレジスタで fp64 累積
    prev = last_MD
    n = md_v.shape[0]
    cuda.syncthreads()

    for i in range(n):
        dm = md_v[i] - prev
        if dm < 1.0: dm = 1.0
        rate[j] = MOM * rate[j] + VN * xoroshiro128p_normal_float32(rng, g)
        p = pos[j] + rate[j] * dm + PN * xoroshiro128p_normal_float32(rng, g)
        tvt = p - z_v[i]
        if tvt < lo:   tvt = lo
        elif tvt > hi: tvt = hi
        pos[j] = tvt + z_v[i]
        eg = _interp1_dev(gg, tvt, vmin, step)
        d = (gr_v[i] - eg) / gs
        dd = d * d
        if dd > 120.0: dd = 120.0            # fp32 対応の cap
        w[j] *= math.exp(-0.5 * dd)

        ws = _block_sum(w[j], buf)
        if j == 0:
            ll += math.log(ws if ws > 1e-30 else 1e-30)
        w[j] = w[j] / ws if ws > 0.0 else 1.0 / TPB

        ess_inv = _block_sum(w[j] * w[j], buf)
        if 1.0 / ess_inv < RESAMP * TPB:
            # inclusive scan (Hillis–Steele)
            buf[j] = w[j]; cuda.syncthreads()
            dstep = 1
            while dstep < TPB:
                t = buf[j - dstep] if j >= dstep else 0.0
                cuda.syncthreads()
                buf[j] += t
                cuda.syncthreads()
                dstep *= 2
            if j == 0:
                u0sh[0] = xoroshiro128p_uniform_float32(rng, g) / TPB
            cuda.syncthreads()
            u = u0sh[0] + j / TPB
            lo_i, hi_i = 0, TPB - 1          # 二分探索
            while lo_i < hi_i:
                mid = (lo_i + hi_i) // 2
                if buf[mid] < u: lo_i = mid + 1
                else:            hi_i = mid
            pos2[j]  = pos[lo_i]  + RP * xoroshiro128p_normal_float32(rng, g)
            rate2[j] = rate[lo_i] + RR * xoroshiro128p_normal_float32(rng, g)
            cuda.syncthreads()
            pos[j] = pos2[j]; rate[j] = rate2[j]; w[j] = 1.0 / TPB
            cuda.syncthreads()

        m = _block_sum(w[j] * (pos[j] - z_v[i]), buf)
        if j == 0:
            preds[s, i] = m
        prev = md_v[i]

    if j == 0:
        logliks[s] = ll
```

ホスト側は `pf_ens_kernel[N_SEEDS, TPB](...)` を井戸ごとに1回呼び、`liks` の softmax 重み付けは今の CPU コードをそのまま流用できます。既存の設計思想に合わせて `cuda.is_available()` → njit → numpy の3段フォールバックにしておくと、提出の頑健性も保てます(JIT 暖機セルも同様に1井で計測)。

## 期待効果とさらなる伸びしろ

1ステップあたりの実仕事は shared memory 内で数µs オーダーに収まるため、n=6,000 の井戸で **数十〜数百ms/井戸** が目安です。現行の28〜30s/井戸に対して2桁の短縮が見込めます(初回の CUDA JIT コンパイル数秒は別途)。128 block × 512 thread は T4 でも SM を埋めきれないくらいなので、さらに次の手が「タダ」で打てます:

- **井戸×seed をまとめて1回起動**する(grid を全井戸分に拡張し、block ごとに `(offset, n)` を持たせる)。井戸数が多いほど占有率が上がります。
- 浮いた計算資源で **N_SEEDS を 128 → 512、粒子を 512 → 1024** に増やす。これは seed 実現分散そのものを縮めるので、「精度を落とさない」を超えて予測の安定性を上げる方向に使えます。速度目標を満たした上での最良の投資先だと思います。

検証は numba 移行時と同じ流儀で、train 可視井での CPU vs GPU の CV 比較(seed 分散内か)、`finite` チェック、リサンプリング発火頻度と log_lik 分布の突き合わせ、をやれば十分です。必要なら、この骨格を今のノート構成(フォールバック・暖機セル・提出セル込み)に組み込んだ完全版を書き起こします。