"""3つのFFT手法を「合成(答えあり)で検証→実GRに適用」で実演。
 1. 信号を長くする(N増)→ 埋もれた周期ピークが浮き上がる
 2. 平均化(複数区間のFFT平均)→ ノイズフロアが下がりピークが残る
 3. スペクトル全体形状→ ピークが無くても傾き(色)自体が情報
"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, japanize_matplotlib  # noqa
import _lib

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
GR_SLOPE = -1.5  # exp090で測ったGRのスペクトル傾き


def red_noise(n, slope=GR_SLOPE):
    """傾きslopeのべき乗則(赤色)雑音を生成(std=1)。"""
    f = np.fft.rfftfreq(n, 1.0)
    amp = np.zeros_like(f); amp[1:] = f[1:] ** (slope / 2.0)
    spec = amp * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f)))
    x = np.fft.irfft(spec, n=n)
    return x / (x.std() + 1e-12)


def periodogram(x):
    x = (x - x.mean()) * np.hanning(len(x))
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0)
    return f[1:], P[1:]


def plaw_residual(f, P):
    m = (f > 0.01) & (f < 0.45) & (P > 0)
    c = np.polyfit(np.log(f[m]), np.log(P[m]), 1)
    return P / np.exp(np.polyval(c, np.log(f))), c[0]


# 実GRの長い連続区間プール(>=2048ft)
from scipy import signal as _sg
POOL = []
for p in _lib.hz_files():
    g = _lib.load_hz(p)["GR"]
    for a, b in _lib.runs_of_valid(g, 2048):
        POOL.append(_sg.detrend(g[a:b]))
    if len(POOL) > 260:
        break
print(f"実GR長区間プール(>=2048ft): {len(POOL)}本")

TONE_WL = 16.0          # 埋め込む周期(波長16ft)
TONE_AMP = 0.18         # 振幅(N=128では埋もれる程度)
Ns = [128, 512, 2048]

# ============================================================
# Part 1: 信号を長くする → ピークが浮き上がる
# ============================================================
def prominence_at(wl, x):
    f, P = periodogram(x); r, _ = plaw_residual(f, P)
    k = np.argmin(np.abs(1 / f - wl))
    lo = max(0, k - 8); hi = min(len(r), k + 8)
    base = np.median(np.concatenate([r[max(0, k - 25):lo], r[hi:k + 25]]))
    return r[k] / (base + 1e-9)

det_tone, det_red, det_gr = [], [], []
for N in Ns:
    pt, pr, pg = [], [], []
    for _ in range(40):
        base = red_noise(N)
        tone = TONE_AMP * np.sqrt(2) * np.sin(2 * np.pi * np.arange(N) / TONE_WL)
        pt.append(prominence_at(TONE_WL, base + tone))
        pr.append(prominence_at(TONE_WL, red_noise(N)))
    for s in rng.choice(len(POOL), 40):
        seg = POOL[s]; st = rng.integers(0, len(seg) - N)
        pg.append(prominence_at(TONE_WL, seg[st:st + N]))
    det_tone.append(np.mean(pt)); det_red.append(np.mean(pr)); det_gr.append(np.mean(pg))
    print(f"[Part1] N={N:5d}  周期16ftの突出度: 周期波+雑音={np.mean(pt):5.1f}  純赤色雑音={np.mean(pr):4.1f}  実GR={np.mean(pg):4.1f}")

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for i, N in enumerate(Ns):
    a = ax.flat[i]
    base = red_noise(N)
    xt = base + TONE_AMP * np.sqrt(2) * np.sin(2 * np.pi * np.arange(N) / TONE_WL)
    seg = POOL[i]; xg = seg[:N]
    for x, lab, c in [(xt, "周期波(16ft)+赤色雑音", "C3"), (xg, "実GR", "C0")]:
        f, P = periodogram(x); r, _ = plaw_residual(f, P)
        a.plot(1 / f, r, lw=1.0, color=c, label=lab, alpha=0.85)
    a.axvline(TONE_WL, ls=":", c="k", lw=1)
    a.set_xlim(4, 50); a.set_ylim(0, max(6, np.mean(det_tone)))
    a.set_xlabel("波長 [ft]"); a.set_ylabel("べき除去後の突出度")
    a.set_title(f"N={N}ft  (信号が長いほど16ftピークが鋭く高く)")
    a.legend(fontsize=8); a.grid(alpha=0.3)
a4 = ax.flat[3]
a4.plot(Ns, det_tone, "o-", color="C3", label="周期波+雑音(=本物の周期)")
a4.plot(Ns, det_red, "s-", color="gray", label="純赤色雑音(周期なし)")
a4.plot(Ns, det_gr, "^-", color="C0", label="実GR")
a4.set_xscale("log"); a4.set_xlabel("信号長 N [ft]"); a4.set_ylabel("16ftの突出度(検出しやすさ)")
a4.set_title("長くするほど『本物の周期』だけ伸びる\n実GRは伸びない=周期なし")
a4.legend(fontsize=8); a4.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "demo1_longer.png"), dpi=120)
print("saved demo1_longer.png")

# ============================================================
# Part 2: 平均化 → ノイズフロアが下がる
# ============================================================
N = 512
def avg_spec(get_seg, K):
    rs = []
    f0 = None
    for _ in range(K):
        f, P = periodogram(get_seg()); rs.append(P); f0 = f
    return f0, np.mean(rs, axis=0)

def gr_seg():
    s = POOL[rng.integers(len(POOL))]; st = rng.integers(0, len(s) - N); return s[st:st + N]
def tone_seg():
    return red_noise(N) + TONE_AMP * np.sqrt(2) * np.sin(2 * np.pi * np.arange(N) / TONE_WL)

Ks = [1, 5, 20, 100, 400]
scatter_gr, surv_gr = [], []
for K in Ks:
    f, P = avg_spec(gr_seg, K); r, sl = plaw_residual(f, P)
    band = (1 / f > 4) & (1 / f < 40)
    scatter_gr.append(np.std(np.log(r[band])))          # フロアのばらつき(べき除去後=純粋な揺らぎ)
    surv_gr.append(np.max(r[band]))                      # 生き残るピーク
    print(f"[Part2] K={K:4d}  フロアのばらつき(log-std)={scatter_gr[-1]:.3f}  GR最大ピーク突出={surv_gr[-1]:.2f}")

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for K, c in [(1, "C7"), (400, "C0")]:
    f, P = avg_spec(gr_seg, K)
    ax[0, 0].loglog(f, P / P[5], lw=1.0, color=c, label=f"K={K}本平均", alpha=0.9)
ax[0, 0].set_xlabel("周波数 [cycles/ft]"); ax[0, 0].set_ylabel("パワー(規格化)")
ax[0, 0].set_title("実GR: 1本はギザギザ→平均でなめらか\n(周期なら残るが、GRは何も残らない)")
ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3, which="both")

for K, c in [(1, "C7"), (400, "C3")]:
    f, P = avg_spec(tone_seg, K); r, _ = plaw_residual(f, P)
    ax[0, 1].plot(1 / f, r, lw=1.0, color=c, label=f"K={K}本平均", alpha=0.9)
ax[0, 1].axvline(TONE_WL, ls=":", c="k"); ax[0, 1].set_xlim(4, 50)
ax[0, 1].set_xlabel("波長 [ft]"); ax[0, 1].set_ylabel("べき除去後の突出度")
ax[0, 1].set_title("合成(周期16ftあり): 平均化でフロアが下がり\n埋もれた周期が明確に")
ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=0.3)

ax[1, 0].loglog(Ks, scatter_gr, "o-", color="C0", label="実測(GRフロアのばらつき)")
ref = scatter_gr[0] * np.sqrt(Ks[0] / np.array(Ks))
ax[1, 0].loglog(Ks, ref, "k:", label="1/√K の理論")
ax[1, 0].set_xlabel("平均した本数 K"); ax[1, 0].set_ylabel("フロアのばらつき(log-std)")
ax[1, 0].set_title("平均本数を増やすとノイズフロアは1/√Kで減る")
ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3, which="both")

ax[1, 1].semilogx(Ks, surv_gr, "^-", color="C0")
ax[1, 1].axhline(1.0, ls=":", c="gray")
ax[1, 1].set_xlabel("平均した本数 K"); ax[1, 1].set_ylabel("GRで生き残る最大ピーク突出")
ax[1, 1].set_title("GRは平均するほどピークが消える→1へ\n=単発の山は偶然(信号でない)")
ax[1, 1].grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "demo2_averaging.png"), dpi=120)
print("saved demo2_averaging.png")

# ============================================================
# Part 3: スペクトル全体形状＝情報
# ============================================================
# 各wellの傾きと、それが何かの役に立つか(正直に検定)
slopes, meanGR, stdGR, wander = [], [], [], []
for p in _lib.hz_files():
    w = _lib.load_hz(p); g = w["GR"]
    runs = _lib.runs_of_valid(g, 512)
    if not runs: continue
    a, b = max(runs, key=lambda r: r[1] - r[0])
    f, P = periodogram(g[a:b]); _, sl = plaw_residual(f, P)
    slopes.append(sl); gg = g[~np.isnan(g)]
    meanGR.append(np.nanmean(gg)); stdGR.append(np.nanstd(gg))
    ez = w["eval_mask"] & ~np.isnan(w["TVT"])
    wander.append(np.nanstd(w["TVT"][ez]) if ez.sum() > 5 else np.nan)
slopes = np.array(slopes); meanGR = np.array(meanGR); stdGR = np.array(stdGR); wander = np.array(wander)
from scipy.stats import spearmanr
m = ~np.isnan(wander)
print(f"\n[Part3] well毎スペクトル傾き: 中央={np.median(slopes):.2f}  std={slopes.std():.2f}  範囲[{slopes.min():.2f},{slopes.max():.2f}]")
print(f"[Part3] 傾き vs 平均GR    : Spearman r={spearmanr(slopes,meanGR).statistic:+.3f}")
print(f"[Part3] 傾き vs GRのstd   : Spearman r={spearmanr(slopes,stdGR).statistic:+.3f}")
print(f"[Part3] 傾き vs eval-TVT wander : Spearman r={spearmanr(slopes[m],wander[m]).statistic:+.3f} (これが大きければ予測の役に立つ)")

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
N = 2048
for slope, lab, c in [(0.0, "白色雑音 (傾き0)", "C2"), (-1.0, "ピンク雑音 (-1)", "C1"),
                      (-2.0, "赤色/ブラウン (-2)", "C3")]:
    f, P = periodogram(red_noise(N, slope))
    ax[0, 0].loglog(f, P / np.median(P), lw=1.3, color=c, label=lab, alpha=0.8)
f, P = periodogram(POOL[0][:N])
ax[0, 0].loglog(f, P / np.median(P), lw=1.6, color="C0", label="実GR (≈ -1.5)")
ax[0, 0].set_xlabel("周波数 [cycles/ft]"); ax[0, 0].set_ylabel("パワー(規格化)")
ax[0, 0].set_title("ピークが無くても『傾き(色)』で信号の正体が分かる")
ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3, which="both")

ax[0, 1].hist(slopes, bins=40, color="C0", alpha=0.8)
ax[0, 1].axvline(np.median(slopes), ls="--", c="k", label=f"中央{np.median(slopes):.2f}")
ax[0, 1].set_xlabel("well毎のスペクトル傾き"); ax[0, 1].set_ylabel("井数")
ax[0, 1].set_title("傾きは井ごとに測れる安定した数値(=特徴量候補)")
ax[0, 1].legend(fontsize=8)

ax[1, 0].scatter(slopes, meanGR, s=8, alpha=0.4)
ax[1, 0].set_xlabel("スペクトル傾き"); ax[1, 0].set_ylabel("平均GR [API]")
ax[1, 0].set_title(f"傾き vs 平均GR  (Spearman {spearmanr(slopes,meanGR).statistic:+.2f})")
ax[1, 0].grid(alpha=0.3)

ax[1, 1].scatter(slopes[m], wander[m], s=8, alpha=0.4, color="C4")
ax[1, 1].set_xlabel("スペクトル傾き"); ax[1, 1].set_ylabel("eval-zone TVT wander [ft]")
ax[1, 1].set_title(f"傾き vs 予測残差wander (Spearman {spearmanr(slopes[m],wander[m]).statistic:+.2f})\n大きければ予測に有用")
ax[1, 1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "demo3_shape.png"), dpi=120)
print("saved demo3_shape.png")
