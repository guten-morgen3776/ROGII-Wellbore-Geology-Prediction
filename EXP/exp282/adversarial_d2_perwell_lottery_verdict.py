"""exp282 adversarial check of the [major] (d2) claim:
"best cell (cell28_011100) の勝ちは 3井。top-3 を除くと優位が消滅・top-5 で符号反転。
 773井中 390井 (50.5%) でしか勝っていない (binom p=0.83) = 井の抽選を選んでいる"

Verdict: every number reproduces EXACTLY, but the statistic has zero discriminating
power (it is monotone by construction, and a pure seed lottery with ZERO column change
plus a demonstrably REAL global recalibration both collapse the same way or faster),
and the conclusion it reaches is exp282's own conclusion #3. -> refuted.

Produces adversarial_d2_perwell_lottery_verdict.png
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq

for cand in ["/Users/aokitenju/Library/Fonts/ipaexg.ttf", "/Library/Fonts/ipaexg.ttf",
             "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
    try:
        font_manager.fontManager.addfont(cand)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
    except Exception:
        continue

EXP = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp282"
MB = f"{EXP}/artifacts/modelb"
XY = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp242/artifacts/full/Xy.parquet"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#9b59b6"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"

tw = pd.read_parquet(XY, columns=["well", "target"])
y = tw.target.to_numpy(np.float64)
wcode, wuniq = pd.factorize(tw.well.to_numpy())
nw, n = len(wuniq), len(y)
cnt = np.bincount(wcode, minlength=nw).astype(float)
cells = list(pd.read_csv(f"{EXP}/results_full.csv", dtype={"mask": str}).query("~is_repeat").cell)
names = cells + ["cell00_000000_seed43", "cell00_000000_seed44"]
P = {c: np.load(f"{MB}/{c}/oof.npy").astype(np.float64)
     for c in ["cell00_000000", "cell28_011100", "cell63_111111",
               "cell00_000000_seed43", "cell00_000000_seed44"]}
sse = lambda p: np.bincount(wcode, weights=(p - y) ** 2, minlength=nw)
rm = lambda s: float(np.sqrt(s.sum() / n))


def curve(sA, sB, K=12):
    d = sB - sA; o = np.argsort(d); out = []
    for k in range(K):
        m = np.ones(nw, bool); m[o[:k]] = False; nn = cnt[m].sum()
        out.append(np.sqrt(sB[m].sum() / nn) - np.sqrt(sA[m].sum() / nn))
    return np.array(out), d, o


s0 = sse(P["cell00_000000"])
c28, d28, o28 = curve(s0, sse(P["cell28_011100"]))
# --- pure seed lottery: ZERO column change ---
s43, s44 = sse(P["cell00_000000_seed43"]), sse(P["cell00_000000_seed44"])
c4344, d4344, _ = curve(s43, s44)
c4342, d4342, _ = curve(s43, s0)
# --- a demonstrably REAL, global, non-lottery lever of the same size ---
p0 = P["cell00_000000"]; mu = p0.mean()
cc = brentq(lambda c: rm(sse(mu + c * (p0 - mu))) - rm(s0) + 0.008, 1.0, 1.0256, xtol=1e-12)
creal, dreal, _ = curve(s0, sse(mu + cc * (p0 - mu)))

fig = plt.figure(figsize=(15.2, 10.2)); fig.patch.set_facecolor("white")
gs = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.34,
                      left=0.095, right=0.98, top=0.775, bottom=0.075)

# (1) the leave-out-top-k curves
ax = fig.add_subplot(gs[0, :2])
for cv, lab, col, ls in [(c28, "cell28_011100 (139列中72列drop)  Δ=-0.0222", S2, "-"),
                         (creal, "★REAL: 大域de-shrink c=%.4f  Δ=-0.0080" % cc, S1, "-"),
                         (c4342, "seed43→seed42 (★列変更ゼロ)  Δ=-0.0165", S3, "--"),
                         (c4344, "seed43→seed44 (★列変更ゼロ)  Δ=-0.0114", S4, "--")]:
    ax.plot(range(len(cv)), cv, ls, color=col, lw=2.4, marker="o", ms=4.5, label=lab)
ax.axhline(0, color=INK3, lw=1.0)
ax.axvspan(2.6, 3.4, color=S2, alpha=0.10)
ax.set_xlabel("除外した「最も勝った」井の数 k", color=INK2)
ax.set_ylabel("RMSE Δ (challenger − reference) [ft]", color=INK2)
ax.set_title("(1) leave-out-top-k は構成上 65/65 で単調増加 = 反証不能な統計\n"
             "列変更ゼロの seed 抽選も、本物の大域補正も、同じ k で崩壊する", color=INK, fontsize=12.5, loc="left")
ax.legend(fontsize=9.2, framealpha=0.95); ax.grid(alpha=0.22)

# (2) flip-k comparison
ax = fig.add_subplot(gs[0, 2])
labs = ["cell28\n(72列drop)", "REAL\nde-shrink", "seed43\n→42", "seed43\n→44", "seed42\n→44"]
fks = []
for cv in [c28, creal, c4342, c4344, curve(s0, s44)[0]]:
    k = np.argmax(cv >= 0) if (cv >= 0).any() else len(cv)
    fks.append(k)
bars = ax.bar(labs, fks, color=[S2, S1, S3, S4, S3], alpha=0.85)
for b, v in zip(bars, fks):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, str(v), ha="center", color=INK, fontsize=11, fontweight="bold")
ax.set_ylabel("符号反転までの除外井数 flip-k", color=INK2)
ax.set_title("(2) cell28 の flip-k=4 は\n★列変更ゼロの seed 対 (1-2) より大きい", color=INK, fontsize=12, loc="left")
ax.grid(alpha=0.22, axis="y"); ax.tick_params(labelsize=8.5)

# (3) well win-rate binomial
ax = fig.add_subplot(gs[1, 0])
SSE = np.load("/private/tmp/x") if False else None
wins, labs2, cols2 = [], [], []
for tag, sB, col in [("cell28", sse(P["cell28_011100"]), S2),
                     ("REAL de-shrink", sse(mu + cc * (p0 - mu)), S1),
                     ("seed43→42", s0, S3), ("seed44→42", s0, S3),
                     ("cell63 (272列)", sse(P["cell63_111111"]), INK3)]:
    if tag == "seed43→42":
        w = int(((s0 - s43) < 0).sum())
    elif tag == "seed44→42":
        w = int(((s0 - s44) < 0).sum())
    else:
        w = int(((sB - s0) < 0).sum())
    wins.append(w); labs2.append(tag); cols2.append(col)
ax.barh(labs2, wins, color=cols2, alpha=0.85)
ax.axvline(386.5, color=INK, lw=1.6, ls="--")
ax.text(386.5, -0.75, "コイントス 386.5", color=INK, fontsize=8.5, ha="center")
for i, w in enumerate(wins):
    ax.text(w + 3, i, "%d (p=%.2f)" % (w, stats.binomtest(w, nw, 0.5).pvalue), va="center", fontsize=8.6, color=INK2)
ax.set_xlim(300, 470); ax.set_xlabel("baseline に勝った井の数 / 773", color=INK2)
ax.set_title("(3) 井単位 sign test は Δ~0.01ft では無力\n本物の大域補正すら 403/773 (p=0.25)", color=INK, fontsize=12, loc="left")
ax.grid(alpha=0.22, axis="x"); ax.tick_params(labelsize=8.5)

# (4) both directions of the same selection
ax = fig.add_subplot(gs[1, 1])
def rev(sA, sB, K=6):
    d = sB - sA; o = np.argsort(-d); out = []
    for k in range(K):
        m = np.ones(nw, bool); m[o[:k]] = False; nn = cnt[m].sum()
        out.append(np.sqrt(sB[m].sum() / nn) - np.sqrt(sA[m].sum() / nn))
    return np.array(out)
ks = range(6)
ax.plot(ks, c28[:6], "-o", color=S2, lw=2.4, ms=5, label="勝った井を除外 (指摘の向き)")
ax.plot(ks, rev(s0, sse(P["cell28_011100"])), "-o", color=S1, lw=2.4, ms=5, label="負けた井を除外 (逆向き)")
ax.axhline(0, color=INK3, lw=1.0)
ax.fill_between(ks, c28[:6], rev(s0, sse(P["cell28_011100"])), color=INK3, alpha=0.10)
ax.set_xlabel("除外井数 k", color=INK2); ax.set_ylabel("cell28 の Δ [ft]", color=INK2)
ax.set_title("(4) 同じ手続きを逆向きに回すと −0.044 まで伸びる\n= Aの誤差で選んだ集合で測っている(非独立軸)", color=INK, fontsize=12, loc="left")
ax.legend(fontsize=9); ax.grid(alpha=0.22)

# (5) the seed-centred null: what the claim does NOT touch
ax = fig.add_subplot(gs[1, 2])
seeds = [rm(s0), rm(s43), rm(s44)]
smean = np.mean(seeds)
ax.axhspan(min(seeds), max(seeds), color=S3, alpha=0.16)
ax.axhline(smean, color=S3, lw=2.0, ls="--")
ax.text(2.55, smean + 0.0012, "同一411列 seed抽選の平均 %.4f" % smean, color=S3, fontsize=8.6, ha="right")
for i, (lab, v, col) in enumerate([("cell00\n(411列,seed42)", seeds[0], INK),
                                   ("seed43", seeds[1], S3), ("seed44", seeds[2], S3),
                                   ("cell63\n(272列)", rm(sse(P["cell63_111111"])), S1),
                                   ("cell28\n(339列)", rm(sse(P["cell28_011100"])), S2)]):
    ax.scatter([i], [v], s=110, color=col, zorder=5)
    ax.text(i, v - 0.0035, "%.4f" % v, ha="center", fontsize=8.4, color=INK2)
ax.set_xticks(range(5)); ax.set_xticklabels(["cell00", "seed43", "seed44", "cell63", "cell28"], fontsize=8.6)
ax.set_ylabel("773井 honest CV RMSE [ft]", color=INK2)
ax.set_ylim(6.7455, 6.7955)
ax.set_title("(5) 139列drop の真のコスト = +0.0015 ft\nbaseline は3seedの最小値(有利側)", color=INK, fontsize=12, loc="left")
ax.grid(alpha=0.22, axis="y")

fig.suptitle("exp282 敵対的検証 — 指摘(d2)「best cell の勝ちは3井の抽選」: 事実は完全再現、しかし結論は覆らない (refuted)",
             fontsize=15.5, color=INK, y=0.975)
fig.text(0.045, 0.930,
         "① 数値は6桁まで完全一致 (−0.022232 / −0.000490@k3 / +0.010043@k5 / fb03ae90 が 39.2% / 390井 50.5% p=0.829 / worst5%=43.8%) — 全て CONFIRMED。\n"
         "② しかし leave-out-top-k は 65/65 比較で単調増加=構成上必ず崩壊し、★列変更ゼロの seed 対 (flip-k=1〜2) と★本物の大域 de-shrink (flip-k=2〜4) も同じく崩壊する。\n"
         "③ そして指摘の結論「列集合でなく井の抽選を選んでいる」は exp282 の結論③そのもの。exp282 は cell28 を採用していない。",
         fontsize=10.2, color=INK2, va="top")
fig.savefig(f"{EXP}/adversarial_d2_perwell_lottery_verdict.png", dpi=145, facecolor="white")
print("saved")
print("cell28 curve", np.round(c28[:6], 6))
print("real  curve", np.round(creal[:6], 6))
print("seed4342   ", np.round(c4342[:6], 6))
print("flip-k", fks, "wins", wins)
print("cell63 vs seed-mean %+0.6f" % (rm(sse(P["cell63_111111"])) - smean))
