"""exp274 seed0 A/B 解析: exp207(拡張なし)vs exp274(GRNoise ns4 random)の pooled CV 差を
per-well ペアブートストラップで CI 付き判定 + 比較図。"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
E207 = HERE.parent / "exp207"


def load(npz):
    d = np.load(npz, allow_pickle=True)
    return dict(wid=list(d["wid"]), pred=d["pred"], true=d["true"], n=d["n"])


b_raw = load(E207 / "oof_raw.npz");  b_ema = load(E207 / "oof_ema.npz")
a_raw = load(HERE / "oof_raw_ns4_random_s0.npz"); a_ema = load(HERE / "oof_ema_ns4_random_s0.npz")

assert b_raw["wid"] == a_raw["wid"] == b_ema["wid"] == a_ema["wid"], "wid order mismatch"
wids = b_raw["wid"]; n = b_raw["n"]
# per-well SSE(pooled RMSE の分解単位)
cut = np.concatenate([[0], np.cumsum(n)])


def per_well_sse(o):
    se = (o["pred"] - o["true"]) ** 2
    return np.array([se[cut[i]:cut[i + 1]].sum() for i in range(len(n))])


sse = dict(b_raw=per_well_sse(b_raw), a_raw=per_well_sse(a_raw),
           b_ema=per_well_sse(b_ema), a_ema=per_well_sse(a_ema))
N = n.astype(np.float64)
Ntot = N.sum()


def pooled(sse_w):
    return np.sqrt(sse_w.sum() / Ntot)


print("=== pooled standalone OOF(検算: 印字値と一致するはず)===")
for k in ["b_raw", "a_raw", "b_ema", "a_ema"]:
    print(f"  {k}: {pooled(sse[k]):.4f}")
print(f"  flat check(exp207 base): {pooled(per_well_sse(b_raw)):.4f} (pred) / true同一")

# ペアブートストラップ: 井を復元抽出し pooled RMSE 差 Δ = a − b
rng = np.random.default_rng(0)
B = 5000
idx = np.arange(len(N))


def boot_delta(a_sse, b_sse):
    ds = np.empty(B)
    for j in range(B):
        s = rng.integers(0, len(N), len(N))
        wn = N[s].sum()
        ds[j] = np.sqrt(a_sse[s].sum() / wn) - np.sqrt(b_sse[s].sum() / wn)
    return ds


d_raw = boot_delta(sse["a_raw"], sse["b_raw"])
d_ema = boot_delta(sse["a_ema"], sse["b_ema"])
obs_raw = pooled(sse["a_raw"]) - pooled(sse["b_raw"])
obs_ema = pooled(sse["a_ema"]) - pooled(sse["b_ema"])


def summ(name, obs, d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_better = float(np.mean(d < 0))
    print(f"  {name}: Δ={obs:+.4f}ft  95%CI[{lo:+.4f},{hi:+.4f}]  P(exp274<exp207)={p_better:.3f}")
    return dict(obs=float(obs), lo=float(lo), hi=float(hi), p_better=p_better)


print(f"\n=== ペアブートストラップ(B={B}, well-resample)Δ=exp274−exp207(負=改善)===")
res = dict(raw=summ("raw standalone", obs_raw, d_raw),
          ema=summ("ema standalone", obs_ema, d_ema))

# per-fold(best-val, 参考)
b207 = json.load(open(E207 / "res_ema.json"))["info"]
a274 = json.load(open(HERE / "res_ns4_random_s0.json"))["info"]
folds = [str(f) for f in range(5)]
print("\n=== per-fold best-val(参考: pooled ではない)===")
d_ema_fold = []; d_raw_fold = []
for f in folds:
    de = a274[f]["best_ema"] - b207[f]["best_ema"]
    dr = a274[f]["best_raw"] - b207[f]["best_raw"]
    d_ema_fold.append(de); d_raw_fold.append(dr)
    print(f"  fold{f}: ΔEMA={de:+.3f} ΔRAW={dr:+.3f} (flat={b207[f]['flat']:.1f})")

# ── 図 ──
fig, ax = plt.subplots(1, 3, figsize=(16, 5))

# (1) per-fold Δ(best-val)
a = ax[0]; x = np.arange(5); w = 0.38
a.bar(x - w/2, d_ema_fold, w, label="ΔEMA", color="#e377c2")
a.bar(x + w/2, d_raw_fold, w, label="ΔRAW", color="#7f7f7f")
a.axhline(0, color="k", lw=0.8)
a.set_xticks(x); a.set_xticklabels([f"fold{i}\n(flat{b207[str(i)]['flat']:.0f})" for i in range(5)], fontsize=8)
a.set_ylabel("Δ best-val (ft) = exp274 − exp207"); a.set_title("① per-fold(負=GRNoiseで改善)\n難fold1,3改善・良fold0,4悪化の混在")
a.legend(); a.grid(alpha=0.3, axis="y")

# (2) pooled bootstrap Δ 分布
a = ax[1]
a.hist(d_raw, bins=60, alpha=0.6, color="#7f7f7f", label=f"raw Δ (obs {obs_raw:+.3f})")
a.hist(d_ema, bins=60, alpha=0.6, color="#e377c2", label=f"ema Δ (obs {obs_ema:+.3f})")
a.axvline(0, color="k", lw=1.0)
a.axvline(obs_raw, color="#7f7f7f", ls="--"); a.axvline(obs_ema, color="#e377c2", ls="--")
a.set_xlabel("pooled RMSE Δ (ft)"); a.set_title(f"② ペアブートストラップ(B={B})\n0を跨ぐ=有意差なし(wash)")
a.legend(fontsize=9); a.grid(alpha=0.3)

# (3) standalone / blend Δ サマリ
a = ax[2]; a.axis("off")
raw207, ema207 = 11.3089, 11.4567
txt = (
    "seed0 A/B サマリ(GRNoise ns4 random vs 拡張なし)\n"
    "───────────────────────────\n"
    f"standalone raw : {pooled(sse['a_raw']):.4f}  vs  {raw207:.4f}\n"
    f"   Δ={res['raw']['obs']:+.3f} CI[{res['raw']['lo']:+.2f},{res['raw']['hi']:+.2f}] "
    f"P<0={res['raw']['p_better']:.2f}\n"
    f"standalone ema : {pooled(sse['a_ema']):.4f}  vs  {ema207:.4f}\n"
    f"   Δ={res['ema']['obs']:+.3f} CI[{res['ema']['lo']:+.2f},{res['ema']['hi']:+.2f}] "
    f"P<0={res['ema']['p_better']:.2f}\n"
    "───────────────────────────\n"
    "PF×arm blend Δ(材料アーム価値)\n"
    f"   raw : −1.581 vs −1.60(exp207)  ≈同\n"
    f"   ema : −1.501 vs −1.45(exp207)  ≈同\n"
    "PF corr  raw 0.387 / ema 0.389(exp207 0.378/0.402)\n"
    "───────────────────────────\n"
    "★判定(seed0単発): standalone は wash\n"
    "(Δ≈−0.02, CIが0を跨ぐ)。難fold底上げ⇔\n"
    "良fold悪化で相殺。CNN-SDF の −2.3ft は\n"
    "WARP に転移せず。blend価値も不変。\n"
    "※確定は multi-seed(sd≈1.57)必要=未実施"
)
a.text(0.0, 1.0, txt, fontsize=10.5, va="top")

fig.suptitle("exp274 seed0 — GRNoise 転移拡張 の WARP 移植 A/B(exp207 基準)", fontsize=13)
fig.tight_layout()
out = HERE / "ab_seed0.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"\nsaved -> {out}")
json.dump(dict(pooled=dict(a_raw=pooled(sse["a_raw"]), a_ema=pooled(sse["a_ema"]),
                           b_raw=raw207, b_ema=ema207),
               bootstrap=res, per_fold=dict(dEMA=d_ema_fold, dRAW=d_raw_fold)),
          open(HERE / "ab_seed0_summary.json", "w"), indent=2)
