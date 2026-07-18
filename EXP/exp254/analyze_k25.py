#!/usr/bin/env python3
"""exp254: 「K=25 が最良」が正常な広い改善か、一部の井だけの favorable draw かを診断。

ユーザの問い: K=25(CV 7.5059)が K=259(7.6726)より −0.167 良いが、K=40→25 で −0.117 の不連続。
これは (a) 広く効く本物の剪定利得か、(b) 少数の井/テールだけで稼いだ楽観か。

手法(exp244 の bootstrap + exp247 の per-well 分解 と同型):
  1. per-well RMSE delta(K=25 − K=259 / K=25 − K=60)。改善/悪化の井数・分布・重テール。
  2. SSE 削減の集中度(上位 N 井が総削減の何%を占めるか)。
  3. ★well-bootstrap(2000 回)で pooled Δ の 95%CI と P(改善)。CI が 0 をまたげば「有意でない」。
  4. ★trim テスト: 最も改善した k 井を除いても Δ が残るか(残れば広い / 消えれば少数井依存)。
  5. level/swing 分解(K=25 の利得はどちらか)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]
Z = np.load(REPO / "EXP/exp254/results-10/exp254_oof.npz", allow_pickle=True)
well = Z["well"].astype(str); tgt = Z["target"].astype(np.float64)


def rmse(x): return float(np.sqrt(np.mean(x ** 2)))


def perwell(pred):
    """returns DataFrame: well, n, sse, level(signed), swing_sse."""
    d = pd.DataFrame({"w": well, "e": pred - tgt, "p": pred, "t": tgt})
    g = d.groupby("w", sort=False)
    n = g.size().to_numpy()
    sse = g["e"].apply(lambda s: float(np.sum(s ** 2))).to_numpy()
    lvl = (g["p"].mean() - g["t"].mean()).to_numpy()
    return g.size().index.to_numpy(), n, sse, lvl


def analyze(kA, kB):
    """kA(良い方) vs kB(基準)。"""
    pA = Z[f"oof_K{kA}"].astype(np.float64); pB = Z[f"oof_K{kB}"].astype(np.float64)
    wids, n, sseA, lvlA = perwell(pA)
    _, _, sseB, lvlB = perwell(pB)
    rA, rB = np.sqrt(sseA.sum() / n.sum()), np.sqrt(sseB.sum() / n.sum())
    dsse = sseA - sseB                       # <0 = K=kA が改善
    rmseA_w = np.sqrt(sseA / n); rmseB_w = np.sqrt(sseB / n)
    d_rmse_w = rmseA_w - rmseB_w
    imp = (d_rmse_w < 0).sum(); deg = (d_rmse_w > 0).sum()
    print(f"\n===== K={kA} vs K={kB}  (pooled {rB:.4f} -> {rA:.4f}, Δ={rA-rB:+.4f}) =====")
    print(f"[井別] 改善 {imp} ({imp/len(wids):.1%}) / 悪化 {deg} ({deg/len(wids):.1%}) / 中央Δ {np.median(d_rmse_w):+.4f}")

    # 集中度: SSE 削減(=−dsse の正の部分)の上位集中
    red = -dsse                              # >0 = 削減
    order = np.argsort(red)[::-1]            # 削減が大きい順
    tot_red = red[red > 0].sum(); tot_inc = -red[red < 0].sum()
    cum = np.cumsum(red[order])
    net = red.sum()
    for k in [5, 10, 20, 50]:
        print(f"  上位{k:3d}井の純削減占有 = {cum[k-1]/net:5.1%}  (総純削減 {net:.0f} = 削減{tot_red:.0f} − 悪化{tot_inc:.0f})")

    # bootstrap(well 単位、pooled Δ)
    rng = np.random.default_rng(0)
    B = 2000; N = len(wids); deltas = np.empty(B)
    idx = np.arange(N)
    for b in range(B):
        s = rng.choice(idx, N, replace=True)
        deltas[b] = np.sqrt(sseA[s].sum() / n[s].sum()) - np.sqrt(sseB[s].sum() / n[s].sum())
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"[well-bootstrap] pooled Δ={rA-rB:+.4f}  95%CI[{lo:+.4f}, {hi:+.4f}]  P(改善)={np.mean(deltas<0):.3f}  p95={hi:+.4f}")
    print(f"  {'→ CI が 0 をまたぐ = 有意でない' if hi>0 else '→ CI 全体<0 = 有意に改善(favorable-drawではない)'}")

    # trim: 最も改善した k 井を除いた pooled Δ
    print("  [trim] 最も改善した井を順に除いた pooled Δ:")
    for k in [0, 5, 10, 20, 50]:
        keep = order[k:]                     # 上位 k 改善井を除外
        rk = np.sqrt(sseA[keep].sum() / n[keep].sum()) - np.sqrt(sseB[keep].sum() / n[keep].sum())
        print(f"    top{k:3d}改善井を除外: Δ={rk:+.4f}  {'(利得ほぼ消滅=少数井依存)' if rk>-0.02 else ''}")

    # level/swing 分解(pooled)
    def lvsw(p):
        dd = pd.DataFrame({"w": well, "p": p, "t": tgt})
        m = dd.groupby("w", sort=False)[["p", "t"]].transform("mean")
        return rmse(m["p"].to_numpy() - m["t"].to_numpy()), rmse((dd.p - m.p).to_numpy() - (dd.t - m.t).to_numpy())
    lA, sA = lvsw(pA); lB, sB = lvsw(pB)
    print(f"[分解] level {lB:.3f}->{lA:.3f} ({lA-lB:+.3f}) / swing {sB:.3f}->{sA:.3f} ({sA-sB:+.3f})")
    return dict(wids=wids, n=n, d_rmse_w=d_rmse_w, red=red, order=order, deltas=deltas,
                rA=rA, rB=rB, lvlA=lvlA, lvlB=lvlB, kA=kA, kB=kB)


r_vs259 = analyze(25, 259)
r_vs60 = analyze(25, 60)
r_vs40 = analyze(25, 40)

# ---- 図 ----
fig, ax = plt.subplots(2, 2, figsize=(15, 10))
# (1) sweep 曲線 + level/swing
S = pd.read_csv(REPO / "EXP/exp254/results-10/exp254_sweep.csv").sort_values("K")
ax[0, 0].plot(S.K, S.rmse, "o-", label="RMSE")
ax[0, 0].plot(S.K, S.level, "s--", label="level", alpha=.7)
ax[0, 0].plot(S.K, S.swing, "^--", label="swing", alpha=.7)
ax[0, 0].axvline(25, color="crimson", ls=":", label="K=25(最良)")
ax[0, 0].invert_xaxis(); ax[0, 0].set_xlabel("top-K features"); ax[0, 0].set_ylabel("ft")
ax[0, 0].set_title("K sweep: K=25 の利得は level 主導・swing は逆に悪化"); ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=.3)
# (2) per-well ΔRMSE ヒスト(K25 vs K259)
d = r_vs259["d_rmse_w"]
ax[0, 1].hist(np.clip(d, -4, 4), bins=80, color="#4C72B0")
ax[0, 1].axvline(0, color="k"); ax[0, 1].axvline(d.mean(), color="crimson", ls="--", label=f"平均Δ {d.mean():+.3f}")
imp = (d < 0).mean()
ax[0, 1].set_title(f"井別 ΔRMSE (K25−K259)  改善{imp:.0%}/悪化{1-imp:.0%}"); ax[0, 1].set_xlabel("ΔRMSE (ft)"); ax[0, 1].legend()
# (3) 集中度カーブ
for r, c, lb in [(r_vs259, "#C44E52", "vs K259"), (r_vs60, "#55A868", "vs K60")]:
    red = r["red"]; order = r["order"]; net = red.sum()
    cum = np.cumsum(red[order]) / net
    ax[1, 0].plot(np.arange(1, 51), cum[:50], marker=".", color=c, label=lb)
ax[1, 0].axhline(1.0, color="gray", ls=":"); ax[1, 0].set_xlabel("上位 N 井(純削減が大きい順)")
ax[1, 0].set_ylabel("累積 純SSE削減 の占有率"); ax[1, 0].set_title("★集中度: 少数井が総削減を占めるか"); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)
# (4) bootstrap 分布
ax[1, 1].hist(r_vs259["deltas"], bins=60, color="#8172B3", alpha=.8, label="vs K259")
ax[1, 1].hist(r_vs40["deltas"], bins=60, color="#DD8452", alpha=.6, label="vs K40")
ax[1, 1].axvline(0, color="k")
ax[1, 1].set_title("well-bootstrap pooled Δ 分布(0 の左=改善)"); ax[1, 1].set_xlabel("pooled ΔRMSE (ft)"); ax[1, 1].legend()
plt.tight_layout()
out = REPO / "EXP/exp254/exp254_k25_diagnosis.png"
plt.savefig(out, dpi=110); print(f"\nsaved {out}")
