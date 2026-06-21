"""
exp097 ステップトレース — 予測と正解が乖離し始める onset 前後を1ステップずつ追う。

各ステップで内部計算を分解記録:
  prop_mean : 運動モデルの提案(GR重み付け前)の平均TVT
  pred      : GR尤度で重み付け(+resample)後の平均TVT = 予測
  pull      : pred - prop_mean = GRが提案をどちらへ何ft引いたか
  resid     : (観測GR - 提案位置の期待GR)/gs = GRのズレ
  neff,RS   : 有効粒子数 / resample発生
出力: 数値表(標準出力)+ タイムライン&粒子フィルムストリップ図。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/step_trace.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp097"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa
from micro import setup, run, find_onset  # noqa
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP
OUT = ROOT / "EXP/exp097"


def traced_run(S, seed, N, win):
    """1seed逐次PF。提案/重み付け後/resampleを分解記録、winの全粒子cloudも保持。"""
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    n = len(md_v)
    rng = np.random.default_rng(seed)
    pos = (S["last_tvt"] + S["last_Z"]) + 2.0 * rng.standard_normal(N)
    rate = S["ir"] + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    rec = {k: np.empty(n) for k in ["prop_mean", "pred", "pull", "resid", "expGR", "neff", "p05", "p95", "rate_m"]}
    rec["RS"] = np.zeros(n, bool)
    clouds = {}
    prev = S["last_MD"]
    for i in range(n):
        dms = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dms + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        prop_mean = float(np.dot(w, tvt_p))                      # 提案(重み前は前stepのwだが近似で現w)
        eg_grid = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg_grid) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        w_before = w.copy()
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        ne = 1.0 / (w ** 2).sum()
        if ne < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N; rec["RS"][i] = True
        tvt_now = pos - z_v[i]
        pred = float(np.dot(w, tvt_now))
        rec["prop_mean"][i] = prop_mean
        rec["pred"][i] = pred
        rec["pull"][i] = pred - prop_mean
        rec["resid"][i] = float(np.dot(w_before, d))             # 重み平均のGR残差(σ単位)
        rec["expGR"][i] = float(np.interp(pred, tw_tvt, tw_gr))
        rec["neff"][i] = ne
        rec["p05"][i], rec["p95"][i] = np.percentile(tvt_now, [5, 95])
        rec["rate_m"][i] = float(np.mean(rate))
        if win[0] <= i <= win[1]:
            clouds[i] = (tvt_now.copy(), w.copy())
        prev = md_v[i]
    return rec, clouds


def trace_case(wid, seed_mode, tag, title):
    S = setup(wid); true = S["tvt_true"]; n = len(true); last = S["last_tvt"]
    gr = S["gr_v"]; md = S["md_v"]
    N = 500
    # 最悪seed選択(発散)も同一N=500で(realizationを onset/trace と一致させる)
    if seed_mode == "diverge":
        cand = []
        for s in range(12):
            rc, _ = traced_run(S, s, N, (0, 0))
            cand.append((float(np.abs(rc["pred"] - true)[int(0.8 * n):].mean()), s))
        seed = max(cand)[1]
    else:
        seed = 0
    rec, clouds = traced_run(S, seed, N, (0, n - 1))   # 同一runでonset決定+全cloud記録
    err0 = np.abs(rec["pred"] - true)
    sm = np.convolve(err0, np.ones(11) / 11, mode="same")
    below = np.where(sm < 2.5)[0]
    if len(below) and below[-1] < n - 60:
        t0 = int(below[-1] + 1)                  # 最後にtruthへ戻った直後=最終的乖離の起点
    else:
        c = np.where(sm > 4)[0]; t0 = int(c[0]) if len(c) else int(np.argmax(sm))
    base = float(np.median(err0[:max(int(0.1 * n), 20)]))
    tbl = (max(0, t0 - 22), min(n - 1, t0 + 22))
    win = (max(0, t0 - 40), min(n - 1, t0 + 220))   # 図用(緩やかなliftoffを見る)
    sl = lambda a, lo, hi: float(np.polyfit(md[lo:hi], a[lo:hi], 1)[0])
    dip_true = sl(true, tbl[0], tbl[1]); dip_pred = sl(rec["pred"], tbl[0], tbl[1])

    # ---- 数値表(onset前後)
    print(f"\n{'='*96}\n[{title}] wid={wid} seed={seed} n={n}  onset≈step{t0} (MD≈{md[t0]:.0f})  base_err={base:.1f}ft")
    print(f"  局所dip(TVT/MD, 窓内): 真={dip_true:+.4f}  pred(運動)={dip_pred:+.4f}  → predの傾きが真とズレた分が蓄積")
    print(f"{'step':>5} {'MD':>6} {'true':>8} {'obsGR':>6} {'expGR':>6} {'resid':>6} {'rate':>7} {'prop':>8} {'pull':>6} {'pred':>8} {'p05-p95':>13} {'neff':>5} {'RS':>2} {'err':>6}")
    for i in range(tbl[0], tbl[1] + 1):
        mark = " <<" if i == t0 else ""
        print(f"{i:>5} {md[i]:>6.0f} {true[i]:>8.1f} {gr[i]:>6.0f} {rec['expGR'][i]:>6.0f} {rec['resid'][i]:>+6.2f} "
              f"{rec['rate_m'][i]:>+7.4f} {rec['prop_mean'][i]:>8.1f} {rec['pull'][i]:>+6.1f} {rec['pred'][i]:>8.1f} "
              f"{rec['p05'][i]:>6.0f}-{rec['p95'][i]:<6.0f} {rec['neff'][i]:>5.0f} {'R' if rec['RS'][i] else '.':>2} "
              f"{rec['pred'][i]-true[i]:>+6.1f}{mark}")

    rng2 = np.arange(win[0], win[1] + 1)
    # ---- 図: 上2段timeline + 下2段(2x4)filmstrip
    fig = plt.figure(figsize=(16, 12))
    g = fig.add_gridspec(4, 4, height_ratios=[1.0, 1.0, 1.2, 1.2])
    ax = fig.add_subplot(g[0, :]);
    ax.plot(rng2, true[win[0]:win[1]+1], color="#111", ls=(0,(1,1)), lw=2, label="真TVT")
    ax.axhline(last, color="#888", lw=1, label="persist")
    ax.fill_between(rng2, rec["p05"][win[0]:win[1]+1], rec["p95"][win[0]:win[1]+1], color="#c0504d", alpha=0.15, label="粒子5–95%")
    ax.plot(rng2, rec["prop_mean"][win[0]:win[1]+1], color="#1f77b4", lw=1.2, ls="--", label="提案(運動)")
    ax.plot(rng2, rec["pred"][win[0]:win[1]+1], color="#c0504d", lw=2, label="pred(GR後)")
    rs = [i for i in rng2 if rec["RS"][i]]
    ax.plot(rs, rec["pred"][rs], "v", color="purple", ms=6, label="resample")
    ax.axvline(t0, color="orange", lw=2, alpha=0.7)
    ax.set_ylabel("TVT [ft]"); ax.legend(fontsize=8, ncol=3); ax.grid(alpha=0.25)
    ax.set_title(f"{title}: {wid} seed{seed} — onset≈{t0}(橙)前後を1ステップ追跡", fontsize=12, fontweight="bold")
    ax = fig.add_subplot(g[1, :])
    ax.plot(rng2, gr[win[0]:win[1]+1], color="#2ca02c", lw=1.6, label="観測GR")
    ax.plot(rng2, rec["expGR"][win[0]:win[1]+1], color="#ff8c1a", lw=1.4, ls="--", label="期待GR(@pred)")
    ax.axvline(t0, color="orange", lw=2, alpha=0.7)
    ax.set_ylabel("GR [API]"); ax.set_xlabel("eval step"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fs = np.linspace(win[0], win[1], 8).astype(int)
    for k, st in enumerate(fs):
        r, c = (2 if k < 4 else 3), k % 4
        ax = fig.add_subplot(g[r, c])
        tn, ww = clouds[st]
        cm = float(np.dot(ww, tn))
        lo = min(true[st], rec["pred"][st], cm) - 16; hi = max(true[st], rec["pred"][st], cm) + 16
        grid = np.linspace(lo, hi, 400)
        lk = np.exp(-0.5*((gr[st]-np.interp(grid, S["tw_tvt"], S["tw_gr"]))/S["gs"])**2)
        ax.fill_between(grid, 0, lk/lk.max(), color="#ffd9a8", alpha=0.85)
        ax.plot(grid, lk/lk.max(), color="#ff8c1a", lw=0.8)
        h, e = np.histogram(tn, bins=60, range=(lo, hi), weights=ww, density=True)
        ax.fill_between((e[:-1]+e[1:])/2, 0, h/(h.max()+1e-9), color="#1f77b4", alpha=0.6, step="mid")
        ax.axvline(true[st], color="#111", lw=1.8)
        ax.axvline(rec["pred"][st], color="#c0504d", lw=1.5, ls="--")
        rl = " R" if rec["RS"][st] else ""
        ax.set_title(f"step {st}{rl}  err={rec['pred'][st]-true[st]:+.0f}", fontsize=9, fontweight="bold")
        ax.set_yticks([]); ax.set_xlabel("TVT [ft]", fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle(f"{title}（黒=真TVT, 赤破=pred, 橙=GR尤度ℓ(τ), 青=粒子密度）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / tag, dpi=135); plt.close(fig)
    (OUT / "_tmp.png").unlink(missing_ok=True)
    print(f"saved {tag}")
    return t0


if __name__ == "__main__":
    trace_case("113011eb", "seed0", "fig6_steptrace_overmove.png", "② 過剰移動を1ステップ追跡(平井・GRスパイクで乖離)")
    trace_case("91b301ce", "diverge", "fig7_steptrace_divergence.png", "① 発散を1ステップ追跡(難井・別モードへ剥離)")
