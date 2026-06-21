"""
exp097 ミクロ — 逐次PFの「ずれ始めるステップ」を特定し、前後数十ステップの粒子分布/GR挙動を可視化。

(1) 発散(91b301ce, 難井): 16seedの誤差スパゲッティ→good/diverge seedを選び、発散seedの
    onset前後で「粒子がτ(TVT)のどのモードに居て、観測GRに合う別モードへどう飛んだか」を
    粒子密度 vs GR尤度ℓ(τ) で3スナップ表示。
(2) 過剰移動(113011eb, 平井, seed一致): TVTがほぼ一定なのに予測が乖離し始めるonset前後で
    観測GR・期待GR・rate(dip)・GR尤度ランドスケープを見て、何が乖離を生んだか確認。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/micro.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP
OUT = ROOT / "EXP/exp097"


def setup(wid):
    hw, tw = pf.load_well(wid, "train")
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    mm = dm > 0
    ir = float(np.median((dt + dz)[mm] / dm[mm])) if mm.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index]
    return dict(tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, ir=ir, md_v=md_v, z_v=z_v, gr_v=gr_v,
                tvt_true=tvt_true, last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD)


def run(S, seed, N=600, win=None):
    """1seed逐次PF。per-step要約 + win=(lo,hi)区間のみ全粒子cloud記録。"""
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    n = len(md_v)
    rng = np.random.default_rng(seed)
    pos = (S["last_tvt"] + S["last_Z"]) + 2.0 * rng.standard_normal(N)
    rate = S["ir"] + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    pred = np.empty(n); p05 = np.empty(n); p50 = np.empty(n); p95 = np.empty(n)
    neff = np.empty(n); resamp = np.zeros(n, bool); rate_m = np.empty(n); gr_exp = np.empty(n)
    clouds = {}
    prev = S["last_MD"]
    for i in range(n):
        dms = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dms + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        ne = 1.0 / (w ** 2).sum(); neff[i] = ne
        if ne < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N; resamp[i] = True
        tvt_now = pos - z_v[i]
        pred[i] = float(np.dot(w, tvt_now))
        p05[i], p50[i], p95[i] = np.percentile(tvt_now, [5, 50, 95])
        rate_m[i] = float(np.mean(rate)); gr_exp[i] = float(np.interp(pred[i], tw_tvt, tw_gr))
        if win and win[0] <= i <= win[1]:
            clouds[i] = (tvt_now.copy(), w.copy())
        prev = md_v[i]
    return dict(pred=pred, p05=p05, p50=p50, p95=p95, neff=neff, resamp=resamp,
                rate_m=rate_m, gr_exp=gr_exp, clouds=clouds)


def find_onset(err, frac0=0.12):
    """誤差が基準から持続的に立ち上がる最初のステップ。"""
    n = len(err)
    base = np.median(err[:max(int(frac0 * n), 20)])
    sm = np.convolve(err, np.ones(15) / 15, mode="same")
    thr = base + max(8.0, 0.4 * (np.max(sm) - base))
    above = sm > thr
    for t in range(int(frac0 * n), n - 50):
        if above[t] and above[t:t + 100].mean() > 0.8:
            return t, base, thr
    return int(np.argmax(sm)), base, thr


# ============================================================ (1) 発散
def divergence(wid="91b301ce"):
    S = setup(wid); true = S["tvt_true"]; n = len(true)
    last = S["last_tvt"]
    # 16seed 要約
    errs = []
    for s in range(16):
        r = run(S, s, N=400)
        errs.append(np.abs(r["pred"] - true))
    errs = np.array(errs)
    finals = errs[:, int(0.8 * n):].mean(1)
    good_s = int(np.argmin(finals)); bad_s = int(np.argmax(finals))
    # bad seed onset
    t0, base, thr = find_onset(errs[bad_s])
    win = (max(0, t0 - 80), min(n - 1, t0 + 80))
    rb = run(S, bad_s, N=600, win=win)
    rg = run(S, good_s, N=400)
    # cloud snapshots: onset-50, onset, onset+50
    snaps = [max(win[0], t0 - 50), t0, min(win[1], t0 + 50)]
    print(f"[発散 {wid}] n={n}, good_seed={good_s}(final≈{finals[good_s]:.1f}), bad_seed={bad_s}(final≈{finals[bad_s]:.1f})")
    print(f"  onset step≈{t0} (MD≈{S['md_v'][t0]:.0f}), base_err={base:.1f}")
    # 飛び先の確認: onsetでの真TVT vs 予測, 観測GRに合う別モード
    print(f"  onset: true={true[t0]:.1f}, pred(bad)={rb['pred'][t0]:.1f}, "
          f"resample@onset±5={rb['resamp'][max(0,t0-5):t0+5].sum()}回")

    fig = plt.figure(figsize=(15, 9))
    gs_ = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    # A: スパゲッティ
    ax = fig.add_subplot(gs_[0, 0])
    for s in range(16):
        ax.plot(errs[s], color="#bbb", lw=0.7, alpha=0.6)
    ax.plot(errs[good_s], color="#4caf50", lw=1.8, label=f"good seed{good_s}")
    ax.plot(errs[bad_s], color="#c0504d", lw=1.8, label=f"diverge seed{bad_s}")
    ax.axvline(t0, color="k", ls="--", lw=1); ax.set_title("A 16seedの|誤差| (発散seedはonsetで立つ)", fontsize=11, fontweight="bold")
    ax.set_xlabel("eval step"); ax.set_ylabel("|pred−true| [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # B: bad seed full
    ax = fig.add_subplot(gs_[0, 1])
    ax.plot(true, color="#111", lw=1.5, ls=(0, (1, 1)), label="真TVT")
    ax.axhline(last, color="#888", lw=1.2, label="persist")
    ax.fill_between(range(n), rb["p05"], rb["p95"], color="#c0504d", alpha=0.15)
    ax.plot(rb["pred"], color="#c0504d", lw=1.5, label=f"PF seed{bad_s}")
    ax.axvspan(win[0], win[1], color="#ffe0b2", alpha=0.5); ax.axvline(t0, color="k", ls="--", lw=1)
    ax.set_title("B 発散seed: 予測±band vs 真値", fontsize=11, fontweight="bold")
    ax.set_xlabel("eval step"); ax.set_ylabel("TVT [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # C: zoom + neff/resample
    ax = fig.add_subplot(gs_[0, 2])
    rng2 = range(win[0], win[1] + 1)
    ax.plot(rng2, true[win[0]:win[1] + 1], color="#111", ls=(0, (1, 1)), label="真TVT")
    ax.fill_between(rng2, rb["p05"][win[0]:win[1] + 1], rb["p95"][win[0]:win[1] + 1], color="#c0504d", alpha=0.18)
    ax.plot(rng2, rb["pred"][win[0]:win[1] + 1], color="#c0504d", lw=1.8, label="PF pred")
    rs = [i for i in rng2 if rb["resamp"][i]]
    ax.plot(rs, rb["pred"][rs], "v", color="purple", ms=5, label="resample")
    ax.axvline(t0, color="k", ls="--", lw=1)
    for sgs in snaps:
        ax.axvline(sgs, color="green", lw=0.8, alpha=0.5)
    ax.set_title("C onset拡大(▼=resample, 緑線=粒子snap)", fontsize=11, fontweight="bold")
    ax.set_xlabel("eval step"); ax.set_ylabel("TVT [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # D-F: 粒子密度 vs GR尤度ℓ(τ)(真値とpredの両モードを含む窓)
    for k, st in enumerate(snaps):
        ax = fig.add_subplot(gs_[1, k])
        tn, ww = rb["clouds"][st]
        cm = float(np.dot(ww, tn))
        lo = min(true[st], rb["pred"][st], cm) - 18; hi = max(true[st], rb["pred"][st], cm) + 18
        grid = np.linspace(lo, hi, 500)
        lk = np.exp(-0.5 * ((S["gr_v"][st] - np.interp(grid, S["tw_tvt"], S["tw_gr"])) / S["gs"]) ** 2)
        ax.fill_between(grid, 0, lk / lk.max(), color="#ffd9a8", alpha=0.8, label="GR尤度 ℓ(τ)")
        ax.plot(grid, lk / lk.max(), color="#ff8c1a", lw=0.9)
        h, edges = np.histogram(tn, bins=70, range=(lo, hi), weights=ww, density=True)
        cx = (edges[:-1] + edges[1:]) / 2
        ax.fill_between(cx, 0, h / (h.max() + 1e-9), color="#1f77b4", alpha=0.55, step="mid", label="粒子密度")
        ax.axvline(true[st], color="#111", lw=2.0, label=f"真TVT={true[st]:.0f}")
        ax.axvline(rb["pred"][st], color="#c0504d", lw=1.8, ls="--", label=f"pred={rb['pred'][st]:.0f}")
        ax.set_title(f"{'DEF'[k]} step {st} ({'onset前(追従)' if st<t0 else 'onset' if st==t0 else 'onset後(別モード)'})", fontsize=10, fontweight="bold")
        ax.set_xlabel("TVT τ [ft]"); ax.set_yticks([]); ax.set_xlim(lo, hi); ax.legend(fontsize=7)
    fig.suptitle(f"① 発散のミクロ: {wid}  粒子がonsetで真TVTを離れ、観測GRに合う別モードへ移る", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig4_micro_divergence.png", dpi=140); plt.close(fig)
    print("  saved fig4_micro_divergence.png")


# ============================================================ (2) 過剰移動
def overmove(wid="113011eb"):
    S = setup(wid); true = S["tvt_true"]; n = len(true); last = S["last_tvt"]
    r = run(S, 0, N=600, win=(0, n - 1))
    err = np.abs(r["pred"] - true)
    t0, base, thr = find_onset(err)
    win = (max(0, t0 - 60), min(n - 1, t0 + 120))
    print(f"[過剰移動 {wid}] n={n}, persist_rmse≈{np.sqrt(np.mean((last-true)**2)):.1f}")
    print(f"  真TVT range={true.max()-true.min():.1f}ft (ほぼ平ら), pred range={r['pred'].max()-r['pred'].min():.1f}ft")
    print(f"  乖離onset step≈{t0} (MD≈{S['md_v'][t0]:.0f})")
    # onset周辺で観測GRが動いたか / 期待GRが追ったか / rateが動いたか
    a, b = win
    dGR = S["gr_v"][b] - S["gr_v"][a] if b < n else 0
    print(f"  onset窓: 観測GR {S['gr_v'][a]:.0f}→{S['gr_v'][t0]:.0f}→{S['gr_v'][min(b,n-1)]:.0f}, "
          f"rate(dip) {r['rate_m'][a]:.4f}→{r['rate_m'][t0]:.4f}")

    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    # A: pred vs true vs persist
    ax = axs[0, 0]
    ax.plot(true, color="#111", ls=(0, (1, 1)), lw=1.6, label="真TVT(ほぼ平ら)")
    ax.axhline(last, color="#888", lw=1.4, label="persist")
    ax.fill_between(range(n), r["p05"], r["p95"], color="#2196f3", alpha=0.15)
    ax.plot(r["pred"], color="#2196f3", lw=1.6, label="PF pred")
    ax.axvspan(win[0], win[1], color="#ffe0b2", alpha=0.5); ax.axvline(t0, color="k", ls="--", lw=1)
    ax.set_title("A 平らな真TVTに対しPF予測が乖離", fontsize=11, fontweight="bold")
    ax.set_xlabel("eval step"); ax.set_ylabel("TVT [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # B: zoom: pred & true & 観測GR(twin)
    ax = axs[0, 1]
    rng2 = range(win[0], win[1] + 1)
    ax.plot(rng2, true[win[0]:win[1] + 1], color="#111", ls=(0, (1, 1)), label="真TVT")
    ax.plot(rng2, r["pred"][win[0]:win[1] + 1], color="#2196f3", lw=1.8, label="PF pred")
    ax.axhline(last, color="#888", lw=1.0); ax.axvline(t0, color="k", ls="--", lw=1)
    ax.set_xlabel("eval step"); ax.set_ylabel("TVT [ft]", color="#2196f3")
    ax2 = ax.twinx()
    ax2.plot(rng2, S["gr_v"][win[0]:win[1] + 1], color="#2ca02c", lw=1.2, alpha=0.8, label="観測GR")
    ax2.plot(rng2, r["gr_exp"][win[0]:win[1] + 1], color="#ff8c1a", lw=1.2, ls="--", label="期待GR(@pred)")
    ax2.set_ylabel("GR [API]", color="#2ca02c")
    ax.set_title("B onset拡大: 観測GR/期待GRと予測", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left"); ax2.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)
    # C: rate(dip) & band width
    ax = axs[1, 0]
    ax.plot(r["rate_m"], color="#9c27b0", lw=1.2, label="rate(dip推定) mean")
    ax.axvline(t0, color="k", ls="--", lw=1); ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_xlabel("eval step"); ax.set_ylabel("rate [TVT/MD]")
    ax.set_title("C rate(dip)の推移: momentumでドリフトか", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # D: GR尤度ランドスケープ at 乖離最大ステップ(predが真値と別モードに居る所)
    ax = axs[1, 1]
    seg = np.abs(r["pred"] - true)[win[0]:win[1] + 1]
    st = win[0] + int(np.argmax(seg))
    print(f"  乖離最大 step={st}: pred={r['pred'][st]:.0f} vs true={true[st]:.0f} (観測GR={S['gr_v'][st]:.0f})")
    lo = min(r["pred"][st], true[st], last) - 25; hi = max(r["pred"][st], true[st], last) + 25
    grid = np.linspace(lo, hi, 400)
    lk = np.exp(-0.5 * ((S["gr_v"][st] - np.interp(grid, S["tw_tvt"], S["tw_gr"])) / S["gs"]) ** 2)
    ax.plot(grid, lk, color="#ff8c1a", lw=1.8, label="GR尤度 ℓ(τ) @onset")
    ax.axvline(true[st], color="#111", lw=1.6, label=f"真TVT={true[st]:.0f}")
    ax.axvline(r["pred"][st], color="#2196f3", lw=1.6, ls="--", label=f"pred={r['pred'][st]:.0f}")
    ax.axvline(last, color="#888", lw=1.4, label=f"persist={last:.0f}")
    ax.set_xlabel("TVT τ [ft]"); ax.set_ylabel("ℓ"); ax.set_title(f"D 乖離最大step{st}のGR尤度: predは別ピーク・真値はGR谷", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.suptitle(f"② 過剰移動のミクロ: {wid}  真TVT平坦・seed一致なのに系統的に乖離", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig5_micro_overmove.png", dpi=140); plt.close(fig)
    print("  saved fig5_micro_overmove.png")


if __name__ == "__main__":
    divergence("91b301ce")
    overmove("113011eb")
