"""exp233 ablation: M1 → M2 の −0.42 ft は「3つの追加」のどれが稼いだのか？

  (a) 局所線形化 (kernel-mean → local-linear ridge)
  (b) √pos 減衰列 (κ にラテラル位置の平方根で効く列を1本追加)
  (c) θ_loc committee (near-strike セグメントを局所ディップ方位で再投影)

各要素を単独/組合せで M1 に足し、全て **同一の nested-LOO κ** で honest 773 CV を測る。
さらに「gate 発火6井 vs 残り767井」に誤差を分解し、committee の寄与が本当にテール由来かを確認。

  python EXP/exp233/exp233_ablation.py
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp233_dualfield_ll_cv as E   # 同一ディレクトリのモデル定義を再利用

OUTDIR = Path(__file__).resolve().parent
K, NBIN, GATE, KBINS, THETA0, ROT_MAX = E.K, E.NBIN, E.GATE, E.KBINS, E.THETA0, E.ROT_MAX

# (local_linear, sqrt_pos, committee)
CONFIGS = {
    "M1  kernel-mean + κ(d)          ": (False, False, False),
    "  + 局所線形のみ                ": (True, False, False),
    "  + √pos のみ                   ": (False, True, False),
    "  + committee のみ              ": (False, False, True),
    "  + 局所線形 + √pos             ": (True, True, False),
    "  + 局所線形 + committee        ": (True, False, True),
    "  + √pos + committee            ": (False, True, True),
    "M2  局所線形+√pos+committee(全部)": (True, True, True),
}


def design(wd, Dh_knn, Dh_lr, dd, th, ll, pos, com):
    si, ndz = wd["segid"], wd["ndz"]
    gated = (np.abs(wd["proj"]) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]
    Dh = Dh_lr if ll else Dh_knn
    g = np.where(gated, 0.0, ndz + (Dh * wd["proj"])[si])
    cols = [np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)]
    if pos:
        cols.append(np.cumsum(g * wd["pos"]))
    if com:
        rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                           np.cos(th - np.radians(THETA0)))))
        ch_com = Dh_knn * np.cos(wd["azr"] - th)          # committee は元NB通り kernel-mean D_hat
        sub = gated & (rot < ROT_MAX)[si]
        cols.append(np.cumsum(np.where(sub, ndz + ch_com[si], 0.0)))
    return np.column_stack(cols)


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(E.DATA, "train", "*__horizontal_well.csv")))
    wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
    wids = [os.path.basename(fp).split("__")[0] for fp in files]
    fx, fy, fwi, D_raw, D_sm = E.build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    TH = E.theta_loc_field(wells, SP)

    # 推定器の出力を1回だけ計算してキャッシュ(全 config で共通)
    cache = {}
    for wd in wells:
        for R in E.REGIMES:
            Dk = np.empty(K); Dr = np.empty(K); dd = np.empty(K)
            for j in range(K):
                Dk[j], Dr[j], _, dd[j] = E.estimate_segment(
                    fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R)
            cache[(wd["wi"], R)] = (Dk, Dr, dd)
    print(f"[cache] estimators done ({time.time()-t0:.1f}s)\n")

    n_w = np.array([wd["n"] for wd in wells], dtype=float)
    gated_w = np.array([(np.abs(wd["proj"]) < GATE).any() for wd in wells])   # gate 発火6井
    res = {}
    for name, (ll, pos, com) in CONFIGS.items():
        ncol = NBIN + int(pos) + int(com)
        A_full = np.zeros((ncol, ncol)); y_full = np.zeros(ncol)
        per = []
        for wd in wells:
            A_w = np.zeros((ncol, ncol)); y_w = np.zeros(ncol); G0 = None
            for R in E.REGIMES:
                Dk, Dr, dd = cache[(wd["wi"], R)]
                G = design(wd, Dk, Dr, dd, TH[wd["wi"]], ll, pos, com)
                A_w += G.T @ G; y_w += G.T @ wd["R0"]
                if R == 0.0:
                    G0 = G
            A_full += A_w; y_full += y_w
            per.append((wd, A_w, y_w, G0))
        sse = np.empty(len(wells))
        for i, (wd, A_w, y_w, G0) in enumerate(per):     # nested-LOO κ
            kap = E.solve_lin(A_full - A_w, y_full - y_w)
            sse[i] = np.sum((G0 @ kap - wd["R0"]) ** 2)
        res[name] = sse

    sse_p = np.array([np.sum(wd["R0"] ** 2) for wd in wells])   # persistence
    pooled = lambda sse, m=None: float(np.sqrt(sse[m].sum() / n_w[m].sum())) if m is not None \
        else float(np.sqrt(sse.sum() / n_w.sum()))

    base = res["M1  kernel-mean + κ(d)          "]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(wells), size=(3000, len(wells)))

    print("=========== ablation: 773 honest CV (nested-LOO κ) ===========")
    print(f"{'config':34s} {'pooled':>7s} {'vs M1':>7s} {'95%CI(差)':>18s}  "
          f"{'gate6井':>8s} {'残り767井':>9s}")
    print(f"{'persistence':34s} {pooled(sse_p):7.4f} {'':7s} {'':18s}  "
          f"{pooled(sse_p, gated_w):8.2f} {pooled(sse_p, ~gated_w):9.2f}")
    for name, sse in res.items():
        d = np.sqrt(sse[idx].sum(1) / n_w[idx].sum(1)) - np.sqrt(base[idx].sum(1) / n_w[idx].sum(1))
        lo, hi = np.percentile(d, [2.5, 97.5])
        delta = pooled(sse) - pooled(base)
        ci = "" if name.startswith("M1") else f"[{lo:+.3f},{hi:+.3f}]"
        print(f"{name:34s} {pooled(sse):7.4f} {delta:+7.4f} {ci:>18s}  "
              f"{pooled(sse, gated_w):8.2f} {pooled(sse, ~gated_w):9.2f}")
    print("==============================================================")

    # 全体利得のうち gate6井が占める割合(SSE ベース)
    m2 = res["M2  局所線形+√pos+committee(全部)"]
    dsse = base - m2
    print(f"\n[利得の内訳 SSE ベース]  M1→M2 の総 SSE 削減 = {dsse.sum():.3e}")
    print(f"  gate 発火6井 ({int(gated_w.sum())}井, 評価点の {n_w[gated_w].sum()/n_w.sum():.1%}) が占める割合: "
          f"{dsse[gated_w].sum()/dsse.sum():.1%}")
    print(f"  残り767井が占める割合: {dsse[~gated_w].sum()/dsse.sum():.1%}")

    # 局所線形の利き所: ドナー距離別 / 井の真ドリフト強度別
    ll_only = res["  + 局所線形のみ                "]
    df = pd.DataFrame(dict(well=wids, n=n_w, gated=gated_w,
                           sse_M1=base, sse_LL=ll_only, sse_M2=m2, sse_persist=sse_p,
                           donor=[float(np.median(cache[(wd["wi"], 0.0)][2])) for wd in wells],
                           drift=[float(np.abs(wd["R0"][-1] - np.cumsum(wd["ndz"])[-1])) for wd in wells]))
    df.to_csv(OUTDIR / "exp233_ablation_per_well.csv", index=False)
    print("\n[局所線形のみ] ドナー距離ビン別 pooled RMSE (M1 → +局所線形)")
    for lo, hi in [(0, 600), (600, 800), (800, 1200), (1200, 2000), (2000, 1e9)]:
        m = ((df.donor >= lo) & (df.donor < hi)).to_numpy()
        if m.sum():
            print(f"  {lo:>5}..{min(hi,99999):<6.0f} ft (n={m.sum():3d}井): "
                  f"{pooled(base, m):6.3f} → {pooled(ll_only, m):6.3f}  ({pooled(ll_only,m)-pooled(base,m):+.3f})")

    _plot(res, base, pooled, gated_w, n_w, sse_p)
    print(f"\n[done] {time.time()-t0:.1f}s")


def _plot(res, base, pooled, gated_w, n_w, sse_p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    names = list(res)
    vals = [pooled(res[n]) for n in names]
    b = pooled(base)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))

    cols = ["#1f77b4"] + ["#7fb3d5"] * 6 + ["#d62728"]
    ax[0].barh(range(len(names)), [v - b for v in vals], color=cols)
    ax[0].set_yticks(range(len(names)))
    ax[0].set_yticklabels([n.strip() for n in names], fontsize=9)
    ax[0].invert_yaxis()
    ax[0].axvline(0, color="k", lw=1)
    for i, v in enumerate(vals):
        ax[0].text(v - b + (0.01 if v >= b else -0.01), i, f"{v:.4f} ({v-b:+.3f})",
                   va="center", ha="left" if v >= b else "right", fontsize=8)
    ax[0].set_xlabel("M1 からの pooled RMSE 変化 (ft, 負=改善)")
    ax[0].set_title("要素別 ablation (773 honest CV, nested-LOO κ)")
    ax[0].set_xlim(min([v - b for v in vals]) * 1.6, 0.06)

    # gate6井 vs 残り
    x = np.arange(len(names))
    ax[1].plot(x, [pooled(res[n], gated_w) for n in names], "o-", color="#d62728",
               label=f"gate 発火6井 (persistence {pooled(sse_p, gated_w):.1f})")
    ax[1].set_ylabel("pooled RMSE — gate6井 (ft)", color="#d62728")
    ax[1].tick_params(axis="y", labelcolor="#d62728")
    ax2 = ax[1].twinx()
    ax2.plot(x, [pooled(res[n], ~gated_w) for n in names], "s--", color="#1f77b4",
             label="残り767井")
    ax2.set_ylabel("pooled RMSE — 残り767井 (ft)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax[1].set_xticks(x); ax[1].set_xticklabels([n.strip()[:14] for n in names], rotation=35,
                                               ha="right", fontsize=8)
    ax[1].set_title("committee は6井だけを動かし、局所線形は全体を動かす")
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    fig.suptitle("exp233 ablation — M1→M2 の −0.42 ft は何が稼いだか", fontsize=13)
    fig.tight_layout()
    p = OUTDIR / "exp233_ablation.png"
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()
