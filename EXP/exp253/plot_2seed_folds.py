"""
exp253 — 2-seed film_e6 vs base(exp207)の **fold 別 RMSE** 比較(ユーザ依頼)。

  ../exp008/.venv/bin/python plot_2seed_folds.py

fold 別 RMSE は OOF npz を井の fold 割当て(exp204 cache)で再集計して算出。
出力: exp253_2seed_folds.png / res_2seed_folds.json
"""
import json, glob
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FLAT = {0: 14.2705, 1: 17.5858, 2: 13.5826, 3: 18.3906, 4: 16.8140}


def setup_font():
    for p in glob.glob(str(HERE.parent / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        return
    print("[warn] ipaexg.ttf 未検出")


def load(p):
    d = np.load(p, allow_pickle=True)
    return list(d["wid"]), d["pred"], d["true"], d["n"]


def perfold(fold, wid, pred, true, n):
    idx = np.concatenate([[0], np.cumsum(n)])
    out = {}
    for f in range(5):
        sse = 0.0; cnt = 0
        for i, w in enumerate(wid):
            if fold[w] == f:
                s, e = idx[i], idx[i + 1]
                sse += float(np.sum((pred[s:e] - true[s:e]) ** 2)); cnt += e - s
        out[f] = (float(np.sqrt(sse / cnt)), int(cnt))
    return out


def main():
    setup_font()
    wells = joblib.load(HERE.parent / "exp204" / "gr_features_cache.pkl")
    fold = {w["wid"]: w["fold"] for w in wells}
    res = {}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))

    for j, kind in enumerate(("raw", "ema")):
        wb, pb, tb, nb = load(HERE.parent / "exp207" / f"oof_{kind}.npz")
        w1, p1, _, _ = load(HERE / f"oof_film_e6_{kind}_best.npz")
        w2, p2, _, _ = load(HERE / f"oof_film_e6_s777_{kind}_best.npz")
        assert wb == w1 == w2
        pe = (p1 + p2) / 2
        B = perfold(fold, wb, pb, tb, nb); S1 = perfold(fold, wb, p1, tb, nb)
        S2 = perfold(fold, wb, p2, tb, nb); E = perfold(fold, wb, pe, tb, nb)
        res[kind] = {k: {f"fold{f}": v[0] for f, v in d.items()}
                     for k, d in (("base", B), ("s49", S1), ("s777", S2), ("2seed", E))}
        res[kind]["n_pts"] = {f"fold{f}": B[f][1] for f in range(5)}

        x = np.arange(5); w = 0.2
        for i, (nm, d, c) in enumerate([("base (exp207)", B, "#111111"), ("s49", S1, "#ff7f0e"),
                                        ("s777", S2, "#1f77b4"), ("2seed ens", E, "#2ca02c")]):
            ax[j].bar(x + (i - 1.5) * w, [d[f][0] for f in range(5)], w, label=nm, color=c, alpha=0.88)
        ax[j].plot(x, [FLAT[f] for f in range(5)], "v--", color="gray", ms=7, lw=1,
                   label="flat persistence")
        ax[j].set_xticks(x)
        ax[j].set_xticklabels([f"fold{f}\n({B[f][1]/1e3:.0f}k点)" for f in range(5)], fontsize=8.5)
        ax[j].set_ylabel("fold val pooled TVT RMSE (ft)")
        ax[j].set_title(f"{kind}: fold 別 RMSE(★fold ごとに難易度が全く違う)")
        ax[j].legend(fontsize=8); ax[j].grid(alpha=0.3, axis="y"); ax[j].set_ylim(8, 19)

    # --- 右: 2seed の base 差(raw/ema)---
    wb, pb, tb, nb = load(HERE.parent / "exp207" / "oof_raw.npz")
    w1, p1, _, _ = load(HERE / "oof_film_e6_raw_best.npz")
    w2, p2, _, _ = load(HERE / "oof_film_e6_s777_raw_best.npz")
    Br = perfold(fold, wb, pb, tb, nb); Er = perfold(fold, wb, (p1 + p2) / 2, tb, nb)
    wb2, pb2, tb2, nb2 = load(HERE.parent / "exp207" / "oof_ema.npz")
    w1b, p1b, _, _ = load(HERE / "oof_film_e6_ema_best.npz")
    w2b, p2b, _, _ = load(HERE / "oof_film_e6_s777_ema_best.npz")
    Be = perfold(fold, wb2, pb2, tb2, nb2); Ee = perfold(fold, wb2, (p1b + p2b) / 2, tb2, nb2)
    dr = [Er[f][0] - Br[f][0] for f in range(5)]
    de = [Ee[f][0] - Be[f][0] for f in range(5)]
    x = np.arange(5); w = 0.36
    ax[2].bar(x - w / 2, dr, w, label="raw", color="#1f77b4", alpha=0.88)
    ax[2].bar(x + w / 2, de, w, label="EMA", color="#ff7f0e", alpha=0.88)
    ax[2].axhline(0, c="k", lw=1.3)
    for f in range(5):
        ax[2].text(f - w / 2, dr[f] - 0.06, f"{dr[f]:+.2f}", ha="center", fontsize=8)
        ax[2].text(f + w / 2, de[f] + (0.03 if de[f] >= 0 else -0.06), f"{de[f]:+.2f}",
                   ha="center", fontsize=8)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"fold{f}\n(flat {FLAT[f]:.1f})" for f in range(5)], fontsize=8.5)
    ax[2].set_ylabel("2seed − base (ft)  ←改善 | 悪化→")
    ax[2].set_title(f"★2seed の base 差(raw 改善 {sum(v<0 for v in dr)}/5 / "
                    f"EMA 改善 {sum(v<0 for v in de)}/5)")
    ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3, axis="y")

    # ⚠ は IPAexGothic に無く豆腐になるので使わない
    rho = np.corrcoef([FLAT[f] for f in range(5)], dr)[0, 1]
    fig.suptitle("exp253 — 2-seed film_e6 vs base(exp207)の fold 別 RMSE\n"
                 f"★raw は 5/5 fold で改善(EMA 4/5)。利得は fold で −0.17〜−1.37 と大きくばらつく "
                 f"[難易度との相関 corr(flat,Δraw)={rho:+.2f} = 弱い] / "
                 "注: 2seed 対 1seed base の交絡あり", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(HERE / "exp253_2seed_folds.png", dpi=140)
    json.dump(res, open(HERE / "res_2seed_folds.json", "w"), indent=2)
    print(f"[exp253] saved -> exp253_2seed_folds.png / res_2seed_folds.json")
    # 難易度との関係
    print("\n難易度(flat)と 2seed 利得の関係:")
    order = sorted(range(5), key=lambda f: FLAT[f])
    for f in order:
        print(f"  fold{f} flat={FLAT[f]:5.2f} → Δraw={dr[f]:+.3f} / Δema={de[f]:+.3f}")
    print(f"  corr(flat, Δraw) = {np.corrcoef([FLAT[f] for f in range(5)], dr)[0,1]:+.3f}")


if __name__ == "__main__":
    main()
