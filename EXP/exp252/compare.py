"""
exp252 — `curv` vs `base` の 5-fold honest OOF 比較(井単位 対応ブートストラップ)。

base の per-well OOF は exp207 の oof_raw.npz / oof_ema.npz を流用(本 exp の base 経路は
exp207 と bit 一致: verify_features.py [1] + train_5fold.py の base 再現ゲートで確認済)。

  ../exp008/.venv/bin/python compare.py
出力: exp252_curv.png / res_compare.json
"""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
B = 4000
RNG = np.random.default_rng(0)
BASE_FOLD = dict(raw={0: 9.383370678485385, 1: 10.866821195972946, 2: 10.561577047172483,
                      3: 13.300607614282733, 4: 12.311379687826042},
                 ema={0: 9.593315061664013, 1: 11.388269779331909, 2: 10.233759613996487,
                      3: 13.405257000641962, 4: 12.788400875238784})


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


def per_well_sse(n, pred, true):
    idx = np.concatenate([[0], np.cumsum(n)])
    return np.array([float(np.sum((pred[idx[i]:idx[i+1]] - true[idx[i]:idx[i+1]]) ** 2))
                     for i in range(len(n))])


def boot(sa, sb, n):
    W = len(n); out = np.empty(B)
    for b in range(B):
        k = RNG.integers(0, W, W)
        out[b] = np.sqrt(sa[k].sum() / n[k].sum()) - np.sqrt(sb[k].sum() / n[k].sum())
    return out


def main():
    setup_font()
    res = {}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

    for j, (kind, bp, np_) in enumerate([
        ("raw", HERE.parent / "exp207" / "oof_raw.npz", HERE / "oof_curv_raw_best.npz"),
        ("ema", HERE.parent / "exp207" / "oof_ema.npz", HERE / "oof_curv_ema_best.npz"),
    ]):
        wb, pb, tb, nb = load(bp)
        wn, pn, tn, nn = load(np_)
        assert wb == wn and np.allclose(tb, tn) and np.array_equal(nb, nn)
        sb = per_well_sse(nb, pb, tb); sn = per_well_sse(nn, pn, tn)
        cvb = float(np.sqrt(sb.sum() / nb.sum())); cvn = float(np.sqrt(sn.sum() / nn.sum()))
        d = boot(sn, sb, nb)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = float((d < 0).mean())
        res[kind] = dict(base=cvb, curv=cvn, delta=cvn - cvb, ci=[float(lo), float(hi)], p_better=p)
        print(f"[{kind}] base={cvb:.4f} curv={cvn:.4f} Δ={cvn-cvb:+.4f} "
              f"95%CI=[{lo:+.4f},{hi:+.4f}] P(curv<base)={p:.3f}")
        ax[j].hist(d, bins=60, color="#1f77b4", alpha=0.75)
        ax[j].axvline(0, c="k", lw=1.5)
        ax[j].axvline(cvn - cvb, c="#d62728", lw=2, label=f"実測 Δ={cvn-cvb:+.4f}")
        ax[j].axvspan(lo, hi, color="orange", alpha=0.18, label=f"95%CI [{lo:+.3f},{hi:+.3f}]")
        ax[j].set_xlabel("pooled RMSE 差 curv − base (ft)  ←改善 | 悪化→")
        ax[j].set_ylabel("bootstrap 頻度")
        ax[j].set_title(f"{kind}: 井単位ブートストラップ(B={B})\nP(curv<base)={p:.3f}")
        ax[j].legend(fontsize=8.5); ax[j].grid(alpha=0.3)

    r5 = json.load(open(HERE / "res_curv.json"))
    folds = list(range(5))
    dr = [r5["info"][str(f)]["best_raw"] - BASE_FOLD["raw"][f] for f in folds]
    de = [r5["info"][str(f)]["best_ema"] - BASE_FOLD["ema"][f] for f in folds]
    res["per_fold"] = dict(raw=dr, ema=de)
    w = 0.38
    ax[2].bar(np.array(folds) - w / 2, dr, w, label="raw(best)", color="#1f77b4", alpha=0.85)
    ax[2].bar(np.array(folds) + w / 2, de, w, label="EMA(best)", color="#ff7f0e", alpha=0.85)
    ax[2].axhline(0, c="k", lw=1.2)
    for f in folds:
        ax[2].text(f - w / 2, dr[f] + (0.02 if dr[f] >= 0 else -0.07), f"{dr[f]:+.2f}", ha="center", fontsize=7.5)
        ax[2].text(f + w / 2, de[f] + (0.02 if de[f] >= 0 else -0.07), f"{de[f]:+.2f}", ha="center", fontsize=7.5)
    ax[2].set_xticks(folds); ax[2].set_xlabel("fold")
    ax[2].set_ylabel("curv − base (ft)  ←改善 | 悪化→")
    ax[2].set_title(f"fold 別 Δ(raw 改善 {sum(x<0 for x in dr)}/5 / EMA 改善 {sum(x<0 for x in de)}/5)")
    ax[2].legend(fontsize=8.5); ax[2].grid(alpha=0.3, axis="y")
    print(f"\nfold別 Δraw: {[f'{x:+.3f}' for x in dr]}  (改善 {sum(x<0 for x in dr)}/5)")
    print(f"fold別 Δema: {[f'{x:+.3f}' for x in de]}  (改善 {sum(x<0 for x in de)}/5)")

    fig.suptitle("exp252 — 曲率3ch 追加の 5-fold honest OOF: raw Δ=−0.078 / EMA Δ=−0.010 = WASH(CIは0を跨ぐ)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "exp252_curv.png", dpi=140)
    json.dump(res, open(HERE / "res_compare.json", "w"), indent=2)
    print(f"[exp252] saved -> {HERE/'exp252_curv.png'}")


if __name__ == "__main__":
    main()
