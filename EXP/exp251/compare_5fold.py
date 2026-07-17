"""
exp251 — `no_sam` vs `base` の 5-fold honest OOF 比較(per-well 対応ブートストラップ)。

base の per-well OOF は exp207 の oof_raw.npz / oof_ema.npz(同一 wid 順)を流用。
本 exp の base 経路は exp207 と bit 一致(fold0 best_raw 10桁一致・ep001 の loss/val_ema/val_raw 一致)を確認済。

  ../exp008/.venv/bin/python compare_5fold.py
出力: exp251_no_sam_5fold.png / res_compare_5fold.json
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


def per_well_sse(wid, n, pred, true):
    """井ごとの SSE と点数(pooled RMSE の分解 = 対応ブートストラップの単位)。"""
    idx = np.concatenate([[0], np.cumsum(n)])
    return np.array([float(np.sum((pred[idx[i]:idx[i+1]] - true[idx[i]:idx[i+1]]) ** 2))
                     for i in range(len(wid))])


def boot(sse_a, sse_b, n):
    """井単位リサンプルで pooled RMSE 差(a−b)の分布。"""
    W = len(n)
    out = np.empty(B)
    for b in range(B):
        k = RNG.integers(0, W, W)
        out[b] = np.sqrt(sse_a[k].sum() / n[k].sum()) - np.sqrt(sse_b[k].sum() / n[k].sum())
    return out


def main():
    setup_font()
    res = {}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

    for j, (kind, base_p, new_p) in enumerate([
        ("raw", HERE.parent / "exp207" / "oof_raw.npz", HERE / "oof_5fold_no_sam_raw_best.npz"),
        ("ema", HERE.parent / "exp207" / "oof_ema.npz", HERE / "oof_5fold_no_sam_ema_best.npz"),
    ]):
        wb, pb, tb, nb = load(base_p)
        wn, pn, tn, nn = load(new_p)
        assert wb == wn, "wid 順不一致"
        assert np.allclose(tb, tn), "true 不一致"
        assert np.array_equal(nb, nn)
        sb = per_well_sse(wb, nb, pb, tb)
        sn = per_well_sse(wn, nn, pn, tn)
        cvb = float(np.sqrt(sb.sum() / nb.sum())); cvn = float(np.sqrt(sn.sum() / nn.sum()))
        d = boot(sn, sb, nb)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_better = float((d < 0).mean())
        res[kind] = dict(base=cvb, no_sam=cvn, delta=cvn - cvb, ci=[float(lo), float(hi)],
                         p_no_sam_better=p_better)
        print(f"[{kind}] base={cvb:.4f} no_sam={cvn:.4f} Δ={cvn-cvb:+.4f} "
              f"95%CI=[{lo:+.4f},{hi:+.4f}] P(no_sam<base)={p_better:.3f}")

        ax[j].hist(d, bins=60, color="#1f77b4", alpha=0.75)
        ax[j].axvline(0, c="k", lw=1.5)
        ax[j].axvline(cvn - cvb, c="#d62728", lw=2, label=f"実測 Δ={cvn-cvb:+.4f}")
        ax[j].axvspan(lo, hi, color="orange", alpha=0.18, label=f"95%CI [{lo:+.3f},{hi:+.3f}]")
        ax[j].set_xlabel("pooled RMSE 差 no_sam − base (ft)  ←改善 | 悪化→")
        ax[j].set_ylabel("bootstrap 頻度")
        ax[j].set_title(f"{kind}: 井単位ブートストラップ(B={B})\nP(no_sam<base)={p_better:.3f}")
        ax[j].legend(fontsize=8.5); ax[j].grid(alpha=0.3)

    # --- fold 別 Δ(符号が揃うか) ---
    r5 = json.load(open(HERE / "res_5fold_no_sam.json"))
    ref = r5["base_ref"]
    folds = list(range(5))
    d_raw = [r5["info"][str(f)]["best_raw"] - ref["fold_raw"][str(f)] for f in folds]
    d_ema = [r5["info"][str(f)]["best_ema"] - ref["fold_ema"][str(f)] for f in folds]
    res["per_fold"] = dict(raw=d_raw, ema=d_ema)
    w = 0.38
    ax[2].bar(np.array(folds) - w / 2, d_raw, w, label="raw(best)", color="#1f77b4", alpha=0.85)
    ax[2].bar(np.array(folds) + w / 2, d_ema, w, label="EMA(best)", color="#ff7f0e", alpha=0.85)
    ax[2].axhline(0, c="k", lw=1.2)
    for f in folds:
        ax[2].text(f - w / 2, d_raw[f] + (0.02 if d_raw[f] >= 0 else -0.06), f"{d_raw[f]:+.2f}",
                   ha="center", fontsize=7.5)
        ax[2].text(f + w / 2, d_ema[f] + (0.02 if d_ema[f] >= 0 else -0.06), f"{d_ema[f]:+.2f}",
                   ha="center", fontsize=7.5)
    ax[2].set_xticks(folds); ax[2].set_xlabel("fold")
    ax[2].set_ylabel("no_sam − base (ft)  ←改善 | 悪化→")
    ax[2].set_title("fold 別 Δ — ★符号がバラバラ = 一貫した効果なし\n(fold3 だけが利得を稼ぐ)")
    ax[2].legend(fontsize=8.5); ax[2].grid(alpha=0.3, axis="y")

    print(f"\nfold別 Δraw: {[f'{x:+.3f}' for x in d_raw]}  (改善 {sum(x<0 for x in d_raw)}/5)")
    print(f"fold別 Δema: {[f'{x:+.3f}' for x in d_ema]}  (改善 {sum(x<0 for x in d_ema)}/5)")

    fig.suptitle("exp251 — no_sam(SAM除去)の 5-fold honest OOF: fold0 の −0.405 は生き残らず(raw Δ=−0.144 / EMA Δ=−0.075)",
                 fontsize=13)
    fig.tight_layout()
    out = HERE / "exp251_no_sam_5fold.png"
    fig.savefig(out, dpi=140)
    json.dump(res, open(HERE / "res_compare_5fold.json", "w"), indent=2)
    print(f"[exp251] saved -> {out}")


if __name__ == "__main__":
    main()
