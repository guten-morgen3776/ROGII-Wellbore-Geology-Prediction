"""
exp027 — worst 井の per-well フォレンジック図(後処理が rawUK を破壊する様子の可視化)

forensics/<wid>.npz から、沿坑 MD に対して
  true TVT / anchor(flat) / pred(final, exp021) / pred_rawuk / 6地層別 pred
を重ね描き。アンカー位置(PS)を縦線。eval ゾーンを網掛け。
タイトルに rmse(final/rawuk/flat)・knerr・true_drift を表示。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FDIR = HERE / "forensics"


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def plot_one(wid, ax):
    d = np.load(FDIR / f"{wid}.npz", allow_pickle=True)
    MD = d["MD"]; TVT = d["TVT"]; kn = d["kn"]; ev = d["ev"]; aidx = int(d["aidx"])
    anchor = float(d["anchor"]); pred = d["pred"]; pw = d["pred_rawuk"]
    per = d["pred_per_form"]; forms = d["forms"]
    o = np.argsort(MD)
    md = MD[o]
    ax.axvspan(MD[ev].min(), MD[ev].max(), color="0.92", zorder=0, label="eval zone")
    ax.axvline(MD[aidx], color="k", ls=":", lw=1, label="PS anchor")
    ax.axhline(anchor, color="orange", lw=1.2, ls="--", label="anchor (flat)")
    for i in range(len(per)):
        ax.plot(md, per[i][o], color="0.7", lw=0.6, zorder=1)
    ax.plot(md, TVT[o], color="black", lw=1.6, label="true TVT", zorder=5)
    ax.plot(md, pw[o], color="tab:green", lw=1.2, label="pred_rawUK", zorder=4)
    ax.plot(md, pred[o], color="tab:red", lw=1.4, label="pred_final (exp021)", zorder=4)
    rf = rmse(pred[ev], TVT[ev]); rr = rmse(pw[ev], TVT[ev]); fl = rmse(anchor, TVT[ev])
    drift = float(np.mean(TVT[ev]) - anchor)
    ax.set_title(f"{wid}  final={rf:.1f}  rawUK={rr:.1f}  flat={fl:.1f}  "
                 f"knerr={float(d['knerr'].min()):.0f}  drift={drift:+.0f}", fontsize=9)
    ax.set_xlabel("MD (ft)"); ax.set_ylabel("TVT (ft)")
    ax.tick_params(labelsize=7)


def main():
    wids = sorted([p.stem for p in FDIR.glob("*.npz")])
    # final が rawUK より大きく悪い順(=後処理破壊が顕著)に並べる
    def infla(w):
        d = np.load(FDIR / f"{w}.npz", allow_pickle=True)
        ev = d["ev"]
        return rmse(d["pred"][ev], d["TVT"][ev]) - rmse(d["pred_rawuk"][ev], d["TVT"][ev])
    wids = sorted(wids, key=infla, reverse=True)[:12]
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    h = l = None
    for ax, w in zip(axes.ravel(), wids):
        plot_one(w, ax)
        h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, fontsize=9)
    fig.suptitle("worst wells: post-proc(damp/blend) が正確な rawUK を外れアンカーへ引き戻す",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(HERE / "fig4_tail_wells.png", dpi=100); plt.close(fig)
    print(f"[plot] wrote fig4_tail_wells.png  ({wids})")


if __name__ == "__main__":
    main()
