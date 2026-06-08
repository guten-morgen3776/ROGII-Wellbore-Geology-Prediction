"""
exp028 — worst rawUK 井の dip 分解可視化(forensics2/<wid>.npz)

各井、s=MD-MD_anchor に対し true_change(=TVT-anchor) と pred_change(=rawUK-anchor) を描く。
既知ゾーン(s<0 側, 実線太)と eval(s>0, 網掛け)で、UK が dip を過大/過小に外挿する様子と、
既知ゾーンで既に傾きがズレている(=leak-free 検出可能)かを一目で見る。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FDIR = HERE / "forensics2"


def main():
    R = pd.read_pickle(HERE / "exp028_decompose.pkl")
    wids = [p.stem for p in FDIR.glob("*.npz")]
    wids = R.loc[R.index.isin(wids)].sort_values("rawuk_rmse", ascending=False).head(12).index.tolist()
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    for ax, w in zip(axes.ravel(), wids):
        d = np.load(FDIR / f"{w}.npz", allow_pickle=True)
        s = d["s"]; kn = d["kn"]; ev = d["ev"]; anch = float(d["anchor"])
        # 誤差 err(s) = true - rawUK (既知も eval も). 既知で出てれば leak-free 検出可能, eval で伸びれば dip
        true = d["TVT"]; raw = d["rawuk"]
        err = true - raw
        ok = np.argsort(s[kn]); oe = np.argsort(s[ev])
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="k", ls=":", lw=1)
        ax.plot(s[kn][ok], err[kn][ok], color="tab:blue", lw=1.3, label="err known(leak-free)")
        ax.plot(s[ev][oe], err[ev][oe], color="tab:red", lw=1.3, label="err eval")
        # eval の線形 dip
        bp, ap = np.polyfit(s[ev], err[ev], 1)
        xx = np.array([0, s[ev].max()])
        ax.plot(xx, ap + bp * xx, color="tab:red", ls="--", lw=1, alpha=.7)
        # known の線形 dip(延長)
        if kn.sum() >= 3 and np.ptp(s[kn]) > 0:
            bk, ak = np.polyfit(s[kn], err[kn], 1)
            ax.plot(xx, ak + bk * xx, color="tab:blue", ls="--", lw=1, alpha=.6)
        r = R.loc[w]
        ax.set_title(f"{w} rawuk={r.rawuk_rmse:.0f} flat={r.flat_rmse:.0f} "
                     f"errDip={r.err_dip:.3f} knownDip={r.err_dip_known:.3f} match={int(r.dip_sign_match)}\n{r.primary}",
                     fontsize=7)
        ax.set_xlabel("s = MD - MD_anchor (ft)"); ax.set_ylabel("err = true - rawUK (ft)")
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle("worst rawUK wells: 予測誤差 err(s)。既知(青)で既に傾く=leak-free検出可能 / eval(赤)で dip 状に発散",
                 fontsize=12, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(HERE / "fig1_rawuk_dip.png", dpi=100); plt.close(fig)
    print(f"[plot] wrote fig1_rawuk_dip.png  ({wids})")


if __name__ == "__main__":
    main()
