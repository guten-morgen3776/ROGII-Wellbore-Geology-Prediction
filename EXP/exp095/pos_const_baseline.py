"""
exp095 追補 — 「pos を定数とみなし Z 変化だけで TVT を推定」ベースラインの honest 精度。

評価ゾーン(TVT_input が NaN)の予測を、773 井プールの RMSE で比較する:
  (a) flat_persist : TVT = last_tvt              … Δpos = ΔZ を仮定(構造がビットに完全追従)
  (b) pos_const    : TVT = last_tvt − (Z − last_Z)… Δpos = 0  を仮定(構造を固定、Z変化を全部TVTに帰属)
  (c) dip_extrap   : TVT = [last_pos + ir·(MD−MD_PS)] − Z … Δpos = ir·ΔMD(既知dipを外挿, GRなし運動モデル)

ir は pf_core と同一: 既知ゾーン末尾30点の median(Δ(TVT+Z)/ΔMD) = median(Δpos/ΔMD)。
集計は公式CVと同じ「全評価点プール RMSE」。flat=15.9099 と一致するかで集計を検算。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp095/pos_const_baseline.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP" / "exp095"


def ir_from_tail(tvt_in, z, md, mask_known, n=30):
    """既知ゾーン末尾n点で median(Δpos/Δmd)。pf_core と同一。"""
    ki = np.where(mask_known)[0]
    if len(ki) < 4:
        return 0.0
    tail = ki[-n:]
    pos_k = tvt_in[tail] + z[tail]
    dpos = np.diff(pos_k)
    dm = np.diff(md[tail])
    m = dm > 0
    if m.sum() < 3:
        return 0.0
    return float(np.median(dpos[m] / dm[m]))


def main():
    MOM = 0.998  # pf_core と同一(rate の momentum)
    files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    # 各手法の (pred-true) を全評価点で貯める
    err = {k: [] for k in ["flat_persist", "pos_const", "dip_extrap", "dip_decay"]}
    nwell = 0
    for f in files:
        df = pd.read_csv(f, usecols=["MD", "Z", "TVT", "TVT_input"])
        md = df["MD"].values.astype(float)
        z = df["Z"].values.astype(float)
        tvt = df["TVT"].values.astype(float)          # 真値
        tin = df["TVT_input"].values.astype(float)    # PSまで既知
        ev = np.isnan(tin)
        kn = ~ev
        if not ev.any() or not kn.any():
            continue
        ps = np.where(kn)[0][-1]
        last_tvt = float(tin[ps])
        last_z = float(z[ps])
        last_pos = last_tvt + last_z
        md_ps = float(md[ps])

        ze = z[ev]
        true = tvt[ev]
        if np.isnan(true).any():
            ok = ~np.isnan(true)
            ze, true = ze[ok], true[ok]
            mde = md[ev][ok]
        else:
            mde = md[ev]
        if len(true) == 0:
            continue

        ir = ir_from_tail(tin, z, md, kn)

        p_flat = np.full_like(true, last_tvt)
        p_posc = last_pos - ze
        p_dip = (last_pos + ir * (mde - md_ps)) - ze

        # dip_decay: PF実機の運動モデル(GRなし)の決定論的平均。
        # rate_k = ir·MOM^k(momentumで減衰), pos_j = last_pos + Σ rate_k·dm_k。
        # GRオフのPFは重み均等→粒子平均=この決定論平均(ノイズは平均0)。
        dm = np.maximum(np.diff(np.concatenate([[md_ps], mde])), 1.0)
        kk = np.arange(1, len(true) + 1)
        pos_j = last_pos + np.cumsum(ir * (MOM ** kk) * dm)
        p_dipdecay = pos_j - ze

        err["flat_persist"].append(p_flat - true)
        err["pos_const"].append(p_posc - true)
        err["dip_extrap"].append(p_dip - true)
        err["dip_decay"].append(p_dipdecay - true)
        nwell += 1

    res = {}
    for k, v in err.items():
        e = np.concatenate(v)
        res[k] = float(np.sqrt(np.mean(e ** 2)))
    npts = sum(len(x) for x in err["flat_persist"])

    print(f"wells={nwell}, pooled eval points={npts}")
    print(f"  (a) flat_persist (Δpos=ΔZ)        = {res['flat_persist']:.4f}  [公式15.9099と一致なら集計OK]")
    print(f"  (b) pos_const    (Δpos=0, Z変化のみ)= {res['pos_const']:.4f}")
    print(f"  (c) dip_extrap   (Δpos=ir·ΔMD 一定) = {res['dip_extrap']:.4f}")
    print(f"  (d) dip_decay    (momentum, GRなし) = {res['dip_decay']:.4f}  [≈ motion-only PF]")

    # ---- 図(参考値も併記)
    ref = {"PF (dip+GR) honest ~11": 11.0, "within床 (exp087) 9.04": 9.04, "MD線形oracle (exp087) 6.70": 6.70}
    labels = ["flat\npersist\n(Δpos=ΔZ)", "pos_const\n(Δpos=0)\nZ変化のみ",
              "dip_extrap\n(一定ir外挿)\nGRなし", "dip_decay\n(momentum)\nGRなし≈運動only"]
    vals = [res["flat_persist"], res["pos_const"], res["dip_extrap"], res["dip_decay"]]
    cols = ["#8a8a8a", "#c0504d", "#4f81bd", "#4f81bd"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    bars = ax.bar(labels, vals, color=cols, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", fontweight="bold", fontsize=12)
    for name, y in ref.items():
        ax.axhline(y, color="#444", lw=1.0, ls="--", alpha=0.6)
        ax.text(2.55, y, name, fontsize=9, va="center", ha="right", color="#333")
    ax.set_ylabel("honest pooled RMSE [ft](773井フル・全評価点)")
    ax.set_title("⑤ 「pos を定数にして Z 変化だけで TVT」はどれくらい当たるか", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_pos_const_baseline.png", dpi=140)
    plt.close(fig)
    print("saved fig5")
    return res


if __name__ == "__main__":
    main()
