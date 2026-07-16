#!/usr/bin/env python3
"""exp248: 各 variant の LB 転移予測(exp247 で検証済の best-level-52 代理)+ 推定LB。

exp247 で「best-level 52井(=full249-favorable=public 52 代理)の pooled RMSE 変化」が
実測 LB 変化とほぼ一致することを検証済(UPF: 代理+0.32 ≈ 実測+0.38)。
本スクリプトは同じ predictor を各 variant に適用:
  est_LB(variant) = full249_LB(7.093) + [best52_pooled(variant) − best52_pooled(full249)]
best-level 井は full249(exp242 OOF)の井別 level 誤差で定義(exp247 と同一)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]
F249 = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
V = np.load(REPO / "EXP/exp248/artifacts/oof_variants.npz", allow_pickle=True)
ART = REPO / "EXP/exp248/artifacts"
FULL249_LB = 7.093   # yiyu 整合監査(§2.5)。exp247 で代理 predictor の anchor に使用


def rmse(x):
    return float(np.sqrt(np.mean(x ** 2)))


def pooled_sub(pred, tgt, n_per, mask_wells, well_ix):
    m = np.isin(well_ix, mask_wells)
    return rmse(pred[m] - tgt[m])


def main():
    well = F249["well"].astype(str)
    tgt = F249["target"].astype(np.float64)
    f249 = F249["oof"].astype(np.float64)

    # 井別 full249 level 誤差
    dfw = pd.DataFrame({"well": well, "f249": f249, "t": tgt})
    g = dfw.groupby("well", sort=False)
    abslvl = (g["f249"].mean() - g["t"].mean()).abs()
    order_best = abslvl.sort_values().index.to_numpy()   # level 良い順

    variants = [k[4:] for k in V.files if k.startswith("oof_")]
    preds = {v: V[f"oof_{v}"].astype(np.float64) for v in variants}
    preds["full249"] = f249

    def pooled_on(pred, wells):
        m = dfw["well"].isin(set(wells)).to_numpy()
        return rmse(pred[m] - tgt[m])

    ks = [52, 100, 200, 400]
    rows = []
    print("=== variant 全体CV + best-level-k 代理 + 推定LB ===")
    base52 = pooled_on(f249, order_best[:52])
    for v in ["full249"] + variants:
        p = preds[v]
        full = rmse(p - tgt)
        row = {"variant": v, "cv_full": round(full, 4)}
        for k in ks:
            row[f"best{k}"] = round(pooled_on(p, order_best[:k]), 4)
        # worst tail
        row["worst200"] = round(pooled_on(p, order_best[-200:]), 4)
        row["est_LB"] = round(FULL249_LB + (row["best52"] - base52), 3)
        rows.append(row)
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    R.to_csv(ART / "transfer_est_lb.csv", index=False)

    # 図: 全体CV vs 推定LB / best-level-k
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    order = ["full249"] + variants
    cvv = [R[R.variant == v]["cv_full"].iloc[0] for v in order]
    lbv = [R[R.variant == v]["est_LB"].iloc[0] for v in order]
    x = np.arange(len(order)); w = 0.36
    ax[0].bar(x - w/2, cvv, w, label="honest CV(全773)", color="#4C72B0")
    ax[0].bar(x + w/2, lbv, w, label="推定 public LB(best52代理)", color="#C44E52")
    ax[0].axhline(FULL249_LB, color="gray", ls=":", label=f"full249 LB {FULL249_LB}")
    ax[0].set_xticks(x); ax[0].set_xticklabels(order, rotation=20)
    ax[0].set_title("exp248: level特徴追加の CV vs 推定LB")
    ax[0].set_ylabel("RMSE / LB (ft)"); ax[0].legend(fontsize=8)
    for i, (c, l) in enumerate(zip(cvv, lbv)):
        ax[0].text(i - w/2, c + 0.02, f"{c:.3f}", ha="center", fontsize=7)
        ax[0].text(i + w/2, l + 0.02, f"{l:.3f}", ha="center", fontsize=7, color="#C44E52")

    for v in order:
        ax[1].plot(ks, [R[R.variant == v][f"best{k}"].iloc[0] for k in ks], marker="o", label=v)
    ax[1].set_title("best-level k 井 pooled RMSE(左=public52代理)\n下ほど転移良")
    ax[1].set_xlabel("full249 level 良い井 上位 k"); ax[1].set_ylabel("pooled RMSE"); ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPO / "EXP/exp248/exp248_transfer.png", dpi=110)
    print("saved exp248_transfer.png")


if __name__ == "__main__":
    main()
