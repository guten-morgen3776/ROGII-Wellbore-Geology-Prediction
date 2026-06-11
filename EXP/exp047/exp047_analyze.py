"""
exp047 集計: 擬似testバッチCV の条件間比較・bootstrap CI・図。
入力: exp047_results.json / exp047_perwell_{key}.csv(exp047_peer_aug.py の出力)
出力: exp047_report.txt / fig1_peer_aug.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXPECT_PARITY = 10.641   # exp029 K=4 full CV
EXPECT_FLAT = 15.9099    # exp001 persistence
N_BOOT = 2000

KEYS = {
    "parity": "none_none_b16_s0",
    "spatial_C0": "spatial_none_b16_s0",
    "spatial_C1cmp": "spatial_oracle_b16_s0",
    "spatial_C2cmp": "spatial_levelfree_b16_s0",
    "spatial_C1aug": "spatial_oracle_b16_s0_aug",
    "spatial_C2aug": "spatial_levelfree_b16_s0_aug",
    "spatial_C1g1": "spatial_oracle_b16_s0_aug_g1",
    "spatial_C3g1": "spatial_vraw_b16_s0_aug_g1",
    "spatial_C4g1": "spatial_geomatch_b16_s0_aug_g1",
    "spatial_C4g05": "spatial_geomatch_b16_s0_aug_g0.5",
    "random_C0": "random_none_b16_s0",
    "random_C1cmp": "random_oracle_b16_s0",
    "random_C2cmp": "random_levelfree_b16_s0",
    "random_C1aug": "random_oracle_b16_s0_aug",
    "random_C2aug": "random_levelfree_b16_s0_aug",
    "random_C1g1": "random_oracle_b16_s0_aug_g1",
    "random_C3g1": "random_vraw_b16_s0_aug_g1",
    "random_C4g1": "random_geomatch_b16_s0_aug_g1",
    "random_C4g05": "random_geomatch_b16_s0_aug_g0.5",
}


def boot_delta(dfA, dfB, n_boot=N_BOOT, seed=0):
    """paired bootstrap(井単位リサンプル)で pooled ΔRMSE (B−A) の CI。"""
    a = dfA.set_index("w").sort_index()
    b = dfB.set_index("w").sort_index()
    assert (a.index == b.index).all()
    rng = np.random.default_rng(seed)
    n = len(a)
    sseA = (a.rmse ** 2 * a.n_eval).values; sseB = (b.rmse ** 2 * b.n_eval).values
    ne = a.n_eval.values.astype(float)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = (np.sqrt(sseB[idx].sum() / ne[idx].sum())
                     - np.sqrt(sseA[idx].sum() / ne[idx].sum()))
    point = float(np.sqrt(sseB.sum() / ne.sum()) - np.sqrt(sseA.sum() / ne.sum()))
    return point, float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), \
        float((deltas < 0).mean())


def main():
    res = json.loads((HERE / "exp047_results.json").read_text())
    pw = {}
    for name, key in KEYS.items():
        p = HERE / f"exp047_perwell_{key}.csv"
        if key in res and p.exists():
            pw[name] = pd.read_csv(p)

    lines = ["=" * 96, "exp047 — test-peer 既知ゾーン増強(擬似testバッチCV, full 773)", "=" * 96, ""]

    if "parity" in pw:
        r = res[KEYS["parity"]]
        ok1 = abs(r["pooled_rmse"] - EXPECT_PARITY) < 0.01
        ok2 = abs(r["pooled_rmse_flat"] - EXPECT_FLAT) < 0.01
        lines += [f"【R0 パリティ】 pooled={r['pooled_rmse']:.4f} (期待{EXPECT_PARITY}) "
                  f"{'OK' if ok1 else '★不一致'}   flat={r['pooled_rmse_flat']:.4f} "
                  f"(期待{EXPECT_FLAT}) {'OK' if ok2 else '★不一致'}", ""]

    lines.append(f"{'条件':<16}{'pooled':>9}{'井median':>10}{'peer近傍内':>11}")
    for name in KEYS:
        if name in pw:
            r = res[KEYS[name]]
            lines.append(f"{name:<16}{r['pooled_rmse']:>9.4f}{r['per_well_median']:>10.4f}"
                         f"{r['wells_with_peer_in_k']:>7}/{r['n_wells']}")
    lines.append("")

    pairs = [
        ("spatial_C0", "spatial_C1cmp", "spatial: oracle compete−C0(v1 押し出し害)"),
        ("spatial_C0", "spatial_C1aug", "spatial: oracle augment−C0(★キルテスト)"),
        ("spatial_C0", "spatial_C2aug", "spatial: levelfree augment−C0(Route A 校正版)"),
        ("spatial_C0", "spatial_C1g1", "spatial: oracle aug+gate−C0(上限)"),
        ("spatial_C0", "spatial_C3g1", "spatial: ★vraw aug+gate−C0(デプロイ形)"),
        ("spatial_C1g1", "spatial_C3g1", "spatial: vraw−oracle(レベル情報の価値)"),
        ("spatial_C0", "spatial_C4g1", "spatial: ★geomatch aug+gate1.0−C0(Route B)"),
        ("spatial_C0", "spatial_C4g05", "spatial: ★geomatch aug+gate0.5−C0(デプロイ推奨)"),
        ("spatial_C1g1", "spatial_C4g1", "spatial: geomatch−oracle(復元劣化分)"),
        ("random_C0", "random_C1aug", "random: oracle augment−C0(ゲート無し害)"),
        ("random_C0", "random_C1g1", "random: oracle aug+gate−C0"),
        ("random_C0", "random_C3g1", "random: vraw aug+gate−C0"),
        ("random_C0", "random_C4g1", "random: geomatch aug+gate1.0−C0"),
        ("random_C0", "random_C4g05", "random: ★geomatch aug+gate0.5−C0(無害性)"),
    ]
    lines.append("【paired ΔpooledRMSE(井単位 bootstrap 95%CI, −=改善)】")
    for a, b, label in pairs:
        if a in pw and b in pw:
            pt, lo, hi, pneg = boot_delta(pw[a], pw[b])
            lines.append(f"  {label:<44} Δ={pt:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  P(Δ<0)={pneg:.3f}")
    lines.append("")

    mech_key = next((k for k in ("spatial_C4g05", "spatial_C4g1", "spatial_C1aug")
                     if k in pw), None)
    if "spatial_C0" in pw and mech_key:
        a = pw["spatial_C0"].set_index("w"); b = pw[mech_key].set_index("w")
        m = a[["rmse"]].join(b, rsuffix="_1")
        m["d_rmse"] = m.rmse_1 - m.rmse
        m["peer_closer"] = m.d_nn_peer < m.d_nn_train
        lines.append(f"【機構】(spatial, {mech_key}−C0 per-well Δrmse)")
        g = m.groupby("peer_closer")["d_rmse"].agg(["count", "mean", "median"]).round(3)
        lines.append("peer が train 最近傍より近い井か:")
        lines.append(g.to_string())
        ratio = m.d_nn_train / np.maximum(m.d_nn_peer, 1.0)
        for lab, msk in [("peer>=2倍近い", ratio >= 2), ("1〜2倍", (ratio >= 1) & (ratio < 2)),
                         ("peerの方が遠い", ratio < 1)]:
            sub = m[msk]
            if len(sub):
                lines.append(f"  {lab:<14} n={len(sub):3d}  Δrmse mean={sub.d_rmse.mean():+.3f} "
                             f"median={sub.d_rmse.median():+.3f}")
        lines.append("")

    report = "\n".join(lines)
    (HERE / "exp047_report.txt").write_text(report)
    print(report)

    # --- 図 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    show = [n for n in KEYS if n != "parity" and n in pw]
    vals = [res[KEYS[n]]["pooled_rmse"] for n in show]
    colors = ["#888888" if n.endswith("C0") else
              "#f4a6a6" if "C1cmp" in n else "#a6c8f4" if "C2cmp" in n else
              "#d62728" if "C1aug" in n else "#1f77b4" for n in show]
    ax.bar(range(len(show)), vals, color=colors)
    ax.axhline(EXPECT_PARITY, ls="--", c="k", lw=1, label=f"全参照(exp029)={EXPECT_PARITY}")
    ax.axhline(EXPECT_FLAT, ls=":", c="g", lw=1, label=f"flat persistence={EXPECT_FLAT}")
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels([n.replace("_", "\n") for n in show], fontsize=8)
    ax.set_ylabel("pooled RMSE (ft)")
    ax.set_title("擬似testバッチCV: C0=peerなし / C1=oracle / C2=levelfree\n(cmp=compete v1, aug=augment v2)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax.legend(fontsize=8)

    ax = axes[1]
    if "spatial_C0" in pw and mech_key:
        a = pw["spatial_C0"].set_index("w"); b = pw[mech_key].set_index("w")
        m = a[["rmse"]].join(b, rsuffix="_1")
        x = np.log10(np.maximum(m.d_nn_train / np.maximum(m.d_nn_peer, 1.0), 1e-3))
        ax.scatter(x, m.rmse_1 - m.rmse, s=10, alpha=0.5)
        ax.axhline(0, c="k", lw=0.8); ax.axvline(0, c="k", lw=0.8, ls=":")
        ax.set_xlabel("log10( train最近傍距離 / peer最近傍距離 )  (右ほど peer が近い)")
        ax.set_ylabel(f"Δrmse ({mech_key}−C0, −=改善)")
        ax.set_title("spatial: peer の近さと利得(per-well)")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_peer_aug.png", dpi=130)
    print("[exp047] saved -> exp047_report.txt, fig1_peer_aug.png")


if __name__ == "__main__":
    main()
