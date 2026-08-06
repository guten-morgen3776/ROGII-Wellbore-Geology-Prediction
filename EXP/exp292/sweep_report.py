#!/usr/bin/env python3
"""exp292 STEP0c — スイープ結果の集計と作図(§5B-4 の判定表に接続する)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"


def load(p):
    if not p.exists():
        return None, {}
    d = json.loads(p.read_text())
    return d.pop("_meta", {}), d


def split_axes(d):
    A = {k: v for k, v in d.items() if k.startswith("A_")}
    B = {k: v for k, v in d.items() if k.startswith("B_")}
    return A, B


def agg_axisB(B, key):
    """サイズごとに draw を集約して (size, mean, sd, n) を返す."""
    by = {}
    for k, v in B.items():
        by.setdefault(v["n_cols"], []).append(v[key])
    out = []
    for s in sorted(by):
        a = np.array(by[s], float)
        out.append((s, a.mean(), a.std(ddof=1) if len(a) > 1 else np.nan, len(a)))
    return np.array(out, float) if out else np.zeros((0, 4))


def report(name, meta, d, k_sa, k_bl, k_w):
    if not d:
        print(f"\n===== {name}: 結果なし =====")
        return None
    A, B = split_axes(d)
    print(f"\n===== {name} =====  meta={ {kk: (round(vv,4) if isinstance(vv,float) else vv) for kk,vv in meta.items()} }")
    print(f"{'構成':13s} {'p':>4s} {'standalone':>11s} {'blendΔ':>9s} {'w_new':>7s} "
          f"{'ρ(modelb)':>10s} {'ρ(sdf)':>8s}")
    for k in sorted(d, key=lambda x: (x[0], -d[x]["n_cols"])):
        v = d[k]
        print(f"{k:13s} {v['n_cols']:4d} {v[k_sa]:11.4f} {v[k_bl]:+9.4f} {v[k_w]:7.3f} "
              f"{v['rho_level']['modelb']:10.3f} {v['rho_level']['sdf']:8.3f}")

    # 軸B の形状(サイズ別集約)
    if B:
        print("\n  -- 軸B(ランダム)サイズ別 --")
        sa = agg_axisB(B, k_sa)
        bl = agg_axisB(B, k_bl)
        for (s, m, sd, n), (_, mb, sdb, _) in zip(sa, bl):
            print(f"    p={int(s):3d}  standalone {m:.4f}±{0 if np.isnan(sd) else sd:.4f}  "
                  f"blendΔ {mb:+.4f}±{0 if np.isnan(sdb) else sdb:.4f}  (n={int(n)})")
    return A, B


def main() -> int:
    mr, dr = load(ART / "sweep_ridge_s4.json")
    mt, dt = load(ART / "sweep_tabm_probe_f0.json")

    rr = report("Ridge(5fold honest, stride4)", mr, dr, "standalone", "blend5_delta", "weight_new")
    tt = report("TabM(fold0 probe, stride6, epoch固定)", mt, dt, "standalone_fold",
                "blend_proxy_delta", "weight_new")

    # ---- 作図
    panels = [(rr, dr, "Ridge", "standalone", "blend5_delta"),
              (tt, dt, "TabM(probe)", "standalone_fold", "blend_proxy_delta")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for row, (res, d, title, k_sa, k_bl) in enumerate(panels):
        if res is None:
            for c in range(3):
                axes[row, c].text(.5, .5, f"{title}: 未実行", ha="center", va="center")
                axes[row, c].set_axis_off()
            continue
        A, B = res
        for col, (key, lab) in enumerate([(k_sa, "standalone RMSE (ft)"),
                                          (k_bl, "blend Δ (ft, 負が改善)"),
                                          ("rho", "ρ_level (vs ModelB)")]):
            ax = axes[row, col]
            if key == "rho":
                ga = [(v["n_cols"], v["rho_level"]["modelb"]) for v in A.values()]
                gb = [(v["n_cols"], v["rho_level"]["modelb"]) for v in B.values()]
            else:
                ga = [(v["n_cols"], v[key]) for v in A.values()]
                gb = [(v["n_cols"], v[key]) for v in B.values()]
            if gb:
                gb = np.array(sorted(gb), float)
                ax.scatter(gb[:, 0], gb[:, 1], s=42, alpha=.75, color="#2b6cb0",
                           label="軸B: ランダム部分集合", zorder=3)
                # サイズ別平均を線で
                by = {}
                for s, y in gb:
                    by.setdefault(s, []).append(y)
                xs = sorted(by)
                ax.plot(xs, [np.mean(by[s]) for s in xs], color="#2b6cb0", lw=1.6, alpha=.6, zorder=2)
            if ga:
                ga = np.array(sorted(ga), float)
                ax.scatter(ga[:, 0], ga[:, 1], s=90, marker="D", color="#c53030",
                           label="軸A: exp282 入れ子(LGBM由来)", zorder=4)
            if key == k_bl:
                ax.axhline(0, color="k", lw=.8, ls="--")
                ax.axhline(-0.0132, color="gray", lw=.8, ls=":", label="MDE 0.0132")
            ax.set_xlabel("特徴量数 p")
            ax.set_ylabel(lab)
            ax.set_title(f"{title} — {lab.split(' (')[0]}")
            ax.grid(alpha=.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("exp292 §5B 特徴量数スイープ — 終点は (standalone, blend Δ, ρ_level) の3つ組", fontsize=13)
    fig.tight_layout()
    out = E / "exp292_sweep_ncols.png"
    fig.savefig(out, dpi=130)
    print(f"\n[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
