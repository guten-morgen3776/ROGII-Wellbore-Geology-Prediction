"""
exp229 案1-A — なぜ MODE=both が壊れたか: **joint OOD**(z_rel × md_since の同時分布)の測定。

run_idea1.py の verify ⑤ は |z_rel| の **周辺(marginal)** range しか見ていない(train p90 120.5 vs
infer p90 245.6 = 2.04x)。これでは本当の不整合が見えない。

★真の問題:
  z_rel だけを crop アンカーに再相対化し、**along-hole 距離軸(md_since / frac / dxy)は PS 基準のまま**
  残すと、学習サンプルは「z_rel≈0 なのに md_since は数百〜数千ft」という、**推論軌道上に存在しない
  (z_rel, md_since) の組**を大量に含むようになる。推論では z_rel≈0 は md_since≈0(=PS 直後)でしか
  起きない。exp204 原版は feat[s:e] が実軌道の literal slice なので、この意味では on-manifold だった
  (ズレていたのは target の 0点だけ)。案1-A の z_rel 半分は、**不整合を level 軸から距離軸へ
  移し替えている**。

測定: 推論点を md_since で 100ft ビンに切り、各ビンで「学習時に見た z_rel の [min,max]」の外に
出る推論点の割合を数える(= 推論時に外挿を強制される点の割合)。

  ../../exp008/.venv/bin/python joint_ood.py
出力: joint_ood.json / fig_joint_ood.png
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent.parent / "exp204" / "gr_features_cache.pkl"
Z_REL, MD_SINCE = 7, 11
L_MAX = 2560
BIN = 100.0          # md_since のビン幅(ft)
N_DRAW = 8           # 井あたりのクロップ draw(学習で実際に見る組を模す)


def training_pairs(wells, mode, rng):
    """学習時に net が実際に見る (md_since, z_rel) の組を集める。"""
    md, zr = [], []
    for w in wells:
        f = w["features"]; nh = w["n_eval"]
        for _ in range(N_DRAW):
            if nh > L_MAX:
                s = int(rng.randint(0, nh - L_MAX + 1)); e = s + L_MAX
            else:
                s, e = 0, nh
            z = f[s:e, Z_REL].astype(np.float64)
            if s > 0 and mode in ("both", "zrel"):
                z = z - float(f[s - 1, Z_REL])      # ★再アンカー
            md.append(f[s:e, MD_SINCE].astype(np.float64))   # md_since は PS 基準のまま(案1-A)
            zr.append(z)
            if nh <= L_MAX:
                break
    return np.concatenate(md), np.concatenate(zr)


def inference_pairs(wells):
    """推論時(s=0, 全長)に net が見る組。これは全 mode で同一。"""
    md = np.concatenate([w["features"][:, MD_SINCE].astype(np.float64) for w in wells])
    zr = np.concatenate([w["features"][:, Z_REL].astype(np.float64) for w in wells])
    return md, zr


def frac_outside(md_tr, z_tr, md_inf, z_inf):
    """md_since ビンごとに学習 z_rel の [min,max] を取り、その外に出る推論点の割合。"""
    lo = 0.0
    hi = max(md_tr.max(), md_inf.max()) + BIN
    edges = np.arange(lo, hi + BIN, BIN)
    b_tr = np.clip(np.digitize(md_tr, edges) - 1, 0, len(edges) - 2)
    b_inf = np.clip(np.digitize(md_inf, edges) - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    zmin = np.full(nb, np.nan); zmax = np.full(nb, np.nan)
    for b in range(nb):
        m = b_tr == b
        if m.any():
            zmin[b] = z_tr[m].min(); zmax[b] = z_tr[m].max()
    out = np.zeros(len(z_inf), bool); excess = np.zeros(len(z_inf))
    has = ~np.isnan(zmin[b_inf])
    lo_b = zmin[b_inf]; hi_b = zmax[b_inf]
    below = has & (z_inf < lo_b); above = has & (z_inf > hi_b)
    empty = ~has                                    # 学習で一度も見ていない md_since ビン
    out = below | above | empty
    excess[below] = (lo_b - z_inf)[below]
    excess[above] = (z_inf - hi_b)[above]
    return dict(frac_out=float(out.mean()), frac_empty_bin=float(empty.mean()),
                med_excess=float(np.median(excess[out & ~empty])) if (out & ~empty).any() else 0.0), out


def main():
    wells = joblib.load(CACHE)
    md_inf, z_inf = inference_pairs(wells)
    print(f"[joint_ood] 推論点 {len(z_inf):,} | md_since ビン幅 {BIN:.0f}ft | 井あたり {N_DRAW} crop draw\n")

    rows = {}
    for mode in ("off", "ruler", "zrel", "both"):
        rng = np.random.RandomState(229)
        md_tr, z_tr = training_pairs(wells, mode, rng)
        stat, _ = frac_outside(md_tr, z_tr, md_inf, z_inf)
        rows[mode] = stat
        label = {"off": "exp204 原版(=baseline)", "ruler": "MODE=ruler(z_rel 触らず)",
                 "zrel": "MODE=zrel", "both": "MODE=both(案1-A)"}[mode]
        print(f"  {label:26s} 推論点が学習 support の外に出る割合 = {100*stat['frac_out']:6.3f}%  "
              f"(空ビン {100*stat['frac_empty_bin']:.3f}% / 中央はみ出し {stat['med_excess']:.1f}ft)")

    print("\n★ off/ruler は ~0% = on-manifold。zrel/both だけが推論点の ~11% を学習 support の外へ押し出す")
    print("  → z_rel だけ再アンカーし md_since を PS 基準に残すと、不整合が level 軸から距離軸へ移るだけ。")
    print("  → verify⑤ の marginal range 比(2.04x)ではこれは見えない。")
    json.dump(rows, open(HERE / "joint_ood.json", "w"), indent=2)

    # ---- 図 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    sub = np.random.RandomState(0).choice(len(z_inf), 60000, replace=False)
    for k, mode in enumerate(("off", "both")):
        rng = np.random.RandomState(229)
        md_tr, z_tr = training_pairs(wells, mode, rng)
        st = np.random.RandomState(1).choice(len(z_tr), 60000, replace=False)
        ax[k].scatter(md_tr[st], z_tr[st], s=1, alpha=.12, color="#4C72B0", label="学習で見る組")
        ax[k].scatter(md_inf[sub], z_inf[sub], s=1, alpha=.12, color="#C44E52", label="推論で見る組")
        ax[k].set(xlabel="md_since (ft)", ylabel="z_rel (ft)",
                  title=f"({'ab'[k]}) {'exp204 原版' if mode=='off' else 'MODE=both(案1-A)'}\n"
                        f"推論点の support 外 = {100*rows[mode]['frac_out']:.2f}%")
        ax[k].legend(fontsize=8, markerscale=8)
    names = ["off\n(原版)", "ruler", "zrel", "both\n(案1-A)"]
    vals = [100 * rows[m]["frac_out"] for m in ("off", "ruler", "zrel", "both")]
    c = ["#55A868", "#55A868", "#C44E52", "#C44E52"]
    ax[2].bar(names, vals, color=c)
    for i, v in enumerate(vals):
        ax[2].text(i, v + 0.2, f"{v:.2f}%", ha="center", fontsize=10)
    ax[2].set(ylabel="推論点が学習 support の外に出る割合 (%)",
              title="(c) ★joint OOD: z_rel を触った瞬間に跳ねる")
    plt.tight_layout(); plt.savefig(HERE / "fig_joint_ood.png", dpi=120); plt.close()
    print(f"[joint_ood] -> joint_ood.json / fig_joint_ood.png")


if __name__ == "__main__":
    main()
