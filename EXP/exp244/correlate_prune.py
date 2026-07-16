#!/usr/bin/env python3
"""exp244: 特徴削減後の full249(=full249p) OOF と既存アームの誤差相関 + blend gain。

exp242/correlate.py と同じアーム集合・同じ指標(per-point / per-well LEVEL Pearson,
2-arm convex blend gain)で、full249(K=249) と full249p(最良 K) の両方を並べて
「剪定で誤差相関・blend 価値が変わるか」を見る。

使い方:
  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp244/correlate_prune.py --k <最良K>   # 省略時は sweep で rmse 最小の K
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p); plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name(); break

REPO = Path(__file__).resolve().parents[2]
SWEEP = REPO / "EXP" / "exp244" / "artifacts" / "sweep"
FIG = REPO / "EXP" / "exp244"

# exp242/correlate.py の load_arms を流用
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=0, help="0=sweep で rmse 最小の K を自動選択")
    args = ap.parse_args()

    well, target, arms = load_arms()  # arms['full249'] = K249 出荷 OOF(exp242 で保存済)
    N = len(target)

    # pruned OOF を読み込む
    z = np.load(SWEEP / "oof_prune.npz", allow_pickle=True)
    zwell = z["well"].astype(str)
    assert np.array_equal(zwell, well), "prune OOF の well 順が canonical と不一致"
    sweep = pd.read_csv(SWEEP / "prune_sweep.csv")
    K = args.k or int(sweep.loc[sweep["rmse"].idxmin(), "K"])
    key = f"oof_K{K}"
    assert key in z.files, f"{key} が oof_prune.npz に無い。ある K: {[c for c in z.files if c.startswith('oof_K')]}"
    arms["full249p"] = z[key].astype(np.float64)
    print(f"pruned arm = full249p (K={K}), sweep rmse={float(sweep.loc[sweep['K']==K,'rmse'].iloc[0]):.4f}", flush=True)

    # full249p を full249 の隣に並べる
    names = ["full249", "full249p"] + [k for k in arms if k not in ("full249", "full249p")]

    print("\n=== standalone pooled RMSE (drift 空間) ===")
    for k in names:
        print(f"  {k:16s} {rmse(arms[k], target):7.4f}")

    err = {k: arms[k] - target for k in names}
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl_err = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}

    def corr_mat(vecs, method):
        M = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                M[i, j] = (np.corrcoef(vecs[a], vecs[b])[0, 1] if method == "pearson"
                           else spearmanr(vecs[a], vecs[b]).statistic)
        return pd.DataFrame(M, index=names, columns=names)

    pp_p = corr_mat(err, "pearson")
    lv_p = corr_mat(lvl_err, "pearson")
    print("\n=== per-well LEVEL 誤差 Pearson corr ===")
    cmp = pd.DataFrame({"vs_full249": lv_p["full249"].round(3), "vs_full249p": lv_p["full249p"].round(3)})
    print(cmp.to_string())

    (SWEEP / "errcorr_level_pearson.csv").write_text(lv_p.round(4).to_csv())
    (SWEEP / "errcorr_perpoint_pearson.csv").write_text(pp_p.round(4).to_csv())

    # blend gain: full249 / full249p を各アームと 2-arm convex blend
    def blend(a, b, steps=201):
        ws = np.linspace(0, 1, steps)
        rs = [rmse(w * arms[a] + (1 - w) * arms[b], target) for w in ws]
        k = int(np.argmin(rs))
        return ws[k], rs[k], rmse(arms[a], target), rmse(arms[b], target)

    print("\n=== 2-arm convex blend gain (full249 vs full249p) ===")
    rows = []
    for base_arm in ["full249", "full249p"]:
        for partner in ["cb", "warp", "cnn", "pf", "uk", "cseg", "hmm"] if "hmm" in arms else ["cb", "warp", "cnn", "pf", "uk", "cseg"]:
            if partner not in arms:
                continue
            w, best, ra, rb = blend(base_arm, partner)
            single = min(ra, rb)
            rows.append({"base": base_arm, "partner": partner, "w_base": round(w, 3),
                         "blend": round(best, 4), "best_single": round(single, 4),
                         "gain": round(best - single, 4)})
            print(f"  {base_arm:9s}+{partner:6s}: w={w:.2f} blend={best:.4f} single={single:.4f} gain={best-single:+.4f}")
    pd.DataFrame(rows).to_csv(SWEEP / "blend_gain_prune.csv", index=False)

    # 図: level 誤差相関ヒートマップ(full249 と full249p を並べた版)
    plt.figure(figsize=(8.5, 7))
    im = plt.imshow(lv_p.values, vmin=0, vmax=1, cmap="RdYlGn_r")
    plt.colorbar(im, label="per-well LEVEL 誤差 Pearson")
    plt.xticks(range(len(names)), names, rotation=45, ha="right")
    plt.yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            plt.text(j, i, f"{lv_p.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title(f"exp244: 剪定前後の誤差相関 (per-well LEVEL)\nfull249(K249) vs full249p(K{K})")
    plt.tight_layout(); plt.savefig(FIG / "exp244_errcorr_level.png", dpi=130); plt.close()
    print(f"\nsaved csv + fig to {FIG}", flush=True)


if __name__ == "__main__":
    main()
