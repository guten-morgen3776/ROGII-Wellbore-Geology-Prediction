"""
exp021 — Part B analysis: paired comparison of each estimator vs the exp004 plane.

Pooled RMSE can be dominated by a handful of wells, so we also report the PAIRED
per-well signal (same wells, same eval points) and a well-level bootstrap of the
pooled RMSE difference -> is any gain real or noise?
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ["plane", "UK", "UKa", "OK", "OKa"]


def load(m):
    d = np.load(HERE / f"cv_{m}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def per_well_blocks(d):
    """split concatenated pred/true/flat into per-well blocks (sorted by wid)."""
    lens = d["lens"]; idx = np.cumsum(lens)[:-1]
    return (np.split(d["pred"], idx), np.split(d["true"], idx),
            np.split(d["flat"], idx), d["wids"])


def pooled(pred_blocks, true_blocks, sel):
    p = np.concatenate([pred_blocks[i] for i in sel])
    t = np.concatenate([true_blocks[i] for i in sel])
    return np.sqrt(np.mean((p - t) ** 2))


def main():
    data = {}
    for m in MODELS:
        try:
            data[m] = load(m)
        except FileNotFoundError:
            print(f"(missing cv_{m}.npz — skip)")
    base = data["plane"]
    pb, tb, fb, wb = per_well_blocks(base)
    nW = len(wb)
    print(f"wells={nW}  eval_points={sum(len(b) for b in pb):,}")
    print(f"flat pooled = {pooled(fb, tb, range(nW)):.4f}   "
          f"exp004(full-cloud)=12.2919\n")

    print(f"{'model':5s} {'pooled':>8s} {'d_vs_plane':>10s} {'pwmed':>7s} "
          f"{'better/worse vs plane':>22s} {'boot95% d_pooled':>20s}")
    rng = np.random.default_rng(0)
    B = 2000
    base_pooled = pooled(pb, tb, range(nW))
    for m in MODELS:
        d = data[m]
        pblk, tblk, _, wid = per_well_blocks(d)
        assert list(wid) == list(wb), f"{m} wid order mismatch"
        pl = pooled(pblk, tblk, range(nW))
        pw = d["perwell"]; pw0 = base["perwell"]
        better = int(np.sum(pw < pw0 - 1e-9)); worse = int(np.sum(pw > pw0 + 1e-9))
        pwmed = float(np.median(pw))
        # paired well bootstrap of pooled difference (m - plane)
        diffs = []
        for _ in range(B):
            sel = rng.integers(0, nW, nW)
            diffs.append(pooled(pblk, tblk, sel) - pooled(pb, tb, sel))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        tag = ""
        if m != "plane":
            tag = f"[{lo:+.3f},{hi:+.3f}]"
        print(f"{m:5s} {pl:8.4f} {pl-base_pooled:+10.4f} {pwmed:7.4f} "
              f"{better:>9d}/{worse:<11d} {tag:>20s}")

    # where does UK help? bucket wells by how bad the plane was
    print("\n[where UK helps] per-well RMSE delta (UK - plane), bucketed by plane RMSE:")
    uk = data["UK"]["perwell"]; pl0 = base["perwell"]
    order = np.argsort(pl0)
    for name, sl in [("best 1/3 (plane ok)", order[:nW//3]),
                     ("mid 1/3", order[nW//3:2*nW//3]),
                     ("worst 1/3 (plane bad)", order[2*nW//3:])]:
        dd = uk[sl] - pl0[sl]
        print(f"   {name:24s} median_d={np.median(dd):+.3f}  mean_d={np.mean(dd):+.3f}  "
              f"plane_rmse_median={np.median(pl0[sl]):.2f}")

    # anisotropy effect: UKa - UK
    if "UKa" in data:
        da = data["UKa"]["perwell"] - data["UK"]["perwell"]
        print(f"\n[anisotropy] UKa - UK : per-well median_d={np.median(da):+.4f} "
              f"mean_d={np.mean(da):+.4f}  pooled_d="
              f"{pooled(*per_well_blocks(data['UKa'])[:2], range(nW)) - pooled(*per_well_blocks(data['UK'])[:2], range(nW)):+.4f}")


if __name__ == "__main__":
    main()
