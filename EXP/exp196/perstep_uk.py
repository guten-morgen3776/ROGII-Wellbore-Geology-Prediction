"""exp196 per-step transplant: exp195 の本物の収縮(per-step per-donor-bin κ を増分に掛けて cumsum)
を UK 増分にも同形で適用し、honest(well 2-fold)で両信号を公平比較。
per-bin-cumulative が exp195 に不利だった可能性を潰す。κ は線形LSで fit(exp195同型, 非buffered)。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117")); sys.path.insert(0, str(HERE))
import group_uk as guk
import attribution as at
import crux_transplant as cx

KB = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
NBIN = len(KB) - 1


def fold_of(w):
    return sum(ord(c) for c in w) % 2


def build_perwell(df):
    """df: well,row,D(cumulative drift),R0,dd → per-well (Gmat[n,NBIN], R0[n])."""
    out = {}
    for w, g in df.groupby("well"):
        g = g.sort_values("row")
        D = g.D.to_numpy(); R0 = g.R0.to_numpy(); dd = g.dd.to_numpy()
        incr = np.diff(D, prepend=0.0)                 # 増分(anchor基準)
        binid = np.digitize(dd, KB[1:-1])
        G = np.column_stack([np.cumsum(np.where(binid == b, incr, 0.0)) for b in range(NBIN)])
        out[w] = (G, R0, fold_of(w))
    return out


def honest_perstep(perwell):
    # fold ごとに κ を線形LS で fit → 反対 fold に適用
    kap = {}
    for test in (0, 1):
        A = np.zeros((NBIN, NBIN)); y = np.zeros(NBIN)
        for w, (G, R0, f) in perwell.items():
            if f == test:
                continue
            A += G.T @ G; y += G.T @ R0
        kap[test] = np.linalg.solve(A, y)
    errs = []
    for w, (G, R0, f) in perwell.items():
        errs.append(G @ kap[f] - R0)
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2))), {0: kap[0].round(3).tolist(), 1: kap[1].round(3).tolist()}


def main():
    t0 = time.time()
    o = at.run195(force_kappa=1.0, want_oof=True)
    base = pd.DataFrame(dict(
        key=np.char.add(np.char.add(o["well"].astype(str), "_"), o["row"].astype(str)),
        well=o["well"], row=o["row"], D195=o["err"] + o["R0"], R0=o["R0"], dd=o["donor"]))
    print(f"exp195 signal ready ({time.time()-t0:.0f}s); UK ...", flush=True)
    ref, cloud, clouds = guk.build_reference(cx.TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    sp = dict(mode="augment", k=4, n_aug=1)
    keys, Duk = [], []
    for fp in cx.TRAIN:
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        out = cx.uk_raw_drift(df, w, ref, cloud, vgm, sp)
        if out is None:
            continue
        dr, kn = out; nev = (~kn).sum()
        keys.append(np.char.add(np.char.add(np.full(nev, w), "_"), np.arange(1, nev + 1).astype(str)))
        Duk.append(dr)
    dfuk = pd.DataFrame(dict(key=np.concatenate(keys), Duk=np.concatenate(Duk)))
    m = base.merge(dfuk, on="key", how="inner")
    print(f"aligned {len(m)} ({time.time()-t0:.0f}s)")

    print("\n" + "=" * 66)
    print("exp195本物の収縮形(per-step per-donor-bin κ, 線形LS, honest 2-fold)")
    print("=" * 66)
    for name, col in [("exp195 ドリフト信号", "D195"), ("UK ドリフト信号", "Duk")]:
        pw = build_perwell(m.rename(columns={col: "D"})[["well", "row", "D", "R0", "dd"]])
        r, kap = honest_perstep(pw)
        print(f"  {name:22s}  honest pooled={r:.4f}   κ(fold0)={kap[0]}")
    print("-" * 66)
    print("  実測 exp195=9.7766 / UK deployed=10.6217 / persistence=15.9099")
    print(f"\n[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
