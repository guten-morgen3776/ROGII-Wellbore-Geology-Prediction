"""exp196 headroom: crux_transplant の驚きの結果(UK生ドリフト信号の方が優れる)を
in-sample ゲインの偽物でないか *honest*(well単位2-fold)で検証し、
「UKドリフト + 距離適応収縮」が到達できる honest 773 CV(=この地質手法族の真の天井)を測る。

- 各ドリフト信号 D に対し、per-donor-binゲイン k_b を well の半分で fit → 残り半分に適用(2-fold)。
  → in-sample leak を排した honest pooled RMSE。両信号に同一手続き=公平。
- 参考: exp195 実測 9.7766 / UK 実測 10.6217 / persistence 15.9099。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(HERE))
import group_uk as guk
import attribution as at
import crux_transplant as cx

KB = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]


def fold_of(well):
    # 決定的 well→fold (hashは使わず文字コード和の偶奇)
    return sum(ord(ch) for ch in well) % 2


def honest_2fold_perbin(D, R0, dd, wellfold, edges):
    binid = np.digitize(dd, np.array(edges)[1:-1])
    pred = np.empty_like(D)
    for test in (0, 1):
        tr = wellfold != test; te = wellfold == test
        for b in range(len(edges) - 1):
            mtr = tr & (binid == b); mte = te & (binid == b)
            if mte.sum() == 0:
                continue
            if mtr.sum() < 10:
                k = np.sum(D[tr] * R0[tr]) / (np.sum(D[tr] ** 2) + 1e-9)
            else:
                k = np.sum(D[mtr] * R0[mtr]) / (np.sum(D[mtr] ** 2) + 1e-9)
            pred[mte] = k * D[mte]
    return float(np.sqrt(np.mean((pred - R0) ** 2)))


def honest_2fold_global(D, R0, wellfold):
    pred = np.empty_like(D)
    for test in (0, 1):
        tr = wellfold != test; te = wellfold == test
        k = np.sum(D[tr] * R0[tr]) / (np.sum(D[tr] ** 2) + 1e-9)
        pred[te] = k * D[te]
    return float(np.sqrt(np.mean((pred - R0) ** 2)))


def main():
    t0 = time.time()
    print("exp195 生ドリフト(κ=1) ...", flush=True)
    o = at.run195(force_kappa=1.0, want_oof=True)
    df195 = pd.DataFrame(dict(
        key=np.char.add(np.char.add(o["well"].astype(str), "_"), o["row"].astype(str)),
        well=o["well"], D195=o["err"] + o["R0"], R0=o["R0"], dd=o["donor"]))
    print(f"  ({time.time()-t0:.0f}s)  UK 生ドリフト(収縮前) ...", flush=True)
    ref, cloud, clouds = guk.build_reference(cx.TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    sp = dict(mode="augment", k=4, n_aug=1)
    keys, Duk = [], []
    for i, fp in enumerate(cx.TRAIN):
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        out = cx.uk_raw_drift(df, w, ref, cloud, vgm, sp)
        if out is None:
            continue
        dr, kn = out; nev = (~kn).sum()
        keys.append(np.char.add(np.char.add(np.full(nev, w), "_"), np.arange(1, nev + 1).astype(str)))
        Duk.append(dr)
    dfuk = pd.DataFrame(dict(key=np.concatenate(keys), Duk=np.concatenate(Duk)))
    m = df195.merge(dfuk, on="key", how="inner")
    print(f"  整列 {len(m)}  ({time.time()-t0:.0f}s)")

    D195 = m.D195.to_numpy(); Duk = m.Duk.to_numpy(); R0 = m.R0.to_numpy(); dd = m.dd.to_numpy()
    wf = m.well.map(fold_of).to_numpy()

    print("\n" + "=" * 68)
    print("honest(well単位2-fold, in-sample leak無)での各ドリフト信号の到達点")
    print("=" * 68)
    for name, D in [("exp195 ドリフト信号", D195), ("UK ドリフト信号", Duk)]:
        rb = honest_2fold_perbin(D, R0, dd, wf, KB)
        rg = honest_2fold_global(D, R0, wf)
        print(f"  {name:22s}  距離適応ゲイン={rb:.4f}   単一ゲイン={rg:.4f}")
    print("-" * 68)
    print("  実測(deployed): exp195=9.7766  UK=10.6217  persistence=15.9099")
    print("\n解釈:")
    print("  ・UKドリフト信号+距離適応ゲイン が exp195(9.78)より低ければ")
    print("    → UKの地質推定の方が優秀、exp195の優位は収縮較正のみ、かつ UK側に伸び代あり(天井)")
    print(f"\n[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
