#!/usr/bin/env python3
"""exp276 STEP3 — geo-fold 揃え ModelB(geo_v4/v5base/v5/v5na)の 2×2 を評価。

全て 773井 honest OOF・geo_kmeans fold・drift 空間 pooled RMSE。exp269 eval_v5.py と同じ
井単位ペア bootstrap(n=10000, seed=20260723)で ⑦d 効果と交互作用の CI/P を出す。
★comparable なのは geo 空間内(exp269 の 6.79/6.60 とは fold が違うので並べない)。
比較の棒 = geo 線形ブレンド(exp275: round 6.8073 / opt 6.8017 / misaligned 6.7947)と geo アンカー(6.8087)。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa

SEED, NBOOT = 20260723, 10000
VAR = {"geo_v4": "exp249 / no sdf", "geo_v5base": "exp265 / no sdf",
       "geo_v5": "exp265 / +sdf ⑦d", "geo_v5na": "exp249 / +sdf ⑦d"}
GEO_LINEAR = {"exp275 round(.35/.05/.15/.45)": 6.8073, "exp275 opt": 6.8017,
              "exp275 misaligned(exp265W)": 6.7947, "geo anchor exp265(凍結W)": 6.8087}


def level_swing(pred, y, well):
    import pandas as pd
    w = pd.DataFrame({"w": well, "p": pred, "t": y})
    m = w.groupby("w", sort=False)[["p", "t"]].transform("mean")
    lv = rmse(m["p"].to_numpy(), m["t"].to_numpy())
    sw = rmse((w["p"] - m["p"]).to_numpy(), (w["t"] - m["t"]).to_numpy())
    return lv, sw


def main():
    well, target, _ = load_arms()
    N = len(target)
    fm = json.load(open(HERE / "foldmap_geo.json"))["fold_of"]
    row_fold = np.array([fm[w] for w in well], np.int64)

    oof = {v: np.load(HERE / "artifacts" / "modelb" / v / "oof.npy").astype(np.float64) for v in VAR}
    for v in oof:
        assert oof[v].shape == target.shape, f"{v} rows mismatch"

    print(f"N={N:,} wells={len(np.unique(well))}  flat persistence={rmse(np.zeros(N),target):.4f}")
    print("\n=== 各 variant pooled 773 CV (geo_kmeans fold) ===")
    res = {}
    for v in VAR:
        cv = rmse(oof[v], target); lv, sw = level_swing(oof[v], target, well)
        res[v] = cv
        print(f"  {v:11s} [{VAR[v]:16s}] CV={cv:.4f}  level={lv:.4f} swing={sw:.4f}")
        print(f"    fold別: " + " ".join(f"{f}:{rmse(oof[v][row_fold==f], target[row_fold==f]):.3f}" for f in range(5)))

    print("\n=== geo 空間の 2×2(絶対 pooled)===")
    print(f"  ⑦d @ exp265 (v5 − v5base)  = {res['geo_v5']-res['geo_v5base']:+.4f}")
    print(f"  ⑦d @ exp249 (v5na − v4)    = {res['geo_v5na']-res['geo_v4']:+.4f}")
    print(f"  anchor  (v5base − v4)      = {res['geo_v5base']-res['geo_v4']:+.4f}")
    print(f"  交互作用 = (v5−v5base)−(v5na−v4) = {(res['geo_v5']-res['geo_v5base'])-(res['geo_v5na']-res['geo_v4']):+.4f}")

    # 井単位ペア bootstrap(SSE を井で resample)
    import pandas as pd
    wu, inv = np.unique(well, return_inverse=True)
    W = len(wu); nrw = np.bincount(inv).astype(float)
    def sse(v): return np.bincount(inv, weights=(oof[v]-target)**2)
    S = {v: sse(v) for v in VAR}
    def boot_delta(a, b):  # pooled RMSE(a) - pooled RMSE(b), 井 resample
        rng = np.random.default_rng(SEED)
        out = np.empty(NBOOT)
        for i in range(NBOOT):
            pick = rng.integers(0, W, W)
            n = nrw[pick].sum()
            out[i] = np.sqrt(S[a][pick].sum()/n) - np.sqrt(S[b][pick].sum()/n)
        return out
    def boot_inter():  # (v5-v5base)-(v5na-v4)
        rng = np.random.default_rng(SEED)
        out = np.empty(NBOOT)
        for i in range(NBOOT):
            pick = rng.integers(0, W, W); n = nrw[pick].sum()
            r = lambda v: np.sqrt(S[v][pick].sum()/n)
            out[i] = (r("geo_v5")-r("geo_v5base")) - (r("geo_v5na")-r("geo_v4"))
        return out

    print(f"\n=== 井単位ペア bootstrap (n={NBOOT}, seed={SEED}) ===")
    comps = [("⑦d @ exp265 (v5−v5base)", "geo_v5", "geo_v5base"),
             ("⑦d @ exp249 (v5na−v4)", "geo_v5na", "geo_v4"),
             ("anchor (v5base−v4)", "geo_v5base", "geo_v4")]
    boot = {}
    for name, a, b in comps:
        d = boot_delta(a, b); boot[name] = d
        p_improve = float((d < 0).mean())
        print(f"  {name:26s} Δ={res[a]-res[b]:+.4f}  95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]  P(改善)={p_improve:.3f}")
    di = boot_inter()
    print(f"  {'交互作用':26s} Δ={(res['geo_v5']-res['geo_v5base'])-(res['geo_v5na']-res['geo_v4']):+.4f}  95%CI[{np.percentile(di,2.5):+.4f},{np.percentile(di,97.5):+.4f}]")

    print("\n=== ★geo 線形ブレンド / アンカーとの比較(全て同一 geo fold)===")
    best = min(res, key=res.get)
    print(f"  最良 ModelB = {best} : {res[best]:.4f}")
    for name, val in GEO_LINEAR.items():
        print(f"    vs {name:34s} {val:.4f}  → ModelB {res[best]-val:+.4f}")
    # 最良 ModelB vs geo線形(round 6.8073)の bootstrap は OOF が無い(線形は重み固定の合成)。
    # ここでは点推定のみ(exp275 の線形 OOF を組めば bootstrap 可能)。

    out = dict(variants={v: res[v] for v in VAR},
               d_7d_exp265=res['geo_v5']-res['geo_v5base'],
               d_7d_exp249=res['geo_v5na']-res['geo_v4'],
               d_anchor=res['geo_v5base']-res['geo_v4'],
               interaction=(res['geo_v5']-res['geo_v5base'])-(res['geo_v5na']-res['geo_v4']),
               best_modelb=best, best_cv=res[best],
               geo_linear=GEO_LINEAR,
               boot={k: [float(np.percentile(v,2.5)), float(np.percentile(v,97.5)), float((v<0).mean())] for k,v in boot.items()},
               boot_interaction=[float(np.percentile(di,2.5)), float(np.percentile(di,97.5))])
    json.dump(out, open(HERE / "eval_geo.json", "w"), indent=1, default=float)
    print(f"\nsaved {HERE}/eval_geo.json")


if __name__ == "__main__":
    main()
